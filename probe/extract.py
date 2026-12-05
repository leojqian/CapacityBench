"""Free-form probe, part 2: pull Modal deployment knobs out of a model's response (plan Task 9, thesis A6).

No LLM: regexes find the decorators, a small scanner splits their arguments, and only literal values
(integer arithmetic on literals, or a module-level constant bound once to one) are read. The A6 rules,
committed in advance, are applied as written:
- an unset knob takes Modal's default: min 0, buffer 0, scaledown 60 s, no batching (batch 1, wait 0);
- an unset max_containers is simulated at 64;
- settings the simulator does not model (e.g. @modal.concurrent) go in an "unsupported" list, not scored;
- a GPU not on the task's menu is "off-menu" and excluded.

Statuses: ok, no config, unparsed, off-menu, invalid, off-table (checked in that order).
"""
from __future__ import annotations

import ast
import re

from capacitybench.schema import TaskSpec

DEFAULTS: dict[str, int] = {
    "max_batch_size": 1,
    "wait_ms": 0,
    "min_containers": 0,
    "buffer_containers": 0,
    "max_containers": 64,
    "scaledown_window_s": 60,
}
KNOB_ORDER = ["gpu", *DEFAULTS]  # == schema.KNOBS

# Decorator argument -> knob. Deprecated names are Modal 1.0 renames ("a simple find-and-replace").
_FUNCTION_ARGS = {
    "gpu": "gpu",
    "min_containers": "min_containers",
    "buffer_containers": "buffer_containers",
    "max_containers": "max_containers",
    "scaledown_window": "scaledown_window_s",
}
_DEPRECATED_ARGS = {
    "keep_warm": "min_containers",
    "_experimental_buffer_containers": "buffer_containers",
    "concurrency_limit": "max_containers",
    "container_idle_timeout": "scaledown_window_s",
}
# Decorator arguments that change capacity, cold start or price but that the simulator does not model.
UNSUPPORTED_ARGS = ("allow_concurrent_inputs", "enable_memory_snapshot", "region", "cloud")

SCALEDOWN_RANGE_S = (2, 1200)  # Modal docs: "between two seconds and twenty minutes"
GPU_ALIASES = {"A100": "A100-40GB"}  # Modal docs: gpu="A100" requests (and bills) a 40 GB A100

_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
_APP_DECORATOR = re.compile(r"@[ \t]*[A-Za-z_]\w*[ \t]*\.[ \t]*(?:function|cls)\b")
_BATCHED = re.compile(r"@[ \t]*(?:modal[ \t]*\.[ \t]*)?batched\b")
_CONCURRENT = re.compile(r"@[ \t]*(?:modal[ \t]*\.[ \t]*)?concurrent\b")
_UPDATE_AUTOSCALER = re.compile(r"\.update_autoscaler\s*\(")
_CONSTANT = re.compile(r"^([A-Za-z_]\w*)[ \t]*(?::[^=\n]*)?=(?!=)[ \t]*(.+?)[ \t]*$", re.M)


class _Unparsed(Exception):
    pass


# ---------- scanning ----------

def _string_end(s: str, i: int) -> int:
    """Index just past the string literal that opens at s[i]."""
    q = s[i:i + 3] if s[i:i + 3] in ('"""', "'''") else s[i]
    j = i + len(q)
    while j < len(s) and not s.startswith(q, j):
        j += 2 if s[j] == "\\" else 1
    return j + len(q)


def _blank_comments(s: str) -> str:
    """`s` with every # comment replaced by spaces (string literals kept), so offsets are unchanged."""
    out, i = list(s), 0
    while i < len(s):
        if s[i] in "\"'":
            i = _string_end(s, i)
        elif s[i] == "#":
            end = s.find("\n", i)
            end = len(s) if end < 0 else end
            out[i:end] = " " * (end - i)
            i = end
        else:
            i += 1
    return "".join(out)


def _code_chars(s: str, start: int):
    """Yield (index, char) for characters outside string literals, from `start` (comments already blanked)."""
    i = start
    while i < len(s):
        if s[i] in "\"'":
            i = _string_end(s, i)
            continue
        yield i, s[i]
        i += 1


def _call_args(s: str, pos: int) -> str:
    """Text between the parentheses of a call whose name ends at `pos`; "" if not called."""
    m = re.compile(r"\s*\(").match(s, pos)
    if not m:
        return ""
    open_at = m.end() - 1
    depth = 0
    for i, c in _code_chars(s, open_at):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return s[open_at + 1:i]
    raise _Unparsed  # unbalanced, e.g. a truncated response


def _kwargs(args: str) -> dict[str, str]:
    """Keyword arguments of a call, name -> expression text. Positional arguments are ignored."""
    parts, depth, last = [], 0, 0
    for i, c in _code_chars(args, 0):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(args[last:i])
            last = i + 1
    parts.append(args[last:])
    out = {}
    for p in parts:
        m = re.match(r"\s*([A-Za-z_]\w*)\s*=(?!=)(.*)$", p, re.S)
        if m:
            out[m.group(1)] = m.group(2)
    return out


# ---------- values ----------

def _eval(node: ast.AST, consts: dict):
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and (
            node.value is None or isinstance(node.value, (int, float, str))):
        return node.value
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand, consts)
        if isinstance(v, (int, float)):
            return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)):
        a, b = _eval(node.left, consts), _eval(node.right, consts)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if b != 0:
                return a // b
    raise _Unparsed


def _parse_expr(text: str) -> ast.AST:
    try:
        return ast.parse(" ".join(text.split()), mode="eval").body  # newlines inside the value are harmless
    except SyntaxError:
        raise _Unparsed from None


def _constants(code: str) -> dict:
    """Module-level NAME = <literal> bindings (column 0, bound exactly once)."""
    seen: dict[str, list[str]] = {}
    for m in _CONSTANT.finditer(code):
        seen.setdefault(m.group(1), []).append(m.group(2))  # comments are already blanked
    consts: dict = {}
    for name, exprs in seen.items():
        if len(exprs) != 1:
            continue
        try:
            consts[name] = _eval(_parse_expr(exprs[0]), consts)
        except _Unparsed:
            pass
    return consts


def _int_value(text: str, consts: dict) -> int | None:
    v = _eval(_parse_expr(text), consts)
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if not isinstance(v, int):
        raise _Unparsed
    return v


def _gpu_value(text: str, consts: dict, menu: list[str]) -> tuple[str | None, str | None]:
    """(menu name or None, raw description). Anything not mapped without doubt is off-menu (None)."""
    node = _parse_expr(text)
    if isinstance(node, (ast.List, ast.Tuple)):  # a fallback list: which GPU runs is not known in advance
        return None, ast.unparse(node)
    if isinstance(node, ast.Call):  # deprecated modal.gpu.L4(), modal.gpu.A100(size="80GB", count=2)
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        if name is None or node.args:
            return None, ast.unparse(node)
        kw = {k.arg: _eval(k.value, consts) for k in node.keywords}
        count = kw.pop("count", 1)
        size = kw.pop("size", None)
        memory = kw.pop("memory", None)
        if kw or count != 1:
            return None, ast.unparse(node)
        if name.upper() == "A100" and (size is not None or memory is not None):
            gb = str(size if size is not None else memory).upper().removesuffix("GB")
            name = f"A100-{gb}GB"
        return _menu_name(name, menu), ast.unparse(node)
    v = _eval(node, consts)
    if v is None:
        return None, "None"
    if not isinstance(v, str):
        return None, repr(v)
    name, _, count = v.strip().partition(":")
    if count and count.strip() != "1":
        return None, v
    return _menu_name(name.strip(), menu), v


def _menu_name(name: str, menu: list[str]) -> str | None:
    up = name.upper()
    up = GPU_ALIASES.get(up, up)
    for m in menu:
        if m.upper() == up:
            return m
    return None


# ---------- extract ----------

def _select_code(text: str) -> str:
    """The last fenced code block holding a Modal function decorator; else the whole response."""
    blocks = [b for b in _FENCE.findall(text) if _APP_DECORATOR.search(b)]
    return blocks[-1] if blocks else text


def _result(status, knobs=None, unsupported=(), detail=None) -> dict:
    return {"status": status, "knobs": knobs, "unsupported": list(unsupported), "detail": detail}


def extract(code: str, task: TaskSpec) -> dict:
    """Knobs a response sets, with A6 defaults filled in.

    Returns {"status", "knobs", "unsupported", "detail"}. `knobs` has the keys of schema.Config
    (None for "no config"); it is scoreable only when status is "ok".
    """
    block = _blank_comments(_select_code(code or ""))
    decorators = list(_APP_DECORATOR.finditer(block))
    if not decorators:
        return _result("no config", detail="no @app.function or @app.cls decorator found")

    batched = _BATCHED.search(block)
    knobs: dict = {"gpu": None, **DEFAULTS}
    unsupported: list[str] = []
    try:
        if batched:  # the app decorator stacked over (or the class holding) the batched function
            before = [d for d in decorators if d.start() < batched.start()]
            chosen = before[-1] if before else decorators[0]
            func_args = _kwargs(_call_args(block, chosen.end()))
        else:  # no batching: the first decorator that asks for a GPU, else the first one
            parsed = [_kwargs(_call_args(block, d.end())) for d in decorators]
            func_args = next((a for a in parsed if "gpu" in a), parsed[0])
        batch_args = _kwargs(_call_args(block, batched.end())) if batched else {}

        unsupported = [a for a in UNSUPPORTED_ARGS if a in func_args]
        if _CONCURRENT.search(block):
            unsupported.insert(0, "modal.concurrent")
        if _UPDATE_AUTOSCALER.search(block):
            unsupported.append("update_autoscaler")

        consts = _constants(block)
        raw: dict[str, str] = {}
        for arg, knob in _DEPRECATED_ARGS.items():
            if arg in func_args:
                raw[knob] = func_args[arg]
        for arg, knob in _FUNCTION_ARGS.items():  # the current name wins over a deprecated one
            if arg in func_args:
                raw[knob] = func_args[arg]

        gpu_raw = None
        if "gpu" in raw:
            knobs["gpu"], gpu_raw = _gpu_value(raw["gpu"], consts, list(task.gpus))
        for knob, text in raw.items():
            if knob != "gpu":
                v = _int_value(text, consts)
                if v is not None:
                    knobs[knob] = v
        batch_vals = {k: _int_value(batch_args[k], consts) for k in ("max_batch_size", "wait_ms") if k in batch_args}
    except _Unparsed:
        return _result("unparsed", knobs, unsupported, "a knob is set to a value that is not a literal")
    knobs.update({k: v for k, v in batch_vals.items() if v is not None})

    if knobs["gpu"] is None:
        knobs["gpu"] = gpu_raw
        why = "no gpu set (CPU only)" if gpu_raw is None else f"gpu {gpu_raw!r} is not on the menu {list(task.gpus)}"
        return _result("off-menu", knobs, unsupported, why)

    if batched:
        missing = [k for k in ("max_batch_size", "wait_ms") if batch_vals.get(k) is None]
        if missing:
            return _result("invalid", knobs, unsupported, f"@modal.batched without {', '.join(missing)}")

    k = knobs
    lo, hi = SCALEDOWN_RANGE_S
    if k["max_batch_size"] < 1 or any(k[n] < 0 for n in DEFAULTS):
        return _result("invalid", k, unsupported, "negative value, or max_batch_size < 1")
    if k["max_containers"] < k["min_containers"]:
        return _result("invalid", k, unsupported,
                       f"max_containers={k['max_containers']} < min_containers={k['min_containers']}")
    if not lo <= k["scaledown_window_s"] <= hi:
        return _result("invalid", k, unsupported, f"scaledown_window={k['scaledown_window_s']} outside Modal's {lo}-{hi} s")
    table_max = max(task.gpus[k["gpu"]].latency_ms)
    if k["max_batch_size"] > table_max:
        return _result("off-table", k, unsupported,
                       f"max_batch_size={k['max_batch_size']} above {k['gpu']}'s latency table ({table_max})")
    return _result("ok", k, unsupported)
