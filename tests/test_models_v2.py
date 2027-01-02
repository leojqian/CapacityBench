"""models_v2.txt generation flags and the open-weight serving config, both frozen at `frozen-v2`."""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _models() -> dict[str, list[str]]:
    """{model: flags}, split on whitespace exactly as scripts/run_all.sh does (`set -- $line`, no quote handling)."""
    out = {}
    for line in (ROOT / "models_v2.txt").read_text().splitlines():
        t = line.split()
        if t and not t[0].startswith("#"):
            out[t[0]] = t[1:]
    return out


def _flag(args: list[str], name: str):
    return args[args.index(name) + 1] if name in args else None


def test_claude_effort_is_each_models_documented_default():
    m = _models()
    assert _flag(m["anthropic/claude-opus-5-5"], "--reasoning-effort") == "medium"
    assert _flag(m["anthropic/claude-haiku-5-5"], "--reasoning-effort") == "medium"
    assert _flag(m["anthropic/claude-sonnet-5-5"], "--reasoning-effort") == "high"


def test_every_model_gets_16000_output_tokens_except_deepseek_gemini_kimi_32000():
    m = _models()
    assert len(m) == 11  # 7 registered + gpt-6.3-astra + spec 14's three secondary models
    big = {"openai-api/cbdeepseek/deepseek-v4.1-flash", "google/gemini-4-neon", "openai-api/moonshot/kimi-k3.1-pro"}
    for model, args in m.items():
        want = "32000" if model in big else "16000"
        assert _flag(args, "--max-tokens") == want, model


def test_qwen_instruct_2507_sampling_from_its_generation_config():
    args = _models()["openai-api/cbqwen/qwen3-30b-a3b"]
    assert _flag(args, "--temperature") == "0.7" and _flag(args, "--top-p") == "0.8"
    # Inspect's openai-api provider does not send --top-k; it reaches vLLM only through extra_body
    assert json.loads(_flag(args, "--extra-body")) == {"top_k": 20}
    assert "--top-k" not in args and "--reasoning-effort" not in args


def _decorator_kwargs(src: str):
    """(decorated name, keyword names) for every @app.cls(...) / @app.function(...) in a Modal app."""
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for d in node.decorator_list:
                if (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in ("cls", "function")
                        and isinstance(d.func.value, ast.Name) and d.func.value.id == "app"):
                    yield node.name, [k.arg for k in d.keywords]


def test_every_open_weight_app_serves_65536_tokens_and_sets_timeouts():
    apps = sorted((ROOT / "modal_serving").glob("vllm_app*.py"))
    assert [p.name for p in apps] == ["vllm_app.py", "vllm_app_big.py", "vllm_app_deepseek.py"]
    for p in apps:
        src = p.read_text()
        assert re.findall(r'"--max-model-len",\s*"(\d+)"', src) == ["65536"], p.name
        found = list(_decorator_kwargs(src))
        assert found, p.name
        for name, kws in found:
            # `**_cls_kwargs()` shows as a None keyword: that helper must set the timeout itself
            assert "timeout" in kws or (None in kws and "timeout=" in src), (p.name, name)


def test_deepseek_image_has_nvcc_for_deepgemm_and_persists_jit_caches():
    """DSV4.1's Hopper indexer calls DeepGEMM, whose JIT aborts the engine on nvcc < 12.9 (2026-12-23 restart loop)."""
    src = (ROOT / "modal_serving" / "vllm_app_deepseek.py").read_text()
    major, minor = map(int, re.search(r'nvidia/cuda:(\d+)\.(\d+)\.\d+-devel', src).groups())
    assert (major, minor) >= (12, 9)
    # JIT caches live on the mounted vllm-cache Volume, so a restart does not recompile
    assert '"/root/.cache/vllm": vllm_cache' in src
    for env in ("TILELANG_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE", "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"):
        assert re.search(rf'"{env}":\s*"/root/\.cache/vllm/', src), env
    assert '"--language-model-only"' in src  # text-only workload: skip the vision encoder
