# CapacityBench v2 Task Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the 96-task v2 set, where a no-LLM 8-probe template scores 0.869, with a fresh 96-task set (48 cells × 2 replicates). The new set must spread the oracle over all six knobs and all three GPUs, and it must pass the R5 set-level thresholds before any model sees it.

**Architecture:** A new `capacitybench/generate_v2.py` holds the v2 sampler and its tunable parameters. It reuses generate.py's acceptance loop through one additive hook (a `sampler` argument), so v1 generation, v1 task IDs and `data/profiles.json` stay byte-identical. A new `capacitybench/set_diagnostics.py` computes every R5 metric from non-LLM code (`template_probe` and `fixed_template` are registered in `search.py`). A tuning harness draws development sets in disjoint task-ID namespaces until R5 holds. The scored set is then drawn once in its own namespace, and the analysis and pre-registration are generalised from "96 in 24 × 4" to "96 in 48 × 2".

**Tech Stack:** Python 3.11, numpy (pinned, do not upgrade), pydantic, optuna 5.1.0 (existing `search` extra), Inspect AI (unchanged). No new dependencies.

**Spec:** `docs/v2/redesign-spec.md`. Evidence: red-team report `docs/research/2026-12-23-redteam/redteam_v2.md` (B1, B2, D1–D4, N1, N2).

## Global Constraints

- Test command (`$PT`): `PYTHONPATH=$PWD .venv/bin/python -m pytest -q -o addopts=""`. Python (`$PY`): `PYTHONPATH=$PWD .venv/bin/python`. Run from your own worktree (AGENTS.md section 4); never from `cb-v2-pretag`. Before you commit this plan into the repo, replace these absolute paths with `.venv/bin/python`: the repo is public.
- Design: 48 cells = 3 traffic shapes (`steady`, `diurnal`, `burst`) × 4 profiles × 4 tightness levels (0.6, 0.8, 1.0, 1.5) × 2 replicates = 96 tasks. The cluster is the cell, so G = 48.
- Profiles: `embed-small` and `rerank-large` are copied unchanged. `embed-large` (from `embed-small`) and `rerank-xl` (from `rerank-large`) are new and marked `"synthetic": true`. They live in a NEW `data/v2/profiles.json`.
- v1 files stay byte-identical: `data/profiles.json` sha256 `44c8f0ff5b341beba824c937ead92e0d5a3df6df6ec970eb06c6754ed6efde05`; `data/tasks.jsonl` sha256 `ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5`; `capacitybench/{schema,traffic,sim,grade,prompts,inspect_task}.py` unchanged. v1 `sample_task`, `make_task_id` and `main_slots` behave exactly as now.
- `sim.py`, `oracle.py`, `grade.py` and `traffic.py` do not change. A new traffic kind is allowed only if strictly needed: additive, with its own tests, and `test_pruned_equals_exhaustive` and `test_lower_bound_valid` must still pass.
- R5 thresholds (set-level; all must hold; non-LLM code only):
  - Γ = max over the shortcut family S (prereg 3.1 F1) of each member's mean score ≤ 0.60 (replaces the `template_probe` ≤ 0.60 line; a missing member blocks a pass);
  - fixed template `(A100-40GB, 32, 0, 1, 0, 4, 10)` mean ≤ 0.30;
  - share of oracles off the template value ≥ 0.25 for each of `wait_ms ≠ 0`, `buffer_containers ≠ 0`, `max_containers ≠ 4` and `scaledown_window_s ≠ 10`;
  - each GPU is the oracle GPU on ≥ 0.15 of tasks;
  - ≥ 40 distinct oracle configs of 96;
  - `generate --check` reports 0 problems.
- Per-task acceptance (`generate.accept`) is unchanged. No task is kept or rejected because of a baseline or diagnostic score.
- Tuning uses only development namespaces `dev1` … `dev6` (plus confirmation draws `dev<N>c`), with rng seed `1000 + N`. The scored namespace `v2b` is drawn exactly once per freeze. Trace seeds come from the task ID (`schema.derive_seed`), so the namespace is what makes seeds fresh.
- AGENTS.md section 6 rules hold:
  - no LLM anywhere;
  - no seed, trace or oracle in `render()`;
  - `sim.p95` nearest-rank only;
  - fail-fast only in the oracle and acceptance;
  - all randomness from `np.random.default_rng(...)`;
  - grid exactly as in A5, and off-grid answers are invalid;
  - `trace_sha256` is stored per seed and never regenerated to fix a mismatch;
  - held-out traces never decide oracle acceptance (rule 14).
- Every price stored in a task must render exactly in the prompt: `float(f"{p:.6f}") == p`.
- `dev_exhaustive` keeps its CSV key. Its label everywhere becomes "dev-trace search reference" (never "ceiling").
- Docs (AGENTS.md section 9): re-read a doc right before editing it, edit surgically, and update the thesis and plan in the same commit.
- No model API call and no Modal use. The controller runs the final 2-task Haiku pilot. Gemini and Kimi are out of scope.
- Commit messages end with `Claude-Session: https://claude.ai/code/session_015aWRaByQgLxcxCoHX1EFFc`.

## Review Focus

1. **Task-ID collision gives reused trace seeds.** Dev, scored, Amendment-A and v1 IDs must never coincide, or tuning would see the scored held-out traces. Test `test_namespaces_give_disjoint_seeds` (Task 2).
2. **A stale cluster map.** An old 200-based generation log, or a 24 × 4 assumption, must not silently re-cluster tasks. Expect a loud error. Tests `test_load_slots_refuses_rows_below_base` (Task 2) and `test_cluster_design_48_by_2` (Task 10).
3. **A price the prompt cannot show.** A multiplied price with more than 6 decimals would render rounded while the simulator bills the exact value. Test `test_prices_multiplied_from_grid_and_render_exactly` (Task 3).
4. **v1 drift through the new hook or namespace.** v1 sampling must still reproduce every committed v1 task. Tests `test_v1_sample_task_reproduces_committed_tasks` (Task 2) and `test_v1_profiles_file_unchanged` (Task 1).
5. **Baseline scores reaching generation.** The generator must never import `search` or `set_diagnostics`, because R5 is set-level only. Test `test_generate_v2_never_imports_baselines` (Task 3).

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `docs/v2/redesign-spec.md` | create | Copy of the binding spec |
| `data/v2/profiles.json` | create | 4 v2 profiles, synthetic marking, `_meta.price_multipliers` |
| `capacitybench/generate_v2.py` | create | v2 profiles loader, `V2Params`, traffic, prices, reference family, `sample_task_v2`, cells and slots, CLI, `append_canary` |
| `capacitybench/generate.py` | modify (additive) | `namespace` on `make_task_id` and `Slot`; `sampler` hook in `_run_attempt`, `run_slots` and `generate` |
| `capacitybench/slots.py` | modify | `base` and `n_slots` parameters plus a guard (Task 2); defaults flipped to 400/48 and `REPLICATES = 2` (Task 7) |
| `capacitybench/search.py` | modify | `template_gpus`, `template_config`, `template_probe_search`, `FIXED_TEMPLATE`, `fixed_template_config`; rows in `run_task` |
| `capacitybench/set_diagnostics.py` | create | R5 metrics, verdict and CLI |
| `capacitybench/tune_v2.py` | create | Dev-round harness: namespace and seed, fingerprint, draw, diagnose, append to the log |
| `results/v2/tuning/{rounds.jsonl,tuning_log.md,dev<N>/…}` | create | Recorded tuning log |
| `capacitybench/prompts_v2.py` | modify | `scaledown_window_s` in the 3 intros (N1); `RULES_V2` with one replaced sentence (D2) |
| `analysis/report.py` | modify | `spearman` drops NaN pairs (D4) |
| `analysis/v2_report.py` | modify | D1; V2 exploratory; family V3–V5; `v3_comparator`; fixed-template line; 48 × 2 checks; exact sign-flip at 48; `mde` |
| `analysis/variant_compare.py` | modify | Subset size from `slots.N_SLOTS` |
| `data/v2/{tasks,generation_log}.jsonl` | replace | Scored draw; old files moved to `data/v2/superseded/` |
| `results/v2/{search_baselines.csv,oracle_verification.csv,oracle_structure/,scored_set_diagnostics.json}` | regenerate | Old files moved to `results/v2/superseded/` |
| `docs/v2/preregistration.md`, `docs/thesis.md`, `docs/process/plan.md`, `AGENTS.md`, `data/v2/README.md` | modify | Deviations rows, design, family, power, ledger, frozen list |
| `tests/test_{profiles_v2,generate_v2,set_diagnostics,tune_v2,prereg_v2}.py` | create | New tests |
| `tests/test_{generate,slots,search,prompts_v2,v2_report,report,variant_compare}.py` | modify | Updated for the new design |

Ordering: tasks run 1 → 8 in order. Tasks 9 and 10 can run in parallel with Task 6 (the long tuning loop) once Task 4 is merged. Task 11 needs Tasks 8 and 10. Task 12 runs last.

---

### Task 1: v2 profiles file with synthetic profiles and price multipliers

**Files:**
- Create: `docs/v2/redesign-spec.md` (verbatim copy of the spec), `data/v2/profiles.json`, `capacitybench/generate_v2.py` (constants and loader only), `tests/test_profiles_v2.py`

**Interfaces:**
- Produces:
  - `generate_v2.V2_PROFILES_PATH: Path` (= `REPO / "data/v2/profiles.json"`)
  - `generate_v2.PROFILES_V2 = ("embed-small", "rerank-large", "embed-large", "rerank-xl")`
  - `generate_v2.load_v2_profiles() -> dict[str, dict[str, GpuOption]]` (lru-cached; uses `traffic.load_profiles`)
  - `generate_v2.price_multipliers() -> tuple[float, ...]` (from `_meta.price_multipliers`)

Layout of `data/v2/profiles.json`:
- `_meta`: the v1 `_meta` fields, plus `synthetic_profiles: ["embed-large", "rerank-xl"]`, `price_multipliers: [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]` and a note that prices are base prices that each task multiplies.
- `embed-small` and `rerank-large`: copied from `data/profiles.json` with every field unchanged.
- Each synthetic profile: `"synthetic": true`, `"derived_from": <source>`, and `"scale": {"latency": {gpu: factor}, "cold_start": factor}`. Each GPU's `provenance` starts with `"synthetic: scaled from <source>"`. Its latencies are `round(src × factor, 3)`; cold start is `round(src × cold_start)`; price and max_batch equal the source's.
- Starting factors, which Task 6 may change for synthetic profiles only:
  - `embed-large`: latency `{T4: 3.0, L4: 2.5, A100-40GB: 1.8}`, cold start 1.5. This makes a slower model, so `max_containers` binds at simulable rates.
  - `rerank-xl`: latency `{T4: 1.4, L4: 1.6, A100-40GB: 1.3}`, cold start 1.25.

- [ ] **Step 1: Write the failing tests** in `tests/test_profiles_v2.py`

```python
V1_PROFILES_SHA256 = "44c8f0ff5b341beba824c937ead92e0d5a3df6df6ec970eb06c6754ed6efde05"

def test_v1_profiles_file_unchanged():
    assert hashlib.sha256((ROOT / "data/profiles.json").read_bytes()).hexdigest() == V1_PROFILES_SHA256

def test_v2_profile_names_and_gpus():
    p = g2.load_v2_profiles()
    assert tuple(p) == g2.PROFILES_V2 == ("embed-small", "rerank-large", "embed-large", "rerank-xl")
    assert all(list(gp) == ["T4", "L4", "A100-40GB"] for gp in p.values())

def test_measured_profiles_copied_exactly():
    v1 = load_profiles(ROOT / "data/profiles.json"); p = g2.load_v2_profiles()
    assert p["embed-small"] == v1["embed-small"] and p["rerank-large"] == v1["rerank-large"]

def test_synthetic_profiles_marked_and_follow_recorded_scale():
    raw = json.loads(g2.V2_PROFILES_PATH.read_text())
    assert set(raw["_meta"]["synthetic_profiles"]) == {"embed-large", "rerank-xl"}
    for name, src in (("embed-large", "embed-small"), ("rerank-xl", "rerank-large")):
        assert raw[name]["synthetic"] is True and raw[name]["derived_from"] == src
        for g, o in raw[name]["gpus"].items():
            s = raw[src]["gpus"][g]
            assert o["provenance"].startswith(f"synthetic: scaled from {src}")
            assert o["latency_ms"] == {b: round(v * raw[name]["scale"]["latency"][g], 3) for b, v in s["latency_ms"].items()}
            assert o["cold_start_ms"] == round(s["cold_start_ms"] * raw[name]["scale"]["cold_start"])
            assert o["price_per_s"] == s["price_per_s"] and o["max_batch"] == s["max_batch"]
    assert not raw["embed-small"].get("synthetic") and not raw["rerank-large"].get("synthetic")

def test_profile_names_safe_for_task_ids():
    for n in g2.PROFILES_V2:
        assert not re.search(r"\d", n) and "-t" not in n  # inspect_task._tightness and generate.check parse IDs

def test_v2_profiles_satisfy_lower_bound_precondition():
    for prof in g2.load_v2_profiles().values():
        for g in prof.values():
            sizes = sorted(g.latency_ms); assert sizes == [1, 2, 4, 8, 16, 32] and g.max_batch == 32
            lat = [g.latency_ms[b] for b in sizes]; per = [g.latency_ms[b] / b for b in sizes]
            assert all(a < b for a, b in zip(lat, lat[1:])) and all(a >= b for a, b in zip(per, per[1:]))
            assert float(f"{g.price_per_s:.6f}") == g.price_per_s

def test_price_multipliers():
    assert g2.price_multipliers() == (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
```

- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_profiles_v2.py`. Expected: `ModuleNotFoundError: capacitybench.generate_v2`. `test_v1_profiles_file_unchanged` passes on its own.
- [ ] **Step 3: Implement.** Create `data/v2/profiles.json` from the layout above; write it with a one-off `$PY -` snippet and do not commit the snippet. Create `generate_v2.py` with the four names in Interfaces. Copy the spec to `docs/v2/redesign-spec.md`.
- [ ] **Step 4: Run.** `$PT tests/test_profiles_v2.py` → PASS. Then run `$PT` → all pass.
- [ ] **Step 5: Commit.**

```bash
git add docs/v2/redesign-spec.md data/v2/profiles.json capacitybench/generate_v2.py tests/test_profiles_v2.py
git commit -m "feat(v2b): v2 profiles file with two synthetic profiles and price multipliers; v1 profiles pinned"
```

### Task 2: Namespaced task IDs, 48-cell slots, sampler hook, cluster guard

**Files:**
- Modify: `capacitybench/generate.py` (`make_task_id`, `Slot`, `_run_attempt`, `run_slots`, `generate`), `capacitybench/slots.py`, `capacitybench/generate_v2.py`
- Test: `tests/test_generate.py`, `tests/test_generate_v2.py` (create), `tests/test_slots.py`

**Interfaces:**
- Produces, in `generate.py`:
  - `make_task_id(scenario, profile, tightness, attempt, reserve_k=None, replicate=None, namespace: str | None = None) -> str`. With a namespace, the ID is `f"{namespace}-{base}-k{replicate}-a{attempt}"`.
  - `Slot.namespace: str | None = None` (last field; `name` and `task_id` include it).
  - `run_slots(..., sampler: Callable | None = None)` and `generate(..., sampler: Callable | None = None)`. `_run_attempt` calls `(job.get("sampler") or sample_task)(rng, scenario, profile, tight, task_id=...)`, and `sampler` must be a module-level function so it pickles.
- Produces, in `generate_v2.py`:
  - `V2B_SLOT_BASE = 400`, `N_CELLS = 48`, `REPLICATES = 2`
  - `cells() -> list[tuple[str, str, float]]`, ordered `for t in SLOT_TIGHTNESS_ORDER for sc in SCENARIOS for pr in PROFILES_V2`
  - `main_slots_v2b(replicates: int = 2, namespace: str = "v2b") -> list[Slot]`, with index `400 + k*48 + j`
- Produces, in `slots.py`: `load_slots(log_path, base: int = V2_SLOT_BASE, n_slots: int = N_SLOTS) -> dict[str, int]`. It raises `ValueError` naming the row when an accepted row has `slot_index < base`. The defaults stay 200/24 until Task 7.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_generate.py
def test_v1_sample_task_reproduces_committed_tasks():
    pytest.importorskip("capacitybench.sim")
    log = {r["task_id"]: r for r in map(json.loads, open(gen.REPO / "data/generation_log.jsonl")) if r.get("accepted")}
    for t in gen.read_jsonl(gen.REPO / "data/tasks.jsonl"):
        r = log[t.task_id]
        s = gen.sample_task(np.random.default_rng([0, r["slot_index"], r["attempt"]]), t.scenario, t.profile,
                            r["tightness"], task_id=t.task_id)
        assert (s.traffic, s.targets, s.trace_sha256, s.gpus) == (t.traffic, t.targets, t.trace_sha256, t.gpus)

def test_default_sampler_is_v1(fakes, tmp_path):
    called = []
    fakes.setattr(gen, "sample_task", lambda *a, **k: called.append(k["task_id"]) or _fake_sample_task(*a, **k))
    gen.generate(gen.main_slots(24)[:1], [], seed=0, out=tmp_path / "o.jsonl", workers=1)
    assert called == ["steady-embed-small-t0.8-a0"]

# tests/test_generate_v2.py
def test_v2b_namespaced_ids():
    assert gen.make_task_id("burst", "rerank-xl", 0.6, 2, replicate=1, namespace="v2b") == "v2b-burst-rerank-xl-t0.6-k1-a2"
    assert gen.make_task_id("steady", "embed-small", 0.8, 3) == "steady-embed-small-t0.8-a3"

def test_v2b_slots_48_cells_by_2():
    s = g2.main_slots_v2b()
    assert len(s) == 96 and [x.index for x in s] == list(range(400, 496))
    assert len(g2.cells()) == 48 == len({(x.scenario, x.profile, x.tightness) for x in s})
    assert all(g2.cells()[(x.index - 400) % 48] == (x.scenario, x.profile, x.tightness) for x in s)
    assert [x.replicate for x in s] == [0] * 48 + [1] * 48

def test_namespaces_give_disjoint_seeds():
    def ids(slots): return {s.task_id(a) for s in slots for a in range(s.n_attempts)}
    groups = {ns: ids(g2.main_slots_v2b(namespace=ns)) for ns in ("v2b", "dev1", "dev2", "dev1c")}
    groups["amendment_a"] = ids(gen.main_slots_v2(4)); groups["v1"] = ids(gen.main_slots(24) + gen.reserve_slots())
    for a, b in itertools.combinations(groups, 2):
        assert not groups[a] & groups[b], (a, b)
    seeds = {ns: {x for i in sorted(v)[:40] for x in _flat(gen.task_seeds(i))} for ns, v in groups.items()}
    for a, b in itertools.combinations(seeds, 2):
        assert not seeds[a] & seeds[b], (a, b)

def test_tightness_parser_reads_namespaced_ids():
    from capacitybench.inspect_task import _tightness
    for t in (0.6, 0.8, 1.0, 1.5):
        assert _tightness(gen.make_task_id("diurnal", "embed-large", t, 14, replicate=1, namespace="dev3")) == t

def test_injected_sampler_is_used(fakes, tmp_path):  # fakes fixture copied from test_generate.py
    gen.generate(g2.main_slots_v2b(namespace="dev9")[:2], [], seed=1009, out=tmp_path / "o.jsonl",
                 workers=1, sampler=_fake_sample_task)
    assert [t.task_id for t in gen.read_jsonl(tmp_path / "o.jsonl")] == [
        "dev9-steady-embed-small-t0.8-k0-a0", "dev9-steady-rerank-large-t0.8-k0-a0"]

# tests/test_slots.py
def test_load_slots_refuses_rows_below_base(tmp_path):
    p = tmp_path / "log.jsonl"; p.write_text(json.dumps({"task_id": "a", "slot_index": 203, "accepted": True}) + "\n")
    with pytest.raises(ValueError, match="203"):
        slots.load_slots(p, base=400, n_slots=48)

def test_load_slots_v2b_cells(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text("".join(json.dumps({"task_id": f"t{i}", "slot_index": i, "accepted": True}) + "\n" for i in range(400, 496)))
    m = slots.load_slots(p, base=400, n_slots=48)
    assert Counter(m.values()) == {c: 2 for c in range(48)} and m["t447"] == 47 and m["t448"] == 0
```

- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_generate.py tests/test_generate_v2.py tests/test_slots.py`. Expected: `TypeError` (unexpected keyword `namespace` / `sampler`), `AttributeError: main_slots_v2b`, and no `ValueError` raised.
- [ ] **Step 3: Implement** the signatures in Interfaces. `_flat` is a test helper that returns `[dev_seed, *oracle, *heldout, *validation]`.
- [ ] **Step 4: Run.** `$PT tests/test_generate.py tests/test_generate_v2.py tests/test_slots.py` → PASS. Then run `$PT` → all pass, including `test_v2_ids_and_slot_indices_disjoint_from_v1`.
- [ ] **Step 5: Commit** with message `feat(v2b): namespaced task IDs, 48-cell slots, injectable sampler, cluster-map guard`. Add `Ruling: namespace prefix in task IDs — derive_seed keys on task_id only, so fresh seeds need fresh IDs`.

### Task 3: v2 sampler (peaks, gaps, troughs, prices, reference family, N2)

**Files:**
- Modify: `capacitybench/generate_v2.py`
- Test: `tests/test_generate_v2.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class V2Params`. Fields and starting values (Task 6 tunes them):
    - `peak_mult=(3.0, 12.0)` (log-uniform), `rate_cap_rps=1200.0`
    - `low_rate_frac=0.25`, `low_rate_rps=(0.5, 5.0)`
    - `burst_n=(2, 4)`, `burst_dur_s=(15, 45)`, `gap_s=(10, 200)` (log-uniform), `burst_base_rps=(0.0, 0.2)`
    - `trough_s=(10, 200)`
    - `spot_frac=0.5`, `idle_mult=(0.5, 1.5)`
  - `PARAMS = V2Params()`
  - `unit_rps(gpus) -> float`: `32000 / latency(32)` of the GPU with the median batch-32 latency, i.e. one container's throughput.
  - `batch1_rps(gpus) -> float`: `1000 / latency(1)` of the same GPU.
  - `apply_price_multipliers(gpus, rng, params) -> dict[str, GpuOption]`: each GPU is independently multiplied with probability `spot_frac` by a uniform draw from `price_multipliers()`, else by 1.0; the price is stored as `round(base × m, 6)`.
  - `draw_traffic_v2(rng, scenario, gpus, params) -> tuple[TrafficSpec, str]`. The second value is the branch, `"high"` or `"low_rate"`; burst is always `"high"`.
    - steady `"high"`: `base = min(mult × unit, cap)`.
    - diurnal `"high"`: `peak = min(mult × unit, cap)`, then base from the trough-width formula below.
    - burst: 2–4 bursts, each start = previous end + gap; first start U[5, 60]; stop before the 300 s horizon; at least 2 bursts.
    - Rates are rounded to 2 decimals, and the burst base to 3.
  - `reference_configs_v2(task) -> tuple[Config, ...]`. Starting family:
    - `(mid, 16, 0, 1, 0, 8, 60)`
    - `(cheapest, 32, 50, 0, 1, 16, 180)`, the "waiting" member that low-rate tasks use
    - `(fastest, 4, 0, 2, 1, 16, 10)`
    - `(mid, 32, 20, 1, 1, 8, 60)`
  - `p95_target(tightness: float, ref_p95: float) -> float` = `math.ceil(round(tightness * ref_p95 * 10, 6)) / 10` (N2).
  - `sample_task_v2(rng, scenario, profile, tightness, *, task_id=None, gpus=None, params=PARAMS) -> TaskSpec`. Draw order is fixed: prices, traffic, reference index (low-rate → index 1, else uniform), `idle_mult`. Targets come from `gen._evaluate` of the chosen reference on `dev_seed`; idle budget = `round(idle_mult × ref.idle_usd, 5)`; `space=ConfigSpace(gpus=list(gpus))`.

Trough-width algorithm (not determined by the signature). Draw `w ~ U[trough_s]`, set `θ = batch1_rps(gpus)`, `q = (1 - cos(π w / H)) / 2`, and `base = max(0, (θ - q·peak) / (1 - q))`. The rate is then below θ for w seconds per period whenever base > 0.

- [ ] **Step 1: Write the failing tests** (structural tests use `gen._evaluate` fakes; one test uses the real simulator)

```python
def test_v2_sample_deterministic(fakes):
    a = g2.sample_task_v2(np.random.default_rng([5, 400, 0]), "burst", "embed-large", 0.8, task_id="dev9-x")
    assert a == g2.sample_task_v2(np.random.default_rng([5, 400, 0]), "burst", "embed-large", 0.8, task_id="dev9-x")

@pytest.mark.parametrize("scenario", ["steady", "diurnal", "burst"])
def test_peak_is_multiple_of_container_throughput(scenario):
    for prof in g2.PROFILES_V2:
        gp = g2.load_v2_profiles()[prof]; rng = np.random.default_rng(1)
        for _ in range(200):
            tr, branch = g2.draw_traffic_v2(rng, scenario, gp, g2.PARAMS)
            top = tr.base_rps if scenario == "steady" else tr.peak_rps
            if branch == "high" and top < g2.PARAMS.rate_cap_rps:
                assert 3.0 - 0.01 <= top / g2.unit_rps(gp) <= 12.0 + 0.01

def test_burst_gaps_in_range_and_inside_horizon():
    gp = g2.load_v2_profiles()["rerank-large"]; rng = np.random.default_rng(2)
    for _ in range(300):
        tr, _ = g2.draw_traffic_v2(rng, "burst", gp, g2.PARAMS); b = tr.bursts
        assert 2 <= len(b) <= 4 and all(15 <= d <= 45 for _, d in b) and b[-1][0] + b[-1][1] <= 300
        assert all(10 <= s2 - (s1 + d1) <= 200 for (s1, d1), (s2, _) in zip(b, b[1:]))

def test_diurnal_trough_width_in_range():  # w recovered from base, peak and theta by the formula above
    ...
    assert all(10 - 1.0 <= w <= 200 + 1.0 for w in widths if w is not None)  # None when base clamps to 0

def test_prices_multiplied_from_grid_and_render_exactly():
    base = g2.load_v2_profiles()["embed-small"]; rng = np.random.default_rng(3); seen = set()
    for _ in range(300):
        gp = g2.apply_price_multipliers(base, rng, g2.PARAMS)
        for n, g in gp.items():
            assert float(f"{g.price_per_s:.6f}") == g.price_per_s
            assert any(g.price_per_s == round(base[n].price_per_s * m, 6) for m in g2.price_multipliers())
            assert g.model_copy(update={"price_per_s": base[n].price_per_s}) == base[n]
            seen.add(g.price_per_s != base[n].price_per_s)
    assert seen == {True, False}

def test_reference_family_not_only_wait20(fakes):
    t = g2.sample_task_v2(np.random.default_rng(4), "steady", "embed-small", 1.0, task_id="dev9-y")
    fam = g2.reference_configs_v2(t)
    assert len(fam) >= 3 and any(c.wait_ms == 0 for c in fam) and any(c.wait_ms > 0 for c in fam)
    assert all(t.space.validate_config(c, t.gpus) is None for c in fam)

def test_p95_target_never_below_reference_at_t1():
    for ref in (48.04, 48.05, 48.06, 61.140245, 100.0):
        p = g2.p95_target(1.0, ref); assert ref <= p < ref + 0.1 + 1e-9 and round(p, 1) == p
    assert g2.p95_target(0.6, 100.0) == 60.0 and g2.p95_target(1.5, 40.0) == 60.0

def test_low_rate_branch_share():
    gp = g2.load_v2_profiles()["embed-small"]; rng = np.random.default_rng(6)
    br = [g2.draw_traffic_v2(rng, sc, gp, g2.PARAMS) for sc in ("steady", "diurnal") for _ in range(300)]
    low = [tr for tr, b in br if b == "low_rate"]
    assert 0.18 <= len(low) / len(br) <= 0.32
    assert all(0.5 <= max(tr.base_rps, tr.peak_rps) <= 5.0 for tr in low)

def test_sample_task_v2_real_reference():
    pytest.importorskip("capacitybench.sim")
    t = g2.sample_task_v2(np.random.default_rng([7, 401, 0]), "steady", "rerank-xl", 1.0, task_id="dev9-real")
    assert math.isfinite(t.targets.p95_ms) and t.targets.idle_budget_usd >= 0 and len(t.trace_sha256) == 15

def test_generate_v2_never_imports_baselines():
    code = ("import sys, capacitybench.generate_v2; "
            "assert not {'capacitybench.search','capacitybench.set_diagnostics','capacitybench.analytic'} & set(sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
```

- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_generate_v2.py`. Expected: `AttributeError` for `sample_task_v2`, `draw_traffic_v2`, `p95_target` and the others.
- [ ] **Step 3: Implement** the Interfaces signatures. Nothing in `generate_v2` imports `search`, `analytic` or `set_diagnostics`.
- [ ] **Step 4: Run.** `$PT tests/test_generate_v2.py` → PASS. Then `$PT` → all pass, and `git diff --stat main -- capacitybench/{sim,oracle,grade,traffic,schema}.py` is empty.
- [ ] **Step 5: Commit** with message `feat(v2b): v2 sampler — peak multiples, burst gaps, trough widths, spot prices, reference family, ceil p95 target (N2)`.

### Task 4: Register `template_probe` and `fixed_template` in search.py

**Files:**
- Modify: `capacitybench/search.py`
- Test: `tests/test_search.py`

**Interfaces:**
- Produces:
  - `FIXED_TEMPLATE: dict = dict(gpu="A100-40GB", max_batch_size=32, wait_ms=0, min_containers=1, buffer_containers=0, max_containers=4, scaledown_window_s=10)` and `fixed_template_config(task) -> Config`.
  - `template_gpus(task) -> tuple[str, ...]`. The registered rule: first `generate.fastest_gpu(task)` (lowest batch-32 latency); then, among the other GPUs, the one with the lowest `price_per_s × latency(b*) / b*`, where b* is the largest grid batch the GPU allows (ties: space order). The tuple has length `min(2, n_gpus)`.
  - `template_config(task, gpu: str, min_containers: int) -> Config`. Batch = largest grid value ≤ the GPU's max_batch; wait = `min(space.wait_ms)`; buffer = `min(space.buffer_containers)`; max = smallest grid value ≥ `min_containers`; scaledown = `min(space.scaledown_window_s)`.
  - `template_probe_search(task, probe, budget: int = 8, rng=None) -> History`. Order: GPU 1 × `space.min_containers` ascending, then GPU 2; truncated to `budget`.
  - `run_task` adds `add("template_probe", 0, template_probe_search(task, probe, budget))` (4 δ rows) and one unprobed `fixed_template` row.
- Consumes: `generate.fastest_gpu`, `search.choose`, `search.dev_probe`.

- [ ] **Step 1: Write the failing tests.** `_three_gpu_task(profile, price_scale=None)` builds a steady 20 rps task on the v1 `embed-small` profile, like `test_generate._real_task`.

```python
def test_template_gpus_fastest_plus_cheapest_throughput():
    assert search.template_gpus(_three_gpu_task("embed-small")) == ("A100-40GB", "L4")

def test_template_gpus_follow_price_changes():
    assert search.template_gpus(_three_gpu_task("embed-small", price_scale={"T4": 0.5})) == ("A100-40GB", "T4")

def test_template_probe_is_eight_fixed_configs():
    t = _three_gpu_task("embed-small"); h = search.template_probe_search(t, search.dev_probe(t), 8)
    assert [c.model_dump() for c, _ in h] == [dict(gpu=g, max_batch_size=32, wait_ms=0, min_containers=m, buffer_containers=0,
              max_containers=4, scaledown_window_s=10) for g in ("A100-40GB", "L4") for m in (0, 1, 2, 4)]

def test_fixed_template_config():
    assert search.fixed_template_config(_three_gpu_task("embed-small")) == Config(
        gpu="A100-40GB", max_batch_size=32, wait_ms=0, min_containers=1, buffer_containers=0, max_containers=4, scaledown_window_s=10)

def test_template_probe_on_single_gpu_tiny_task(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    assert [c.min_containers for c, _ in search.template_probe_search(t, search.dev_probe(t), 8)] == [0, 1]
```

Also edit the existing tests:
- In `test_run_task_deltas_and_unprobed_rows`, the expected set gains `"template_probe", "fixed_template"`; assert 4 `template_probe` rows (one per δ) and `fixed_template` with `n_probes == 0`, `delta == 0.0`, `valid is False` (the HAND GPU has no A100).
- In `test_searchers_ignore_oracle_and_non_dev_seeds`, add `"template_probe"` to the names it loops over, through `search.template_probe_search(task, p, 8)`.

- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_search.py`. Expected: `AttributeError: template_gpus` (and the others).
- [ ] **Step 3: Implement** the Interfaces signatures.
- [ ] **Step 4: Run.** `$PT tests/test_search.py tests/test_analytic.py` → PASS. Then `$PT` → all pass.
- [ ] **Step 5: Commit** with message `feat(search): register template_probe (B1) and the fixed-template oneshot reference`. Add `Ruling: template GPUs = fastest + cheapest per max-batch throughput — uses only prompt facts; reproduces the red-team {L4, A100} on Amendment A`.

### Task 5: Set-level diagnostics (R5) with a pass/fail CLI

**Files:**
- Create: `capacitybench/set_diagnostics.py`, `tests/test_set_diagnostics.py`

**Interfaces:**
- Produces:
  - `R5 = {"template_probe_max": 0.60, "fixed_template_max": 0.30, "off_template_min": 0.25, "gpu_share_min": 0.15, "distinct_min": 40}`
  - `TEMPLATE_VALUES = {"wait_ms": 0, "buffer_containers": 0, "max_containers": 4, "scaledown_window_s": 10}`
  - `template_probe_scores(tasks, workers=1) -> dict[str, float]`: δ = 0, `search.choose` on `template_probe_search`, graded through `search.grade_config`.
  - `fixed_template_scores(tasks, workers=1) -> dict[str, float]`
  - `set_metrics(tasks, check_rc: int, workers=1) -> dict` with keys `n_tasks`, `template_probe_mean`, `template_probe_pass`, `fixed_template_mean`, `off_template_share` (`{knob: share}`), `gpu_share` (`{gpu: share}` over every GPU in any task's space), `distinct_oracle_configs`, `by_stratum` (`template_probe` mean by scenario, profile and tightness tier), `substitutions` and `check_rc`.
  - `r5_verdict(m: dict) -> dict[str, bool]` with keys `template_probe`, `fixed_template`, `off_<knob>` (×4), `gpu_<name>` (×3), `distinct`, `acceptance`. Comparisons are inclusive (≤ / ≥).
  - `main(argv) -> int` for `python -m capacitybench.set_diagnostics --tasks PATH [--workers N] [--json OUT]`. It runs `generate.check`, prints a metric/threshold/PASS-FAIL table and returns 0 iff every verdict is True.

- [ ] **Step 1: Write the failing tests**

```python
def test_r5_thresholds_exact():
    assert sd.R5 == {"template_probe_max": 0.60, "fixed_template_max": 0.30, "off_template_min": 0.25,
                     "gpu_share_min": 0.15, "distinct_min": 40}

def _m(**kw):
    base = dict(template_probe_mean=0.60, fixed_template_mean=0.30, distinct_oracle_configs=40, check_rc=0,
                off_template_share={k: 0.25 for k in sd.TEMPLATE_VALUES},
                gpu_share={"T4": 0.15, "L4": 0.40, "A100-40GB": 0.45})
    base.update(kw); return base

def test_r5_verdict_boundaries_inclusive():
    assert all(sd.r5_verdict(_m()).values())
    assert not sd.r5_verdict(_m(template_probe_mean=0.6001))["template_probe"]
    assert not sd.r5_verdict(_m(fixed_template_mean=0.3001))["fixed_template"]
    assert not sd.r5_verdict(_m(distinct_oracle_configs=39))["distinct"]
    assert not sd.r5_verdict(_m(gpu_share={"T4": 0.1499, "L4": 0.4, "A100-40GB": 0.4501}))["gpu_T4"]
    v = sd.r5_verdict(_m(off_template_share={**{k: 0.25 for k in sd.TEMPLATE_VALUES}, "max_containers": 0.2499}))
    assert not v["off_max_containers"] and v["off_wait_ms"]
    assert not sd.r5_verdict(_m(check_rc=1))["acceptance"]

def test_shares_and_distinct_on_hand_oracles():  # 4 TaskSpecs with hand-set oracle configs (helper builds them)
    m = sd.set_metrics(_tasks_with_oracles([("L4",32,0,1,0,4,10), ("L4",32,20,1,0,8,10),
                        ("T4",16,0,0,1,4,60), ("L4",32,0,1,0,4,10)]), check_rc=0, scores_override=...)
    assert m["off_template_share"] == {"wait_ms": 0.25, "buffer_containers": 0.25, "max_containers": 0.25, "scaledown_window_s": 0.25}
    assert m["gpu_share"] == {"T4": 0.25, "L4": 0.75, "A100-40GB": 0.0} and m["distinct_oracle_configs"] == 3

def test_cli_exit_code(monkeypatch, tmp_path):
    monkeypatch.setattr(sd, "set_metrics", lambda *a, **k: _m()); monkeypatch.setattr(gen, "check", lambda *a, **k: 0)
    assert sd.main(["--tasks", str(tmp_path / "x.jsonl"), "--json", str(tmp_path / "d.json")]) == 0
    monkeypatch.setattr(sd, "set_metrics", lambda *a, **k: _m(distinct_oracle_configs=10))
    assert sd.main(["--tasks", str(tmp_path / "x.jsonl")]) == 1
```

In the shares test, pass the hand scores through an optional keyword-only argument `scores_override: tuple[dict, dict] | None = None` on `set_metrics`, so the share logic is tested without simulation. Add that parameter to the signature.

- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_set_diagnostics.py`. Expected: `ModuleNotFoundError`.
- [ ] **Step 3: Implement** the Interfaces signatures.
- [ ] **Step 4: Run.** `$PT tests/test_set_diagnostics.py` → PASS.
- [ ] **Step 5: Calibrate against the Amendment-A set (manual check, recorded in the commit).** Run `$PY -m capacitybench.set_diagnostics --tasks data/v2/tasks.jsonl --workers 12`. Expected, within float noise:
  - `template_probe_mean` in [0.865, 0.880] (red-team 0.869; `choose`'s fallback can only raise it);
  - `fixed_template_mean` 0.408;
  - off-template shares: wait 0.0625, buffer 0.1667, max 0.0, scaledown 0.1875;
  - GPU shares: L4 0.646, A100-40GB 0.333, T4 0.021;
  - distinct 31;
  - exit code 1.

  If a value differs, stop and debug before Task 6.
- [ ] **Step 6: Commit** with message `feat(v2b): set-level R5 diagnostics and CLI; calibrated on Amendment A (template_probe 0.869, fixed 0.408, distinct 31)`.

### Task 6: Development-seed tuning harness and the recorded tuning log (iterative)

**Files:**
- Create: `capacitybench/tune_v2.py`, `tests/test_tune_v2.py`, `results/v2/tuning/rounds.jsonl`, `results/v2/tuning/tuning_log.md`, `results/v2/tuning/dev<N>/{tasks.jsonl,generation_log.jsonl,diagnostics.json}`
- Modify, during rounds only: `V2Params` defaults and `reference_configs_v2` in `capacitybench/generate_v2.py`; the synthetic profiles (`embed-large`, `rerank-xl`) and `price_multipliers` in `data/v2/profiles.json`; the tests in `tests/test_generate_v2.py` and `tests/test_profiles_v2.py` that pin those values.

**Interfaces:**
- Produces:
  - `round_spec(n: int, confirm: bool = False) -> tuple[str, int]`: `("dev{n}", 1000 + n)`, or `("dev{n}c", 2000 + n)` for a confirmation draw.
  - `fingerprint() -> str`: sha256 of `generate_v2.py` bytes + `data/v2/profiles.json` bytes.
  - `run_round(n, note: str, confirm=False, workers=None, root=REPO) -> dict`. It refuses if the git tree is dirty, if the round (or confirmation) already exists in `rounds.jsonl`, or if the namespace would be `v2b`. It calls `gen.generate(g2.main_slots_v2b(namespace=ns), [], seed=seed, sampler=g2.sample_task_v2, ...)`, then `set_metrics` and `r5_verdict`. It writes `dev<N>/diagnostics.json` and appends `{round, namespace, seed, fingerprint, git_head, note, metrics, verdict, all_pass, wall_s}` to `rounds.jsonl`.
  - `main(argv)` for `python -m capacitybench.tune_v2 --round N --note "..." [--confirm] [--workers 14]`.
- Consumes: `generate_v2.main_slots_v2b`, `generate_v2.sample_task_v2`, `set_diagnostics.set_metrics`, `set_diagnostics.r5_verdict`.

- [ ] **Step 1: Write the failing tests**

```python
def test_round_spec():
    assert tune.round_spec(3) == ("dev3", 1003) and tune.round_spec(3, confirm=True) == ("dev3c", 2003)
    assert all(tune.round_spec(n)[0] != "v2b" for n in range(1, 50))

def test_round_refuses_reuse_and_dirty_tree(tmp_path, monkeypatch):
    (tmp_path / "results/v2/tuning").mkdir(parents=True)
    (tmp_path / "results/v2/tuning/rounds.jsonl").write_text(json.dumps({"round": 3, "namespace": "dev3"}) + "\n")
    monkeypatch.setattr(tune, "_git_clean", lambda root: True)
    with pytest.raises(SystemExit, match="round 3"):
        tune.run_round(3, "x", root=tmp_path)
    monkeypatch.setattr(tune, "_git_clean", lambda root: False)
    with pytest.raises(SystemExit, match="uncommitted"):
        tune.run_round(4, "x", root=tmp_path)

def test_fingerprint_changes_with_params(tmp_path): ...  # same bytes -> same hash; one changed byte -> different

def test_round_end_to_end_with_fakes(tmp_path, monkeypatch):
    # gen.generate, set_metrics, _git_clean and _git_head monkeypatched; asserts the row keys, all_pass and the diagnostics file
```

- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_tune_v2.py`. Expected: `ModuleNotFoundError`.
- [ ] **Step 3: Implement** the Interfaces signatures. `_git_clean(root)` and `_git_head(root)` wrap `git status --porcelain` and `git rev-parse HEAD`.
- [ ] **Step 4: Run.** `$PT tests/test_tune_v2.py` → PASS. Then `$PT` → all pass. Commit with message `feat(v2b): dev-seed tuning harness (namespaces dev<N>, seeds 1000+N, R5 per round)`.
- [ ] **Step 5: Tuning rounds, following this decision procedure.**
  1. **Before each round**, write the round's section in `results/v2/tuning/tuning_log.md`: the hypothesis, which mechanism changes, and the old → new values. Commit the parameter change together with that section, then run `$PY -m capacitybench.tune_v2 --round N --note "<one line>" --workers 14` (round 1 uses the Task 3 starting values unchanged). Afterwards, add the result to the log: the metric table against R5, `by_stratum`, substitutions and empty slots, wall time, and the decision. Commit the `dev<N>/` outputs.
  2. **When a metric misses**, change only the mechanism that owns it, by one step:

     | Metric that misses | Mechanism and step |
     |---|---|
     | off `max_containers` < 0.25 | raise the lower `peak_mult` by +1.0 (max 6) or the upper by +3 (max 20); if `rate_cap_rps` clips more than 20% of high-branch tasks, slow the synthetic profiles (latency factor × 1.25) instead of raising the cap |
     | off `scaledown_window_s` < 0.25 | shift `gap_s` and `trough_s` toward shorter values (upper bound × 0.7, lower bound 10 → 5), or add one more burst |
     | off `buffer_containers` < 0.25 | give burst tasks the `(fastest, 4, 0, 2, 1, 16, 10)` reference with probability +0.15, or raise synthetic cold-start factors by +0.25 |
     | off `wait_ms` < 0.25 | `low_rate_frac` +0.1 (max 0.5), or add a `wait 20/50` member to the reference family |
     | GPU g share < 0.15 | for T4: `spot_frac` +0.15 or add 0.4 to the multiplier grid; for A100: lower the A100 latency factor of one synthetic profile by 0.1; for L4: the reverse |
     | `fixed_template` > 0.30 | the GPU and price levers first, then `peak_mult` |
     | `template_probe` > 0.60 | read `by_stratum`, then apply the knob lever whose share is furthest below 0.25 in the highest-scoring stratum |
     | `distinct` < 40 | widen the continuous ranges (usually fixed by the others) |

  3. **Limits.** Change at most 2 mechanisms per round. Never change `accept`, the screen bounds, sim, oracle or grade. Never drop or keep a task because of its score. Never look at a scored namespace.
  4. **Tightness levels.** Keep 0.6, 0.8, 1.0 and 1.5 unless a level is degenerate: ≥ 50% of its 24 slots are substituted or empty in 2 consecutive rounds. If one is, record it and ask the owner. A new level must still be matched by `inspect_task._tightness` (which is frozen), or it needs a `_tightness_v2` in `inspect_task_v2.py`.
  5. **Compute.** If a round's wall time exceeds 3 h on 14 workers, the next round must lower simulated load: lower `rate_cap_rps` or slow the profiles.
  6. **When to freeze.** Freeze when one round has `all_pass` true. If any metric is within 0.03 of its threshold (or distinct ≤ 43), first run one confirmation draw (`--round N --confirm`) with the same fingerprint, and freeze only if it also passes.
  7. **When to stop.** Report BLOCKED to the controller, with the full `rounds.jsonl` table and the binding constraint, if any of these happens:
     - 6 rounds without `all_pass`;
     - 2 consecutive rounds where a targeted metric moves the wrong way with no explanation in the log;
     - a fix would need a sim, oracle, grade or acceptance change;
     - a level is degenerate (rule 4).

**Blocked by finding 1 of `docs/tasks/01-v2-review-fixes.md`:** `generate_v2.slot_is_low_rate` keys the low-rate branch on the attempt's tightness, so a loosened attempt takes the sibling slot's branch (36 of 96 v2b slot/level pairs flip). The tuning rounds draw through it (`sample_task_v2`). Fix it under its own Deviations row, and remove the strict xfail on `tests/test_generate_v2.py::test_low_rate_branch_fixed_across_loosened_attempts`, before the freeze. Only rounds run after the fix, and their confirmation draws, count toward item 6.

- [ ] **Step 6: Freeze commit.** Add a "Frozen" section (fingerprint, passing round) to `tuning_log.md`. **Superseded (spec 10, "The scored seed"):** the fixed `V2B_SEED = 2026122301`, public since 2026-12-23, is not used. The freeze commit names a future drand round instead, and the seed is taken from that round into `data/v2/scored_seed.json`. Run `$PT` → all pass. Commit with message `freeze(v2b): generator and params frozen at fingerprint <sha>; R5 held on dev<N>`.

### Task 7: Draw the scored set once, verify, archive Amendment A

**Blocked by finding 1 of `docs/tasks/01-v2-review-fixes.md`:** see the note before Task 6 Step 6. Do not draw the set unless the fix landed before the freeze.

**Files:**
- Move (`git mv`):
  - `data/v2/tasks.jsonl` → `data/v2/superseded/tasks_amendment_a.jsonl`
  - `data/v2/generation_log.jsonl` → `data/v2/superseded/generation_log_amendment_a.jsonl`
  - `results/v2/search_baselines.csv` → `results/v2/superseded/search_baselines_amendment_a.csv`
  - `results/v2/oracle_verification.csv` and `results/v2/oracle_structure/` → `results/v2/superseded/`
- Create: `data/v2/tasks.jsonl`, `data/v2/generation_log.jsonl`, `results/v2/scored_set_diagnostics.json`
- Modify: `capacitybench/generate_v2.py` (`append_canary`; the CLI `main`), `capacitybench/slots.py` (defaults `V2_SLOT_BASE = 400`, `N_SLOTS = 48`, `REPLICATES = 2`), `tests/test_slots.py`, `tests/test_search.py` (`V2_TASKS_SHA256`), `tests/test_prompts_v2.py`, `tests/test_generate_v2.py`

**Interfaces:**
- Produces:
  - `generate_v2.BIGBENCH_CANARY` (the existing string) and `append_canary(path) -> None`. It appends `,"canary":"<string>"` before each line's closing `}` as text, and raises `ValueError` if any line already has a `canary`.
  - `generate_v2.main(argv)` for `--namespace NS --seed S --out PATH --log PATH [--workers N] [--force] [--scored]`. It refuses `v2b` without `--scored`, refuses `--scored` unless `--seed == V2B_SEED`, and refuses non-empty outputs without `--force`. (Superseded by spec 10: `--scored` reads the seed from `data/v2/scored_seed.json` and refuses a missing seed file or a non-empty output.)

- [ ] **Step 1: Write the failing tests**

```python
def test_append_canary_textual_and_idempotence_refused(tmp_path):
    p = tmp_path / "t.jsonl"; gen.write_jsonl(p, [tiny]); before = p.read_text()
    g2.append_canary(p); lines = p.read_text().splitlines()
    assert all(l.endswith(f',"canary":"{g2.BIGBENCH_CANARY}"}}') for l in lines) and lines[0][:-len(g2.BIGBENCH_CANARY) - 13] == before.splitlines()[0][:-1]
    assert gen.read_jsonl(p) == [tiny]
    with pytest.raises(ValueError):
        g2.append_canary(p)

def test_cli_refuses_scored_namespace_without_flag(tmp_path):
    assert g2.main(["--namespace", "v2b", "--seed", "1", "--out", str(tmp_path / "o"), "--log", str(tmp_path / "l")]) == 2

def test_committed_v2_task_file_is_the_scored_draw():
    ts = gen.read_jsonl(ROOT / "data/v2/tasks.jsonl"); m = slots.load_slots(ROOT / "data/v2/generation_log.jsonl")
    assert len(ts) == 96 and all(t.task_id.startswith("v2b-") for t in ts)
    assert Counter(slots.cluster_of(t.task_id, m) for t in ts) == Counter({f"s{c}": 2 for c in range(48)})
    assert not {"steady-embed-small-t0.8-k0-a0", "steady-rerank-large-t0.8-k0-a11"} & {t.task_id for t in ts}  # pilot tasks out
```

Edit the existing tests:
- `test_slots.py`: rename `test_v2_clusters_24_by_4` to `test_v2_clusters_48_by_2` (48 clusters, sizes {2}). `test_only_accepted_rows` uses slot_index 403 → cluster 3.
- `test_search.py`: `V2_TASKS_SHA256` = the new sha.
- `test_prompts_v2.py`: the canary test stays at 96 lines.

- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_generate_v2.py tests/test_slots.py`. Expected: `append_canary` is missing and the committed file is still Amendment A.
- [ ] **Step 3: Implement** `append_canary` and the CLI guard; flip the `slots.py` defaults; `git mv` the old files.
- [ ] **Step 4: Draw ONCE.** Run `$PY -m capacitybench.generate_v2 --scored --namespace v2b --out data/v2/tasks.jsonl --log data/v2/generation_log.jsonl --workers 14` (spec 10: the seed comes from `data/v2/scored_seed.json`, not from the earlier `--seed 2026122301`), then `$PY -c "from capacitybench.generate_v2 import append_canary; append_canary('data/v2/tasks.jsonl')"`.
- [ ] **Step 5: Verify.**
  - `$PY -m capacitybench.generate --check data/v2/tasks.jsonl` → `trace-hash check: 1440 traces match; 0 missing or mismatched` and `problems: 0`.
  - `$PY -m capacitybench.set_diagnostics --tasks data/v2/tasks.jsonl --workers 14 --json results/v2/scored_set_diagnostics.json` → exit 0.
  - If R5 fails: do NOT redraw. Record the failure in `tuning_log.md` and in a Deviations note for Task 11, return to Task 6 on dev seeds, and make the next scored draw use namespace `v2c` with a new `V2B_SEED`. (Superseded by spec 10: the draw is accepted as it falls, and R5 is reported, not acted on.)
  - A failed `generate --check` is a hard check: stop and debug, and never regenerate hashes.
- [ ] **Step 6: Run** `$PT` → all pass after setting the new sha in `test_search.py`. The existing `test_v2_task_file_pinned_and_baselines_cover_exactly_its_tasks` fails until Task 8; mark it `xfail(strict=True, reason="baselines regenerated in Task 8")` in this commit and remove the mark in Task 8.
- [ ] **Step 7: Commit** with message `data(v2b): scored set drawn once` (spec 10; the message names no seed or round).

### Task 8: Regenerate baselines, oracle verification and structure

**Files:**
- Create (regenerated): `results/v2/search_baselines.csv`, `results/v2/oracle_verification.csv`, `results/v2/oracle_structure/`
- Modify: `tests/test_search.py`

- [ ] **Step 1: Write the failing test** (extend the pinned-file test and remove the Task 7 xfail)

```python
def test_v2_task_file_pinned_and_baselines_cover_exactly_its_tasks():
    ...  # existing sha and task-id checks, new sha
    names = {r["baseline"] for r in rows}
    assert {"template_probe", "fixed_template", "plan_probe", "queueing_v2", "dev_exhaustive", "sibling"} <= names
    assert sum(r["baseline"] == "template_probe" for r in rows) == 96 * 4
```

- [ ] **Step 2: Run and see it fail.** Run `$PT tests/test_search.py::test_v2_task_file_pinned_and_baselines_cover_exactly_its_tasks`. Expected: KeyError or set mismatch (no CSV yet).
- [ ] **Step 3: Regenerate.** Run each command in the background and record wall times for the prereg:
  - `$PY -m capacitybench.search --tasks data/v2/tasks.jsonl --reps 10 --slots data/v2/generation_log.jsonl --workers 14 --out results/v2/search_baselines.csv`
  - `$PY analysis/verify_oracles.py --tasks data/v2/tasks.jsonl --workers 14 --out results/v2/oracle_verification.csv`, which must report 96/96 verified;
  - `$PY analysis/oracle_structure.py --tasks data/v2/tasks.jsonl --workers 14 --out results/v2/oracle_structure`.

  If `verify_oracles` is projected to exceed 24 h, run it on the replicate-0 tasks (48), and record that as a Deviation.
- [ ] **Step 4: Run.** `$PT` → all pass.
- [ ] **Step 5: Commit** with message `results(v2b): search baselines incl. template_probe and fixed_template, oracle verification and structure on the scored set`.

### Task 9: Prompt sentence (D2), knob name (N1), dev-trace ties (D1), Spearman NaN (D4)

**Files:**
- Modify: `capacitybench/prompts_v2.py`, `analysis/v2_report.py` (`dev_percentile`, `dev_percentile_rows`, V6 line), `analysis/report.py` (`spearman`)
- Test: `tests/test_prompts_v2.py`, `tests/test_v2_report.py`, `tests/test_report.py`

**Interfaces:**
- Produces:
  - `prompts_v2.RULES_V2: str`, equal to `v1.RULES` with one line replaced. `render` uses `RULES_V2`. `_INTRO[0..2]` say `` `scaledown_window_s` ``.
  - `v2_report.dev_percentile(task, c) -> tuple[float, float]`, returning `(share_lt, share_eq)`. `dev_percentile_rows` columns: `dev_lt`, `dev_eq`, `dev_midrank` (= lt + eq/2).
  - `report.spearman(x, y)` drops pairs where either value is NaN; fewer than 3 pairs → NaN.

Exact copy. Old line (must exist in `v1.RULES`):
`- efficiency = min(1, oracle_cost / your_cost), where oracle_cost is the mean held-out cost of the cheapest config on the grid that passes, and your_cost is your config's mean held-out cost.`

New line:
`- efficiency = min(1, oracle_cost / your_cost), where oracle_cost is the mean held-out cost of the oracle, the cheapest config on the grid that passes the oracle traces (5 other traces from the same process, separate from the held-out traces), and your_cost is your config's mean held-out cost; efficiency, and so the score, is capped at 1, even for a config cheaper than the oracle.`

- [ ] **Step 1: Write the failing tests**

```python
def test_v2_rules_state_oracle_traces_and_cap():
    assert OLD_LINE in v1.RULES and OLD_LINE not in v2.RULES_V2 and NEW_LINE in v2.RULES_V2
    assert v2.RULES_V2 == v1.RULES.replace(OLD_LINE, NEW_LINE)
    for v in v2.VARIANTS:
        s = v2.render(V2_TASKS[0], "oneshot", 8, v)
        assert "passes the oracle traces" in s and "capped at 1" in s
        assert "`scaledown_window`" not in s and "`scaledown_window_s`" in s

def test_dev_percentile_reports_ties(monkeypatch):
    p95s = iter([50.0, 40.0, 50.0, 50.0, 60.0, 70.0])
    monkeypatch.setattr(v2r.G, "evaluate", lambda t, c, seeds, fail_fast=False: [_sr(next(p95s)) for _ in seeds])
    assert v2r.dev_percentile(task, cfg) == (0.2, 0.4)

def test_spearman_drops_nan_pairs():
    nan = float("nan")
    assert report.spearman([0.9, 0.95, 1.0, 0.5], [0.1, 0.2, nan, 0.3]) == report.spearman([0.9, 0.95, 0.5], [0.1, 0.2, 0.3])
    assert math.isnan(report.spearman([1, 2, 3], [nan, 1, 2]))
```

In `test_facts_shared_with_v1_and_in_same_order`, replace `v1.RULES` with `v2.RULES_V2` for the v2 render (v1 keeps `v1.RULES`). `test_v1_render_byte_identical_to_snapshot` is unchanged and must pass.
- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_prompts_v2.py tests/test_v2_report.py tests/test_report.py`. Expected: 3 failures.
- [ ] **Step 3: Implement.** Build `RULES_V2` with `assert OLD_LINE in v1.RULES` at import time. In the V6 line, print `n_models` and list the models excluded with an undefined headroom gain; the raw gain stays in `headroom.csv`.
- [ ] **Step 4: Run.** `$PT` → all pass; `bash scripts/reproduce.sh` step 5a still reports PASS (v1 CSVs byte-identical).
- [ ] **Step 5: Commit** with message `fix(v2): prompt names the oracle traces and the cap (D2), scaledown_window_s (N1); dev-trace ties (D1); Spearman drops NaN (D4)`.

### Task 10: Analysis for the 48 × 2 design (V2 exploratory, V3 comparator, Holm over 3, power)

**Files:**
- Modify: `analysis/v2_report.py`, `analysis/variant_compare.py`
- Test: `tests/test_v2_report.py`, `tests/test_variant_compare.py`

**Interfaces:**
- Produces, in `v2_report.py`:
  - `CONFIRMATORY = (("V3", "two-sided"), ("V4", "two-sided"), ("V5", "two-sided"))`. `confirmatory_block` header: `Confirmatory family (Holm across V3-V5; predicted sign > 0 for all three)`. It never runs Holm over fewer than three.
  - V2 lines are prefixed `V2 (exploratory)` and never enter `confirm`.
  - `v3_comparator(base_records: list[dict]) -> str`: `"template_probe"` if its cluster-free mean of task means (over tasks both arms have) is strictly greater than `plan_probe`'s, else `"plan_probe"`. It runs on records already filtered by `filter_baseline_delta`. The V3 line prints both means and the chosen arm, and the V3 secondary max-T uses that arm.
  - `V4 reference (descriptive): <opus> oneshot - fixed_template` line, outside the family.
  - `cluster_design_problems(...)` requires `len(ids) == S.N_SLOTS * S.REPLICATES`, `S.N_SLOTS` clusters, sizes `{S.REPLICATES}`. Message: `96 tasks in 48 clusters of 2`.
  - `subset_ids_v2` implements the §6.2 balanced 24-task rule (replicate 0; tightness {0.6, 1.0} for even (shape, profile) pair index, {0.8, 1.5} for odd).
  - The V7 stability line is at k = `S.N_SLOTS`.
  - `SIGN_FLIP_EXACT_MAX = 48`.
  - `mde(sigma: float, G: int, m: int, rho: float, alpha: float) -> float` = `(t_crit(G-1, alpha) + t_crit(G-1, 0.4)) * sigma * sqrt((1 + (m-1)*rho) / (m*G))`.
  - V8 label: `V8 dev_exhaustive (dev-trace search reference) pass rate`.
- Produces, in `variant_compare.py`: the subset check `len(ids) == 24` (24 tasks in 24 distinct clusters, chosen by the §6.2 rule), and `subset_ids_v2` implements that rule.

- [ ] **Step 1: Write the failing tests**

```python
def test_confirmatory_family_is_v3_v5():
    L = v2r.confirmatory_block({"V3": (0.2, 0.001), "V4": (0.1, 0.02), "V5": (0.3, 0.0001)})
    assert "Holm across V3-V5" in L[0] and not any(l.strip().startswith("V2") for l in L)
    assert "verdict=confirmed" in [l for l in L if "V4" in l][0]  # Holm p for V4 = 2*0.02 = 0.04 < 0.05

def test_v3_comparator_picks_stronger_tie_plan_probe():
    recs = _base("template_probe", [0.9, 0.7]) + _base("plan_probe", [0.5, 0.6])
    assert v2r.v3_comparator(recs) == "template_probe"
    assert v2r.v3_comparator(_base("template_probe", [0.5, 0.6]) + _base("plan_probe", [0.5, 0.6])) == "plan_probe"

def test_cluster_design_48_by_2():
    ids = [f"t{i}" for i in range(96)]; sl = {t: i % 48 for i, t in enumerate(ids)}
    assert v2r.cluster_design_problems(ids, sl, full_set=True) == []
    bad = {t: i % 24 for i, t in enumerate(ids)}
    assert "48 clusters of 2" in v2r.cluster_design_problems(ids, bad, full_set=True)[0]

def test_sign_flip_exact_at_48_clusters():
    rng = np.random.default_rng(0); d = {f"t{c}_{k}": float(rng.normal(0.1, 0.3)) for c in range(48) for k in range(2)}
    cl = {t: t.split("_")[0] for t in d}
    p1, p2 = v2r.sign_flip_p(d, cl, seed=1), v2r.sign_flip_p(d, cl, seed=2)
    assert p1 == p2 and (p1 * 2.0**48) == round(p1 * 2.0**48)

def test_mde_reproduces_old_table_and_new_design():
    assert [round(v2r.mde(0.385, 24, 4, r, 0.0125), 3) for r in (0.05, 0.25, 0.5)] == [0.150, 0.185, 0.222]
    assert [round(v2r.mde(0.385, 48, 2, r, 0.05 / 3), 3) for r in (0.05, 0.25, 0.5)] == [0.134, 0.146, 0.160]
    assert [round(v2r.mde(0.44, 48, 2, r, 0.05 / 3), 3) for r in (0.05, 0.25, 0.5)] == [0.153, 0.167, 0.183]

def test_subset_is_replicate_zero_of_each_cell(tmp_path): ...  # synthetic log at 400..495 → the 48 ids at 400..447
```

Edit the existing tests: those that build 24 × 4 synthetic clusters keep working, because the functions are generic. Update the tests that assert the "96 tasks in 24 clusters of 4" message, the four-member family, and variant-subset size 24.
- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_v2_report.py tests/test_variant_compare.py`. Expected: several failures (family of four, 24-cluster message, MC sign-flip differs by seed, no `mde` or `v3_comparator`).
- [ ] **Step 3: Implement** the Interfaces. Check that `sign_flip_p` at G = 48 finishes in under 30 s and under 1.5 GB of memory (2 × 2^24 sums); if not, report BLOCKED rather than falling back to Monte Carlo silently.
- [ ] **Step 4: Run.** `$PT` → all pass.
- [ ] **Step 5: Commit** with message `feat(v2_report): V2 exploratory (B2), Holm over V3-V5, V3 comparator = stronger of template_probe/plan_probe, fixed-template reference, 48x2 design, exact sign-flip at 48, mde`.

### Task 11: Pre-registration, thesis, plan, AGENTS and README updates

**Files:**
- Modify: `docs/v2/preregistration.md`, `docs/thesis.md` (the v2 follow-up line near A9), `docs/process/plan.md` (v2 pointer), `AGENTS.md` (shorthand row "slot" → "cell"; rule 10 v2 frozen list adds `data/v2/profiles.json`, `capacitybench/{generate_v2,set_diagnostics,tune_v2}.py`, `results/v2/tuning/`, `results/v2/scored_set_diagnostics.json`), `data/v2/README.md`
- Create: `tests/test_prereg_v2.py`

- [ ] **Step 1: Write the failing tests**

```python
PREREG = (ROOT / "docs/v2/preregistration.md").read_text()

def test_prereg_pins_current_task_file():
    assert hashlib.sha256((ROOT / "data/v2/tasks.jsonl").read_bytes()).hexdigest() in PREREG

def test_prereg_design_and_family():
    assert "96 tasks in 48 cells" in PREREG and "(slot_index − 400) % 48" in PREREG
    assert "Holm's step-down correction across these three" in PREREG and "V2 (exploratory" in PREREG

def test_prereg_v3_comparator_matches_registered_code():
    rows = v2r.filter_baseline_delta(list(csv.DictReader(open(ROOT / "results/v2/search_baselines.csv"))), search.DELTA_STAR)
    assert f"V3 comparator: `{v2r.v3_comparator(v2r.baseline_records(rows))}`" in PREREG

def test_prereg_power_table_matches_mde():
    for s in (0.385, 0.44):
        for r in (0.05, 0.25, 0.5):
            assert f"{v2r.mde(s, 48, 2, r, 0.05 / 3):.3f}" in PREREG

def test_no_ceiling_label_for_dev_exhaustive():
    for p in ("docs/v2/preregistration.md", "docs/thesis.md", "README.md", "results/README.md"):
        assert "ceiling reference" not in (ROOT / p).read_text()
```

- [ ] **Step 2: Run and see them fail.** Run `$PT tests/test_prereg_v2.py`. Expected: 5 failures.
- [ ] **Step 3: Edit the docs surgically, re-reading each file just before you edit it.**
  - **§1:**
    - new sha;
    - design "96 tasks in 48 cells: 3 shapes × 4 profiles (2 synthetic) × 4 tightness levels, 2 replicates";
    - construct wording per D3 (scores are capped against a config chosen on oracle traces);
    - the pilot tasks are not in the scored set.
  - **§2:**
    - cluster rule `(slot_index − 400) % 48`;
    - df 47;
    - the exact sign-flip over 2^48 sign vectors;
    - "96 tasks in 48 cells".
  - **§3:**
    - the family is V3–V5 (Holm across three);
    - the V3 comparator rule and its realised value (`V3 comparator: \`<name>\``);
    - V2 moves to §6.1 as exploratory, with the B2 reason;
    - the fixed-template reference sits beside V4.
  - **§4:** α = 0.0167, m = 2, G = 48, design effect (1 + ρ), and the `mde` values (0.134 / 0.146 / 0.160 and 0.153 / 0.167 / 0.183). V2 power becomes descriptive.
  - **§5:**
    - `template_probe` definition and GPU rule;
    - `fixed_template`;
    - `dev_exhaustive` is the "dev-trace search reference".
  - **§6.1:**
    - V7 at k = 48;
    - dev-trace position reports `<`, `=` and the mid-rank (D1);
    - V6 drops undefined headroom (D4).
  - **§6.2:** the variant subset stays at 24 tasks so variant-run cost is unchanged (controller ruling): order the 12 (traffic shape, profile) pairs lexicographically; for pair index i take the replicate-0 task at tightness levels {0.6, 1.0} when i is even and {0.8, 1.5} when i is odd. Each tightness level then appears 6 times and every shape × profile pair twice.
  - **§7:** the cluster-design check is 48 × 2.
  - **§8:** commands, plus `python -m capacitybench.set_diagnostics --tasks data/v2/tasks.jsonl`.
  - **§9 ledger:**
    - the Amendment-A set and everything seen on it (red-team: template_probe 0.869, pass 0.885; fixed 0.408; plan_probe 0.524; queueing_v2 0.486; dev_exhaustive 0.768; D2: 17 of 96 tasks beatable);
    - every dev round's R5 metrics (`rounds.jsonl`);
    - the scored-set R5 diagnostics;
    - the new baseline table.
  - **§10:**
    - synthetic profiles and spot-style price multipliers;
    - D2 cap;
    - B1 limitation text updated with the new pinned shares.
  - **Deviations:** one row per change (B1 redesign; R2 V2 out; R4 V3 rule; R3 profiles; R6 frozen-file changes; N1, N2, D1, D4; G = 48; pilot tasks out; Amendment-A files archived; any Task 7 R5 failure and redraw), each with its reason.
  - **Elsewhere:**
    - the thesis v2 line says "96 tasks in 48 cells" with the same pointer;
    - plan.md is edited in the same commit;
    - `data/v2/README.md` describes the new set, the profiles file and the canary.
- [ ] **Step 4: Run.** `$PT` → all pass.
- [ ] **Step 5: Commit** with message `docs(v2b): pre-registration Amendment B — 48x2 design, V2 exploratory, V3 comparator rule, power for G=48, ledger and Deviations; thesis/plan/AGENTS/README in step`.

### Task 12: Final verification

- [ ] **Step 1:** `$PT` → all pass. Record the test count.
- [ ] **Step 2:** `bash scripts/reproduce.sh` → `REPRODUCED` (v1 sha, `generate --check`, v1 CSVs byte-identical, oracle answers 1.0).
- [ ] **Step 3:** `git diff frozen-v1 -- data/tasks.jsonl data/profiles.json capacitybench/schema.py capacitybench/traffic.py capacitybench/sim.py capacitybench/grade.py capacitybench/prompts.py capacitybench/inspect_task.py` → empty. Also `git diff main -- capacitybench/sim.py capacitybench/oracle.py capacitybench/grade.py capacitybench/traffic.py` → empty.
- [ ] **Step 4:** `$PY -m capacitybench.generate --check data/v2/tasks.jsonl` → `problems: 0` (1440 traces match). `$PY -m capacitybench.set_diagnostics --tasks data/v2/tasks.jsonl` → exit 0, with values equal to `results/v2/scored_set_diagnostics.json`.
- [ ] **Step 5:** `$PY -m capacitybench.search --tasks data/v2/tasks.jsonl --reps 10 --slots data/v2/generation_log.jsonl --workers 14 --out /tmp-free path in scratch` → `cmp` with `results/v2/search_baselines.csv` succeeds (deterministic).
- [ ] **Step 6:** Hand off to the controller: the 2-task Haiku harness pilot on `data/v2/tasks.jsonl`, both modes, 1 epoch, `--log-dir logs-v2-pilot-b` (never `logs-v2`). Its result is a Deviations row.
- [ ] **Step 7:** Use superpowers:finishing-a-development-branch. Do not tag or merge; the owner does both.

---

**Self-review notes:**
- Spec coverage: R1 → Tasks 2, 3 and 7; R2 and R4 → Tasks 10 and 11; R3 → Task 1; R5 → Tasks 5–7; R6 → Tasks 1–3, 7 and 9; generator changes → Task 3; tuning protocol → Task 6; baselines → Tasks 4 and 8; D1, D2, D4 and N1 → Task 9; N2 → Task 3; analysis and prereg → Tasks 10 and 11; 24 → 48 → Tasks 2, 7 and 10; pilot tasks out → Tasks 7 and 11.
- Names are consistent across tasks: `sample_task_v2`, `main_slots_v2b`, `template_probe_search`, `fixed_template_config`, `set_metrics`, `r5_verdict`, `v3_comparator`, `mde`, `RULES_V2`.

---

## Summary

The plan has 12 tasks:

1. **v2 profiles:** a new `data/v2/profiles.json` with `embed-large` and `rerank-xl` marked synthetic, plus the price multipliers 0.5–1.0. The v1 `data/profiles.json` stays byte-identical, pinned by its sha.
2. **Task IDs, slots and the generator hook:** namespaced task IDs (`v2b-…` for scored, `dev<N>-…` for tuning), 48 cells × 2 at slot index 400, a `sampler` hook added to generate.py, a guard against old cluster maps, and a test that v1 sampling still reproduces every committed v1 task.
3. **The v2 sampler:** peaks as 3–12× one container's throughput (with a rate cap), burst gaps 10–200 s, diurnal troughs 10–200 s, spot prices, a reference-config family, low-rate tasks, and the N2 rounding fix.
4. **New baselines in search.py:** `template_probe` (fastest GPU plus the cheapest per unit of throughput, each with min_containers 0/1/2/4) and `fixed_template`.
5. **R5 diagnostics and CLI:** calibrated against the current 96-task set (the one the new set replaces), which must give template_probe about 0.869, fixed 0.408 and 31 distinct configs.
6. **Tuning harness and log:** development rounds `dev1`–`dev6`, a table of which setting to change for each missed metric, at most 2 changes per round, a confirmation draw when a metric is close to its threshold, and rules for when to stop and report BLOCKED.
7. **The scored draw:** drawn once (namespace `v2b`, seed from a future drand round named in the freeze commit, in `data/v2/scored_seed.json`; spec 10 replaced the earlier fixed seed 2026122301, public since 2026-12-23), then checked for R5, the trace hashes, the canary and `--check`. The old files are archived, and a failed R5 is recorded, not redrawn. Outcome: 129 tasks in 48 cells, sha256 `24717be8…1ac7` (`docs/v2/preregistration.md` section 9).
8. **Regenerated results:** the baseline CSV (now with template_probe and fixed_template), exhaustive oracle verification and oracle structure.
9. **Prompt and small fixes:** the oracle-traces and score-cap sentence (D2), `scaledown_window_s` (N1), ties reported in the dev-trace position (D1), and NaN dropped in Spearman (D4).
10. **Analysis for 48 × 2:** V2 exploratory, Holm over V3–V5, the V3 comparator rule, the fixed-template line beside V4, the 48 × 2 cluster checks, an exact sign-flip test at 48 clusters, and a power function. The new minimum detectable effects are 0.134/0.146/0.160 for σ 0.385 and 0.153/0.167/0.183 for σ 0.44.
11. **Docs:** pre-registration rows and ledger, thesis, plan, AGENTS frozen list and the data README, with tests that the docs match the code.
12. **Final verification:** v1 reproduces byte for byte, the frozen files are unchanged, and the Haiku pilot is handed to you.

**Spec conflicts and open risks:**
- **Seeds come from the task ID, not the generator seed.** Re-drawing under the same task IDs would reuse the old trace seeds, including held-out ones. So "fresh seeds" requires the namespace prefix in Task 2.
- **"One sentence in prompts_v2.py" (R6) is too narrow.** The N1 fix also touches all three intro paraphrases.
- **The spec calls `embed-small` and `rerank-large` measured, but they are not.** Both have synthetic latency tables; only embed-small's cold starts were measured on Modal.
- **Compute could balloon.** 3–12× one container's throughput means about 500–7,000 rps for embed-small. The simulator runs about 1 µs per request, so this is roughly 10–100× today's generation load. A full draw took 21 minutes before, and generation, `dev_exhaustive` and exhaustive oracle verification may each take hours. The plan handles this with a rate cap, slower synthetic profiles and a 3-hour budget per tuning round.
- **48 clusters is past the exact sign-flip limit.** The code caps exact enumeration at 40 clusters, so at 48 it would silently switch to Monte Carlo. Task 10 raises the cap to 48 and checks time and memory.
- **Variant subset (ruled):** kept at 24 tasks by a balanced rule (§6.2), so variant-run cost is unchanged.
- **Changing a tightness level would break the frozen `_tightness` parser.** The plan keeps the four levels; any change has to go to the owner.
- **The template_probe GPU rule is my choice and must be written into the prereg.** It reproduces the red-team's L4/A100 pair on the current set.
- **A failed R5 on the scored draw restarts the cycle.** It sends the work back to dev tuning, and the next scored draw would use namespace `v2c`.

### Critical Files for Implementation
- capacitybench/generate.py
- capacitybench/search.py
- capacitybench/slots.py
- analysis/v2_report.py
- docs/v2/preregistration.md