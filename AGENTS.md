# CapacityBench: instructions for agents

Read this file before touching anything in this repo.

**What this is.** CapacityBench is our team's entry for the Systems track (sponsored by Modal) of the Frontier AI Evals Hackathon at Cornell, 2026-12-05. It is an eval of AI agents. Each task describes:
- a batched inference endpoint;
- its GPU options and prices;
- its traffic;
- its targets: a p95 latency limit, a served-fraction floor and an idle-spend budget.

The agent picks a Modal deployment config: the GPU, `@modal.batched(max_batch_size, wait_ms)`, `min_containers`, `buffer_containers`, `max_containers` and `scaledown_window`. A deterministic simulator grades that config on traffic the agent never saw, against the cheapest config that passes (the "oracle"):

`score = passed × min(1, oracle held-out cost ÷ agent held-out cost)`

Both costs are means over the same 5 held-out traces. In code the numerator is `OracleResult.heldout_cost_usd`, not `oracle_cost_usd` (the oracle-seed mean, which only the search uses).

## 1. Read in this order

**At the event (2026-12-05, from 15:15):** read [`docs/process/team-brief.md`](docs/process/team-brief.md) first. It gives the current status, who does what, and the extra rules for the rest of the event.

| # | File | Role |
|---|---|---|
| 1 | `AGENTS.md` (this file) | How to work here |
| 2 | [`docs/thesis.md`](docs/thesis.md) | **The spec.** It defines the simulator's behaviour, targets, grid, oracle, scoring and hypotheses. If the plan and the thesis disagree, the thesis wins: flag the conflict, don't pick silently. |
| 3 | [`docs/process/plan.md`](docs/process/plan.md) | **The build plan.** Read *Global Constraints*, *Review Focus* and *Shared interfaces* in full, then your own task. |
| 4 | [`docs/explainer.md`](docs/explainer.md) | Optional: a plain-language walkthrough for orientation. It is not normative; if it disagrees with the thesis or plan, they win. |
| 5 | [`docs/process/reports/AI frontier evals hackathon ideas.md`](docs/process/reports/AI%20frontier%20evals%20hackathon%20ideas.md) | Optional background: the 2026 evals landscape, and why we chose this project |

**Ignore:**
- any other copy of the plan, for example under `~/.claude/plans/`. Those are stale drafts.
- the "throwaway pre-event prototype" cited in thesis A8. It is not in this repo; don't look for it.

## 2. Shorthand used in the docs

| Term | Meaning |
|---|---|
| A1–A10 | Sections of `docs/thesis.md`. A5 = design and simulator semantics, A6 = grader validity, A7 = hypotheses, A8 = gate rules and running status, A9 = results and disclosures. |
| H1–H6 | Pre-registered hypotheses (thesis A7) |
| G1, G2, G3 | Gates, in wall-clock time on 2026-12-05:<ul><li>G1 at 14:45: simulator validated, compute benchmark, walking skeleton.</li><li>G2 at 15:45, slipping to 16:20 at the latest: pilot, then freeze.</li><li>G3 when the full run is launched (15:50–16:20).</li></ul>Submission is due at 18:00, and we submit by 17:45. The decision rules are in thesis A8. |
| warm-up | The first 60 s of every trace (t < 0). It is simulated but not measured or billed. |
| P1, P2, P3 | The three people. See section 3. Priorities are words, never "P" labels: **must** (before G2), **required-late** (after the full run is launched), **stretch**. |
| `oneshot`, `loadtest` | The two agent modes. `loadtest` adds 8 budgeted `load_test` calls on the dev trace. |
| dev / oracle / validation / held-out seeds | Traffic for the agent's load tests (1 seed), for choosing the oracle (5), for checking the oracle's robustness when accepting a task (5), and for grading (5). They are disjoint, and come from `schema.derive_seed`. |
| oracle | The cheapest config on the grid that meets every target on at least 4 of 5 oracle traces |
| pass | Meeting every target on at least 4 of 5 held-out traces |
| naive, over-provision, heuristic, random | Non-LLM baselines (thesis A5) |
| slot, tightness, reserve | Generation: 24 slots = 3 scenarios × 2 profiles × 4 tightness levels; reserve tasks are spares for the G2 swap rule |
| nearest-rank p95 | `np.percentile(lat, 95, method="inverted_cdf")`. A trace meets the p95 target exactly when at most 5% of its requests exceed it. |
| fail-fast | Stopping a simulation once failure is certain. Used only by the oracle and acceptance checks. |
| `frozen-v1` | The git tag at G2, after which the task set and grader may not change |

## 3. Who owns what

Fill in the names at kickoff.

| Role | Person | Owns (plan tasks) |
|---|---|---|
| P1 | _(name)_ | Task 2 simulator, Task 4 oracle, Task 9 Modal calibration; the G2 freeze (tag and sha) and the Task 8 fresh-clone check |
| P2 | _(name)_ | Task 1 schema, traffic and profiles; Task 3 grader; Task 5 generator; Task 9 free-form probe; Task 8 write-up |
| P3 | _(name)_ | Task 1b GPU measurement; Task 6 prompts and Inspect, including the G2 pilot and `models.txt`; Task 7 full runs and analysis; `scripts/modal_teardown.sh`; the final submission |

Task 10 (stretch) belongs to whoever is free. An agent works on the tasks its human owns, unless that human says otherwise.

## 4. How to pick up a task

1. **Check what is done.** Pull `main`. A task is done when its commit (the message in the task's last step, for example `feat: grader and CLI`) is on `main` and `pytest -q` passes. Look with `git log --oneline main`.
2. **Isolate yourself.** Work in your own git worktree, on a branch named `task-<N>-<slug>`, for example `git worktree add ../cb-task3 -b task-3-grader`. Never share a checkout with another agent.
3. **Follow the steps in order.** Write the tests the task names, watch them fail, implement, and watch them pass. Use the exact names, signatures, values and commit messages in the plan.
4. **If something another task produces isn't on `main` yet:** code against its signature in the plan (*Shared interfaces* and the *Interfaces* blocks), and stub it in your tests. Don't write the other task's module yourself.
5. **Before merging:** rebase on `main` and run `pytest -q` (the whole suite, not just your file). Merge only when it is green.
6. **If the plan is wrong or ambiguous:** make the smallest choice consistent with the thesis, write it in the commit message as `Ruling: <what you decided> — <why>`, and tell your human. Never diverge silently.
7. **Gate outcomes and measured numbers** (simulations per second, oracle wall time, substitutions) go into thesis A8. Results and disclosures go into A9.

## 5. Interfaces are a contract

- `capacitybench/schema.py` is pushed by 13:45, and every module codes against it.
  - Don't rename, remove or retype a field or signature in it without telling all three people.
  - Adding an optional field is fine, if you announce it.
- The *Interfaces* block of each task is the contract between tasks. Match it exactly.
- `tests/conftest.py` holds only fixtures shared across modules (`hand_gpu`, `tiny_task`, `tiny_task_with_oracle`). Keep fixtures that only your module uses in your own test file.

## 6. Rules you must not break

Each of these holds up the benchmark's validity. A "simplification" here quietly invalidates every result.

1. **No LLM anywhere** in grading, task generation or the oracle.
2. **Never show the agent** any seed (held-out, oracle, validation or dev), the oracle config or any trace. `render()` describes traffic only by its parameters.
3. **p95 is nearest-rank,** computed in one place: `sim.p95(lat)`, with dropped requests as `inf`. Never use NumPy's default interpolation. With it, fail-fast becomes inexact and drops can produce NaN (thesis A6).
4. **Buffer containers count only while at least one request is outstanding.** With no traffic, the count falls to `min_containers` after `scaledown_window_s`.
5. **Fail-fast only in the oracle and acceptance,** never in `grade` or `load_test`.
6. **Determinism.**
   - All randomness comes from `np.random.default_rng(seed)`.
   - Events are ordered by `(time_ms, seq)`.
   - No wall-clock time, global RNG, or dependence on set order anywhere in results.
7. **The grid is exactly as in thesis A5,** unless the G1 shrink rule (thesis A8) is applied and recorded there. An off-grid answer is invalid and scores 0; never round it to the nearest value.
8. **Don't change the oracle's lower bound** without re-running `test_lower_bound_valid` and `test_pruned_equals_exhaustive`.
9. **Reproducibility.**
   - numpy is pinned to an exact version; don't upgrade it.
   - Each task stores a `trace_sha256` per seed, and the grader refuses to score on a mismatch.
   - Never "fix" a mismatch by regenerating the hashes.
10. **After the `frozen-v1` tag,** the following files are frozen. Changing any of them needs the team's agreement, a new tag, and a disclosure in A9.
    - `data/tasks.jsonl`, `data/profiles.json`, `pyproject.toml`, `models.txt`
    - `capacitybench/{schema,traffic,sim,grade,prompts,inspect_task}.py`
    - **v2:** after the `frozen-v2` tag, the following are frozen on the same terms: team agreement, a new tag, and a disclosure in A9. The confirmatory tests in `docs/v2/preregistration.md` depend on all of them.
      - `data/v2/tasks.jsonl`, `data/v2/generation_log.jsonl` (the slot clusters), `models_v2.txt`, `results/v2/search_baselines.csv`
      - `docs/v2/preregistration.md` itself (later changes go in its Deviations table)
      - the same `capacitybench/` files above, plus `capacitybench/{prompts_v2,inspect_task_v2,slots,search,analytic,oracle,generate}.py` (`search.py` and `analytic.py` import from `generate.py`)
      - `scripts/run_all.sh` (the registered run command)
      - `modal_serving/*.py` (the open-weight serving apps: context, parsers, revisions, vLLM version)
      - `analysis/{v2_report,sensitivity,robust_regrade,calibrate_v1,variant_compare}.py` and the modules they import: `analysis/{report,_logs,slack}.py`
      - `data/v2/prices.json` (the dated price sheet passed to `v2_report --prices`)
      - from spec 10 (`docs/tasks/10-frozen-v2.md`, "What may change"):
        - `capacitybench/{generate_v2,set_diagnostics,shortcut_gate,tune_v2,realism}.py`
        - `analysis/{profile_settings,robustness_arms,scored_set_gate}.py`
        - `data/v2/{profiles_rebuilt,profiles_v2b,profiles_embed_ext,subsecond_fit,realism_reference,tierc_results,replicates,scored_seed}.json`
        - `data/measured/bge_m3_ext/` (the sweep file and `session.json`)
        - `results/v2/profile_choice.json`, `results/v2/{scored_set_diagnostics,scored_set_gate,seed_audit}.json` and `results/v2/tuning/`
        - `docs/tasks/{02-tierc-reporting,10-frozen-v2}.md`
        - `requirements-lock.txt`
      - from spec 14 (`docs/tasks/14-secondary-models.md`; tag `frozen-v2.2`): `models_v2_effort_{low,high}.txt` (the effort-sweep models files) and `docs/tasks/14-secondary-models.md`
11. **Choose reserve swaps at G2 by baseline difficulty,** never by pilot-model scores, and never swap out a pilot task. The H5 model pair is named in `models.txt` before the freeze.
12. **60 s warm-up.** Only requests arriving at t ≥ 0 are measured, and billing and idle spend count from t = 0. Unit tests pass `warmup_s=0`.
13. **The oracle's mean cost uses full simulations only.** A trace that fail-fast cut short is re-simulated without fail-fast before its cost enters a mean.
14. **Held-out traces grade; they never decide whether a task's oracle is good enough.** The oracle's ≥ 4-of-5 acceptance check runs on the validation seeds. The oracle's held-out passes are recorded and reported, never used to reject.

## 7. Modal, money and secrets

- **Credits.** The team has $280 of Modal credit. The plan's Global Constraints give a cap per activity. Total spend over $120 stops all optional Modal work, and that stop overrides the caps, which add up to $130.
- **Models we evaluate:** API models on our API credits, plus 1–2 open-weight models that we serve on Modal with vLLM (OpenAI-compatible, with tool calling enabled). Each model and its generation settings go in `models.txt` before the freeze.
- **Timeouts.** Every Modal function sets `timeout=`.
- **Teardown.** After every Modal session, run `scripts/modal_teardown.sh` and check `modal app list`. An app left deployed with `min_containers > 0` bills every second.
- **Check APIs first.** Before writing code against Modal or Inspect, check the current API with Context7 (`/websites/modal`, `/ukgovernmentbeis/inspect_ai`). Both change quickly.
- **Secrets.** Never commit API keys or Modal tokens. Use environment variables or `.env`, which is gitignored.

## 8. Commands

These work once the relevant task has landed.

Use Python 3.11 (the scored run used 3.11.12). The commands below assume the venv is activated (`source .venv/bin/activate`).

```bash
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt   # the exact versions of the scored run
uv pip install --python .venv/bin/python -e '.[dev]'                # with plain pip: .venv/bin/pip install -r requirements-lock.txt && .venv/bin/pip install -e '.[dev]'
pytest                                           # whole suite; must be green before any merge (-q is already in addopts)
python -m capacitybench.generate --check data/tasks.jsonl
python -m capacitybench.grade --tasks data/tasks.jsonl --answers answers.jsonl --out results.jsonl
inspect eval capacitybench/inspect_task.py -T mode=oneshot --model anthropic/claude-haiku-5-5 --limit 2   # 2 tasks × 3 epochs (the default) = 6 samples
bash scripts/run_all.sh && python analysis/report.py logs/
# Do not run after frozen-v1 (it refuses without --force): how data/tasks.jsonl was made
# python -m capacitybench.generate --n 24 --seed 0 --out data/tasks.jsonl
```

A fresh clone of `impl/capacitybench` (2aa4118) ran these steps green on 2026-12-05: install from the lock, 194 tests passed, the `data/tasks.jsonl` sha256 and 360 trace hashes matched, a live Haiku eval scored in both modes, and `report.py` reproduced the result CSVs byte for byte. `scripts/run_all.sh` end to end and the Modal-served models were not run from a clone.

## 9. Editing the docs

- **Other agents edit the plan and thesis too.** Re-read a file right before you edit it, change it surgically, and never rewrite it wholesale.
- **Keep the thesis and plan consistent.** If you change one, update the other in the same commit.
- **If the explainer drifts,** tell your human that `docs/explainer.md` is out of step.
