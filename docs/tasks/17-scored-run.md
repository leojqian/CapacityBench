# 17: the v2 scored run

**Who:** Leo (owner) and Claude. **Cost of this spec:** $0. It writes the run plan, a dated price sheet for the non-registered models, a preflight script with tests, and one prereg Deviations row. No model or Modal app was called; the prices were read on the web. **Cost of the run:** estimate **$1,675–2,939** (API $1,547–2,607, Modal $127–332), hard cap **$3,400** (API $3,000, Modal $400); see "Money". **Size:** about a day of wall time once launched, mostly the Kimi and Gemini runs.

**The run starts only when every gate below holds,** including the owner's explicit go-ahead on the cost. Writing this spec is not a go-ahead.

## What the run is

The registered v2 run (preregistration sections 1, 6.2, 7 and 8) plus what specs 13 and 14 added:

- **Registered models:** the 7 `# REGISTERED:` lines of `models_v2.txt`, both modes, 3 epochs, all 129 tasks of `data/v2/tasks.jsonl` (sha256 `24717be88c70c57c813c52175313d6ed12b26dd95c660fce641b1d23d83b1ac7`), variant 0, into `logs-v2`.
- **Prompt variants 1 and 2** (preregistration section 6.2): the same 7 models, both modes, 3 epochs, the 24-task subset, into `logs-v2-variant1` and `logs-v2-variant2`.
- **Secondary models** (spec 14): `openai/gpt-6.3-astra`, `google/gemini-4-neon`, `anthropic/claude-opus-5-6` and `openai-api/moonshot/kimi-k3.1-pro`, both modes, 3 epochs, all 129 tasks, into `logs-v2-secondary` (spec 14, PR #23 at a8dd5ec: its own directory, so no registered analysis reads a secondary log; this moves gpt-6.3-astra out of `logs-v2`, which spec 14 discloses). Descriptive only.
- **Elicitation arms** (spec 13, exploratory): the budget curve, the code-execution arm and the effort sweep, each in its own log directory.

It does not change the scored set, the grader, the oracle, the registered hypotheses or any frozen file.

## Gates (all required before the first paid call)

`RUN_TAG` is the tag the run is launched from (see Ruling 1). **Order:** G1 holds and specs 13, 14, 15 and 17 are merged; then the owner gives the go-ahead on the cost and it is committed to `v2-integrate` as Deviations "spec 17 row (b)"; only then is `RUN_TAG` cut, on a commit that contains specs 13–15, 17 and row (b). So every gate is checked at the tag, and its output pasted into the run sheet, before stage 0. Rows appended after the tag (reruns, spend, stops) are run records (see the `git` check) and do not move the tag.

| ID | Gate | Command | Expected |
| --- | --- | --- | --- |
| G1 | Spec 16's hardware verdict is "proceed" | TBD from spec 16: the file and field that record the verdict (spec 16 is being built). The check prints that field | `proceed`. Any other verdict stops the run; a v3 draw is the owner's decision |
| G2 | Specs 13, 14, 15 and 17 are merged into `v2-integrate` and contained in `RUN_TAG` | `git fetch origin && for b in task-13-elicitation-arms task-14-secondary-models task-15-prerun-amendments task-17-scored-run; do git merge-base --is-ancestor origin/$b "$RUN_TAG" && echo "$b in $RUN_TAG"; done` | four `... in <tag>` lines. Spec 15's branch name is taken from its worktree; if its PR uses another, use that |
| G3 | `frozen-v2.2` is tagged, and `RUN_TAG` is it or a later `frozen-v2.*` tag on `v2-integrate` | `git rev-parse --verify refs/tags/frozen-v2.2 && git merge-base --is-ancestor frozen-v2.2 "$RUN_TAG" && git merge-base --is-ancestor "$RUN_TAG" origin/v2-integrate && echo ok` | a sha, then `ok` |
| G4 | The owner's explicit go-ahead on the cost, quoted, with the figures it approves, committed as prereg Deviations "spec 17 row (b)" **before** `RUN_TAG` is cut. The row must begin `\| <YYYY-MM-DD> \| **spec 17 row (b):` so that no other text can match the check (row (a) does not contain the marker) | the G4 command below, on the tagged tree (not a later commit) | exactly `1`. `0` means no go-ahead: no spend |
| G5 | Spec 15's amendments are registered before any model output | TBD from spec 15: its per-task V3 comparator max(`template_probe`, `plan_probe`), V4's trivial-rule co-comparator and the robustness label are in the prereg and in code at `RUN_TAG`. Check: `find logs-v2 logs-v2-secondary -type f 2>/dev/null \| wc -l` | `0` (no registered or secondary log exists when the amendments are registered) |

**G4 command** (it matches only a table row that starts with the row (b) marker; `tests/test_preflight_v2.py` runs this exact line against a fake prereg with row (a) only, which gives `0`, and with rows (a) and (b), which gives `1`):

```bash
git show "$RUN_TAG":docs/v2/preregistration.md | grep -cE '^\| [0-9]{4}-[0-9]{2}-[0-9]{2} \| \*\*spec 17 row \(b\)'
```

The other gates were checked for the same fault, a check whose own registered text satisfies it: G1 and G5's spec 15 part are TBD; G2 and G3 test git ancestry and tag existence, and G5's `find` counts files, so none can match text in the prereg or this spec.

## Environments

- **E1, the lock environment** (stages 0, 1, 2 and 4). arm64, Python 3.11.12, built as in AGENTS.md section 8: `uv venv -p 3.11.12 .venv && uv pip install --python .venv/bin/python -r requirements-lock.txt && uv pip install --python .venv/bin/python -e '.[dev]'`, then `source .venv/bin/activate`. The `modal` CLI is not in the lock; use the installed one (1.7.0 when this spec was written) and record `modal --version` in the run sheet.
- **E2, the Gemini environment** (stage 3), exactly as spec 14's "Scored-run invocation": arm64 Python 3.11.12 outside the repository, the lock, `-e .`, then `google-genai==3.12.0 tenacity==9.1.4 google-auth==2.63.7 cffi==2.1.1 cryptography==51.0.1 distro==1.9.0 pyasn1==0.6.5 pyasn1-modules==0.4.2 pycparser==3.13 websockets==17.4`. It differs from the lock only in `tenacity` 9.1.4 and the nine added packages; numpy and inspect_ai are the locked versions. An x86_64 Python produces trace-hash refusals (spec 14, pilot attempt 3), so the preflight refuses it.
- **E3, Docker** (stage 4c only). Docker Desktop running; the image is spec 13's `capacitybench/sandbox/` (numpy, scipy, no network).
- **Secrets** come from the gitignored `.env` (`set -a; . ./.env; set +a`). Nothing prints a key; the preflight reports each variable by name and length only.

## Preflight

`scripts/preflight_v2.py` (this spec) runs before every stage, in that stage's environment, from the repository root:

```bash
python scripts/preflight_v2.py --stage <registered|variants|secondary|budget|python|effort> --tag "$RUN_TAG"
```

It exits 1 if any check fails, and the stage does not start until it exits 0. Checks:

| Check | Passes when |
| --- | --- |
| `platform` | `platform.machine()` is `arm64` |
| `numpy` | the installed numpy equals the `numpy==` pin of `requirements-lock.txt` (2.4.6) |
| `inspect` | the `inspect` on `PATH`, which `run_all.sh` calls, belongs to the running environment |
| `tasks` | `data/v2/tasks.jsonl` has sha256 `24717be8…1ac7` |
| `env` | the stage's variables are set and non-empty (below); reported by name and length |
| `modules` | `secondary` only: `google.genai` is importable |
| `docker` | `python` only: `docker info` exits 0 |
| `modal` | `modal app list --json` works and shows no live app outside the stage's allowed set. `registered` and `variants` allow `capacitybench-vllm`, `capacitybench-vllm-big` and `capacitybench-vllm-deepseek`; every other stage allows none |
| `git` | `HEAD` is the commit `--tag` names or a descendant of it (`git merge-base --is-ancestor`), and every path that differs from the tag (committed, staged, unstaged or untracked) is a run record: under one of the run's log directories (`logs-v2`, `logs-v2-secondary`, `logs-v2-variant1`/`2`, `logs-v2-arm-pilot`, `logs-v2-budget-B1`/`B2`/`B4`/`B16`, `logs-v2-python`, `logs-v2-effort-low`/`high`; `RUN_LOG_DIRS`, tested to equal the directories this spec's commands write) or `results/v2/scored_run/`, or `docs/v2/preregistration.md` or `docs/thesis.md` with only added lines (`git diff <tag> -- <file>` removes none). Any other path fails the check, by name |

Variables by stage: `registered` and `variants`: `ANTHROPIC_API_KEY`, and `CBGPTOSS`, `CBQWEN`, `CBGPTOSS120`, `CBDEEPSEEK` each with `_BASE_URL` and `_API_KEY`. `secondary`: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `MOONSHOT_API_KEY`, `MOONSHOT_BASE_URL` (`https://api.moonshot.ai/v1`). `budget` and `python`: `ANTHROPIC_API_KEY`. `effort`: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`.

**Result on the build machine (2027-01-02, branch `task-17-scored-run` at its committed head; an arm64 Python 3.11.12 venv with the locked numpy 2.4.6):** `platform`, `numpy`, `inspect`, `tasks` and `modal` (no live app) passed, and for `--stage python` so did `docker`. `env` failed because no key was exported in that shell, and `git` failed only because the tag `frozen-v2.2` does not exist yet. `--stage secondary` also failed `modules`, because that venv is E1, not E2. Exit code 1 in every case. These are the expected failures before the gates hold. **Rerun after the review fixes and the rebase onto spec 13's merge (head `f0c0706`):** the same, except that `modal` now failed too, naming four live apps `cb16-a100-40gb-b4-c1`, `cb16-l40s-b4-c0`, `cb16-a100-40gb-b16-c0` and `cb16-l40s-b4-c1`. Those are spec 16's measurement apps, running at the time; the check is right to call them stray for the scored run. Note that `scripts/modal_teardown.sh` stops only apps named `capacitybench*`, so it does not stop `cb16-*` apps: spec 16's own teardown must, and G1 is not met until `modal app list` shows them stopped.

## Run order

Set once per shell: `RUN_TAG=frozen-v2.2` (or the later tag of Ruling 1), `SUBSET_IDS=$(python -c "import sys; sys.path.insert(0, 'analysis'); import v2_report as v; print(','.join(v.subset_ids_v2('data/v2/generation_log.jsonl')))")` (24 IDs; the same as preregistration section 6.2's table), and `REG='^(anthropic/claude-(opus|haiku|sonnet)-5-5|openai-api/(cbgptoss|cbgptoss120|cbqwen|cbdeepseek)/.+)$'` (spec 14's registered filter). Every stage runs in bash from the repository root, at `RUN_TAG` or a descendant that adds only run records. Each stage's start and end (UTC), commands, exit codes and spend go in the run sheet `results/v2/scored_run/run_sheet.md` as they happen.

### Stage 0: serve the open-weight models (E1)

```bash
python scripts/preflight_v2.py --stage registered --tag "$RUN_TAG"     # no live app yet
modal deploy modal_serving/vllm_app.py && modal deploy modal_serving/vllm_app_big.py && modal deploy modal_serving/vllm_app_deepseek.py
for S in CBGPTOSS:gpt-oss-20b CBQWEN:qwen3-30b-a3b CBGPTOSS120:gpt-oss-120b CBDEEPSEEK:deepseek-v4.1-flash; do
  B=${S%%:*}_BASE_URL; K=${S%%:*}_API_KEY
  CB_BASE_URL="${!B}" CB_API_KEY="${!K}" python modal_serving/smoke.py "${S#*:}" || echo "SMOKE FAILED ${S#*:}"
done
```

- The weights are in the Modal Volume `capacitybench-hf-cache` from the pilots. If a smoke test reports missing weights, run that app's `::prefetch` (CPU only) and retry.
- The apps scale to zero (`min_containers=0`), so they bill only while serving and for the 300 s scaledown window. DeepSeek's first load is long (startup timeout 60 min); it bills while loading.
- Any smoke failure: stop, tear down (below), and report. Nothing in `logs-v2` yet.

### Stage 1: the registered models (E1), spec 14's invocation 1

```bash
python scripts/preflight_v2.py --stage registered --tag "$RUN_TAG"
TASK_FILE=capacitybench/inspect_task_v2.py TASKS=data/v2/tasks.jsonl MODELS_FILE=models_v2.txt \
  MODELS_FILTER="$REG" LOG_DIR=logs-v2 EPOCHS=3 bash scripts/run_all.sh
```

387 samples per (model, mode): 129 tasks × 3 epochs. `run_all.sh` runs the 7 models in parallel and each model's two modes in turn, with `--retry-on-error=3`.

### Stage 2: prompt variants 1 and 2 (E1), while the apps are warm

```bash
python scripts/preflight_v2.py --stage variants --tag "$RUN_TAG"
grep -Ev '^[[:space:]]*(#|$)' models_v2.txt | {
  while read -r MODEL FLAGS; do
    printf '%s\n' "$MODEL" | grep -Eq "$REG" || continue
    ( for V in 1 2; do for MODE in oneshot loadtest; do
        inspect eval capacitybench/inspect_task_v2.py -T mode=$MODE -T tasks_path=data/v2/tasks.jsonl -T variant=$V \
          --sample-id "$SUBSET_IDS" --model "$MODEL" $FLAGS --epochs 3 --log-dir logs-v2-variant$V \
          --no-fail-on-error --retry-on-error=3 < /dev/null
      done; done ) &
  done
  wait
}
```

This is preregistration section 8's variant command, once per registered line, variant and mode: 28 evals of 72 samples. With a fake `inspect` it issues exactly those 28 calls, with each line's flags intact (checked while writing this spec).

**Then tear down** (Modal is not used after this stage):

```bash
bash scripts/modal_teardown.sh && modal app list
```

Expected: no `capacitybench*` app in a live state. Any rerun that needs an open-weight model (see "Retries") is done before this teardown, or after a fresh stage 0.

### Stage 3: the secondary models (E2), spec 14's invocation 2

```bash
source ../.venv-gemini/bin/activate
python scripts/preflight_v2.py --stage secondary --tag "$RUN_TAG"
: "${MOONSHOT_API_KEY:?}" "${MOONSHOT_BASE_URL:?}" "${GOOGLE_API_KEY:?}" "${ANTHROPIC_API_KEY:?}" "${OPENAI_API_KEY:?}"
TASK_FILE=capacitybench/inspect_task_v2.py TASKS=data/v2/tasks.jsonl MODELS_FILE=models_v2.txt \
  MODELS_FILTER='^(openai/gpt-6\.3-astra|google/gemini-4-neon|anthropic/claude-opus-5-6|openai-api/moonshot/kimi-k3\.1-pro)$' \
  LOG_DIR=logs-v2-secondary EPOCHS=3 bash scripts/run_all.sh
```

This is spec 14's "Scored-run invocation" 2 verbatim (PR #23 at a8dd5ec; if its merged text differs, the merged text wins and this block is updated before `RUN_TAG`). The secondary logs go to `logs-v2-secondary`, never `logs-v2`. Record the UTC start and end of each secondary (model, mode) in the run sheet: Astra, Neon and Kimi have no dated snapshot (spec 14, "Open items" 5).

### Stage 4: the spec 13 arms (E1; E3 for 4c)

**4a. Arm pilots** (spec 13 "Steps": 2 tasks, 1 epoch, into `logs-v2-arm-pilot`, never `logs-v2`):

```bash
python scripts/preflight_v2.py --stage python --tag "$RUN_TAG"      # python is the strictest arm stage (adds Docker)
P2=$(echo "$SUBSET_IDS" | cut -d, -f1-2)
for M in "anthropic/claude-opus-5-5" "anthropic/claude-haiku-5-5"; do
  F="--max-tokens 16000 --temperature 1.0 --reasoning-effort medium"
  inspect eval capacitybench/inspect_task_v2_budget.py -T mode=loadtest -T budget=16 -T tasks_path=data/v2/tasks.jsonl \
    --sample-id "$P2" --model $M $F --epochs 1 --log-dir logs-v2-arm-pilot --no-fail-on-error --retry-on-error=3 < /dev/null
  for MODE in oneshot loadtest; do
    inspect eval capacitybench/inspect_task_v2_python.py -T mode=$MODE -T tasks_path=data/v2/tasks.jsonl \
      --sample-id "$P2" --model $M $F --epochs 1 --log-dir logs-v2-arm-pilot --no-fail-on-error --retry-on-error=3 < /dev/null
  done
done
python - <<'EOF'
from inspect_ai.log import list_eval_logs, read_eval_log
for i in list_eval_logs("logs-v2-arm-pilot"):
    lg = read_eval_log(i); s = lg.samples or []
    print(lg.eval.task_file, lg.eval.model, (lg.eval.task_args or {}).get("mode"), lg.status,
          "errors", sum(1 for x in s if x.error), "limit_hits", sum(1 for x in s if x.limit))
EOF
```

Bar: every log `success`, `errors 0`, `limit_hits 0`. A failure stops stage 4 and goes to the owner; the pilots' scores are not used.

**4b. Budget curve** (`logs-v2-budget-B<B>`; Opus on the subset, Haiku on all 129 tasks; `loadtest` only):

```bash
python scripts/preflight_v2.py --stage budget --tag "$RUN_TAG"
F="--max-tokens 16000 --temperature 1.0 --reasoning-effort medium"
for B in 1 2 4 16; do
  inspect eval capacitybench/inspect_task_v2_budget.py -T mode=loadtest -T budget=$B -T tasks_path=data/v2/tasks.jsonl \
    --sample-id "$SUBSET_IDS" --model anthropic/claude-opus-5-5 $F --epochs 3 --log-dir logs-v2-budget-B$B \
    --no-fail-on-error --retry-on-error=3 < /dev/null &
  inspect eval capacitybench/inspect_task_v2_budget.py -T mode=loadtest -T budget=$B -T tasks_path=data/v2/tasks.jsonl \
    --model anthropic/claude-haiku-5-5 $F --epochs 3 --log-dir logs-v2-budget-B$B \
    --no-fail-on-error --retry-on-error=3 < /dev/null &
done; wait
```

**4c. Code-execution arm** (`logs-v2-python`; Docker running):

```bash
python scripts/preflight_v2.py --stage python --tag "$RUN_TAG"
F="--max-tokens 16000 --temperature 1.0 --reasoning-effort medium"
for M in anthropic/claude-opus-5-5 anthropic/claude-haiku-5-5; do for MODE in oneshot loadtest; do
  inspect eval capacitybench/inspect_task_v2_python.py -T mode=$MODE -T tasks_path=data/v2/tasks.jsonl \
    --sample-id "$SUBSET_IDS" --model $M $F --epochs 3 --log-dir logs-v2-python \
    --no-fail-on-error --retry-on-error=3 < /dev/null
done; done
docker ps -a --format '{{.Names}}'   # expect no sandbox container left
```

**4d. Effort sweep** (`logs-v2-effort-low`, `logs-v2-effort-high`; spec 14's effort files):

```bash
python scripts/preflight_v2.py --stage effort --tag "$RUN_TAG"
for LEVEL in low high; do
  grep -Ev '^[[:space:]]*(#|$)' models_v2_effort_$LEVEL.txt | {
    while read -r MODEL FLAGS; do
      ( for MODE in oneshot loadtest; do
          inspect eval capacitybench/inspect_task_v2.py -T mode=$MODE -T tasks_path=data/v2/tasks.jsonl \
            --sample-id "$SUBSET_IDS" --model "$MODEL" $FLAGS --epochs 3 --log-dir logs-v2-effort-$LEVEL \
            --no-fail-on-error --retry-on-error=3 < /dev/null
        done ) &
    done
    wait
  }
done
```

### After the run

The registered analysis commands of preregistration section 8, with any `--allow-extra-log` flags from "Retries"; spec 13's `analysis/budget_curve.py` and `analysis/cost_report.py` commands (its "The two scripts"); spec 14's secondary descriptive report, each to its own output directory so no registered output is overwritten: `python analysis/v2_report.py logs-v2 logs-v2-secondary` with the registered flags and `--out results/v2/report_with_secondary`, and `analysis/cost_report.py` with `--logs main=logs-v2 secondary=logs-v2-secondary` (the spend-tracking command below already includes it); and **TBD from spec 15**: the amended V3/V4 analysis and the robustness-label command, whatever spec 15 registers (spec 15 is being built; this spec does not name its commands).

## Money

### Basis

Per-sample dollars come from the logged token usage of every committed or kept log, at the prices of `data/v2/prices.json` (Anthropic) and `data/v2/prices_secondary_2027-01-02.json` (this spec; the others). Computed this session from the logs with `inspect_ai.log.read_eval_log` (the sums `v2_report.token_rows` makes):

| Model, mode | v1 logs (24 tasks × 3, `logs`, `logs-extra`) | v2 pilot (`logs-v2-pilot`, 2 tasks) | spec 14 pilot (2 tasks, `loadtest`) |
| --- | --- | --- | --- |
| Opus 5.5 `oneshot` / `loadtest` | $0.080 / $0.078 | $0.073–0.101 / $0.075 | effort-sweep lines: low $0.061, high $0.171 (`loadtest`) |
| Haiku 5.5 | $0.004 / $0.006 | $0.006–0.011 / $0.022 | |
| Sonnet 5.5 | $0.030 / $0.033 | $0.036 / $0.043 | |
| gpt-6.3-astra (medium) | | $0.043 / $0.039 | effort-sweep lines: low $0.042, high $0.237 (`loadtest`) |
| Opus 5.6 | | | $0.104 |
| Gemini 4 Neon | | | $1.357 |
| Kimi K3.1 Pro | | | $0.212 (at the unverified $2/$10) |

- **Low** per sample = the lowest measured value for that (model, mode). **High** = 1.5 × the highest (the pilots are 2 tasks, and v2 tasks may run longer). Where a mode was never measured (Opus 5.6, Neon and Kimi `oneshot`; the effort lines' `oneshot`), the other mode's value is used. For Neon this overstates `oneshot`, which has no tool turns; it is kept as the conservative figure. Kimi's high uses the official `kimi-k3` price ($3 / $15 / $0.30) as an upper bound on the unverified K3.1 Pro price, times 1.5.
- **Arms:** budget points B = 1, 2, 4 at 0.5× the `loadtest` low to 1× its high; B = 16 and the python arm at 1× low to 2× high (spec 13's allowance for up to twice the tokens).
- **Modal, gpt-oss-20b, Qwen3 and gpt-oss-120b:** the v1 Modal bill per sample (thesis A8: $5.72 for the 288 gpt-oss-20b and Qwen3 samples, $2.09 for the 144 gpt-oss-120b samples; $0.0199 and $0.0145 per sample), low 1×, high 2× (v2 doubles `max_tokens` and the context).
- **Modal, DeepSeek** (4 × H200 and 256 GiB: about $22.4 per container-hour at `modal billing rates`, 2027-01-02): container-hours = samples ÷ 16 connections × per-sample time (pilot 133–204 s; high doubles it for batching), plus a cold start (0.25–1 h) and the 300 s scaledown.

### Estimate (USD)

| Stage | Item | Bill | Samples | Low | High |
| --- | --- | --- | --- | --- | --- |
| 1 registered | Opus 5.5 `oneshot` | API | 387 | 28 | 58 |
| 1 registered | Opus 5.5 `loadtest` | API | 387 | 29 | 45 |
| 1 registered | Haiku 5.5 `oneshot` | API | 387 | 1 | 6 |
| 1 registered | Haiku 5.5 `loadtest` | API | 387 | 2 | 13 |
| 1 registered | Sonnet 5.5 `oneshot` | API | 387 | 12 | 21 |
| 1 registered | Sonnet 5.5 `loadtest` | API | 387 | 13 | 25 |
| 1 registered | gpt-oss-20b + Qwen3-30B, both modes (H100) | Modal | 1,548 | 31 | 61 |
| 1 registered | gpt-oss-120b, both modes (H100) | Modal | 774 | 11 | 22 |
| 1 registered | DeepSeek-V4.1-Flash, both modes (2.1–6.6 container-h) | Modal | 774 | 47 | 147 |
| 2 variants | Opus 5.5, variants 1–2, both modes | API | 288 | 21 | 39 |
| 2 variants | Haiku 5.5 | API | 288 | 1 | 7 |
| 2 variants | Sonnet 5.5 | API | 288 | 9 | 17 |
| 2 variants | gpt-oss-20b + Qwen3-30B | Modal | 576 | 11 | 23 |
| 2 variants | gpt-oss-120b | Modal | 288 | 4 | 8 |
| 2 variants | DeepSeek-V4.1-Flash (1.0–3.1 container-h, with a cold start) | Modal | 288 | 22 | 70 |
| 3 secondary | gpt-6.3-astra `oneshot` | API | 387 | 17 | 25 |
| 3 secondary | gpt-6.3-astra `loadtest` | API | 387 | 15 | 22 |
| 3 secondary | **Gemini 4 Neon `oneshot`** | API | 387 | 525 | 788 |
| 3 secondary | **Gemini 4 Neon `loadtest`** | API | 387 | 525 | 788 |
| 3 secondary | Claude Opus 5.6 `oneshot` | API | 387 | 40 | 60 |
| 3 secondary | Claude Opus 5.6 `loadtest` | API | 387 | 40 | 60 |
| 3 secondary | Kimi K3.1 Pro `oneshot` | API | 387 | 82 | 184 |
| 3 secondary | Kimi K3.1 Pro `loadtest` | API | 387 | 82 | 184 |
| 4 arms | Budget curve, Opus 5.5, B = 1, 2, 4 (24 tasks) | API | 216 | 8 | 25 |
| 4 arms | Budget curve, Opus 5.5, B = 16 (24 tasks) | API | 72 | 5 | 17 |
| 4 arms | Budget curve, Haiku 5.5, B = 1, 2, 4 (129 tasks) | API | 1,161 | 3 | 39 |
| 4 arms | Budget curve, Haiku 5.5, B = 16 (129 tasks) | API | 387 | 2 | 26 |
| 4 arms | Python arm, Opus 5.5, both modes | API | 144 | 11 | 39 |
| 4 arms | Python arm, Haiku 5.5, both modes | API | 144 | 1 | 7 |
| 4 arms | Effort sweep, Opus 5.5 low, both modes | API | 144 | 9 | 13 |
| 4 arms | Effort sweep, Opus 5.5 high, both modes | API | 144 | 25 | 37 |
| 4 arms | Effort sweep, gpt-6.3-astra low, both modes | API | 144 | 6 | 9 |
| 4 arms | Effort sweep, gpt-6.3-astra high, both modes | API | 144 | 34 | 51 |
| 4 arms | Arm pilots (2 tasks, 1 epoch) | API | 12 | 0 | 2 |

| Total | Low | High |
| --- | --- | --- |
| Stage 1 registered | 175 | 399 |
| Stage 2 variants | 70 | 164 |
| Stage 3 secondary | 1,326 | 2,111 |
| Stage 4 arms | 104 | 264 |
| **API** | **1,547** | **2,607** |
| **Modal** | **127** | **332** |
| **All** | **1,675** | **2,939** |

13,242 samples in all. **Gemini 4 Neon alone is $1,050–1,575, about 54–63% of the run.** It thinks far more than any other line (about 70,000 output tokens per pilot sample). Whether to keep it at that price is the owner's call at G4; dropping it changes only the secondary table (spec 14's inclusion rule would then need a Deviations row). The effort sweep totals $74–110, inside the owner's approved $100–300 (spec 13). Retries are not in the estimate; the margin to the cap covers them (below).

### Hard cap and stage thresholds

- **Hard cap: $3,400 = API $3,000 + Modal $400.** Modal's part is the owner's approved raise of 2026-12-31 ("raise it so we have enough for everything", $5k Modal credits), set from the estimate's high ($332) plus about 20%. The API part binds only with the owner's go-ahead (G4).
- **Stage thresholds** (each stage's high, rounded up): stage 1 $400 (API $170, Modal $230), stage 2 $165, stage 3 $2,120, stage 4 $265. Their sum, $2,950, leaves $450 under the cap for retries.
- `modal_profiling/specs.py` `TOTAL_CAP_USD` ($210, the profiling ledger, at $175.07 now) is not changed: serving does not go through that ledger. Spec 16's measurement spend is spec 16's. Project Modal spend stays under about $175 + spec 16's (TBD from spec 16; estimated $30–60) + $400, well inside the $5k credits.

### Spend tracking

- **Sources.** API: each vendor's console usage page (Anthropic Console, OpenAI usage, Google AI Studio billing, Moonshot console), which is the bill; and `analysis/cost_report.py` (spec 13) on the logs, with `--prices data/v2/prices.json --prices data/v2/prices_secondary_2027-01-02.json`, which is the reported figure. Modal: `modal billing report --for today --resolution h --show-resources` (and `--start` for multi-day runs).
- **When.** At each stage's start and end, and every 30 minutes during a stage, the controller writes the cumulative API and Modal figures in the run sheet. At each stage's end:

```bash
python analysis/cost_report.py --logs main=logs-v2 secondary=logs-v2-secondary variant1=logs-v2-variant1 variant2=logs-v2-variant2 \
  budget1=logs-v2-budget-B1 budget2=logs-v2-budget-B2 budget4=logs-v2-budget-B4 budget16=logs-v2-budget-B16 \
  python=logs-v2-python effortlow=logs-v2-effort-low efforthigh=logs-v2-effort-high \
  --prices data/v2/prices.json --prices data/v2/prices_secondary_2027-01-02.json \
  --models-file models_v2.txt --models-file models_v2_effort_low.txt --models-file models_v2_effort_high.txt \
  --out results/v2/scored_run/cost_<stage>
```

  (Name only the directories that exist at that point.) Stage 3's API figure is the `secondary` label (`logs-v2-secondary`), checked against the stage 3 threshold; `main` (`logs-v2`) now holds only the registered models, stage 1's API figure. A stage 3 rerun ("Retries") writes to `logs-v2-secondary`, in E2.

### Stop rule

1. **Before a stage:** launch only if cumulative spend + the stage threshold ≤ the hard cap. Otherwise stop; the owner decides.
2. **During a stage:** at 10% of a (model, mode)'s samples, project its cost (spend so far ÷ samples done × samples planned). If the projection passes that row's high, or the stage's spend passes its threshold, stop that stage: interrupt `run_all.sh` or the loop (Ctrl-C to its process group; logs already written stay, and unfinished logs are skipped by every loader), tear down Modal if it is up, and report to the owner.
3. **At any time:** cumulative spend over the hard cap, or over the API or Modal part alone, stops everything, then `bash scripts/modal_teardown.sh && modal app list`.
4. A stop is final for the stage until the owner decides. Nothing already logged is deleted.

## Retries and infrastructure errors

Under preregistration section 7 and `v2_report`'s admission rules (unchanged):

- **Automatic:** every eval passes `--retry-on-error=3`; Inspect re-runs an errored sample up to 3 times. spec 14's lines also retry a stalled attempt after their `--attempt-timeout`.
- **Model error:** a context-window overflow (`error:context_length`, `_logs.MODEL_ERRORS`) is the model's failure, scores 0, and is never retried away.
- **Infrastructure error:** any other errored sample that survived the retries: HTTP 429 (rate limit or quota, including a billing refusal such as an empty prepay balance), 5xx, timeouts, connection errors and harness errors (including `TraceMismatchError` from a wrong platform, which the preflight prevents). It scores 0. A (model, mode) with infrastructure errors on more than 2% of its samples (`INFRA_ERROR_CAP` = 0.02) is excluded: 8 or more of 387 on the full set, 2 or more of 72 on a 24-task run. Admission of the variant-0 logs is decided on the full 129-task run.
- **Remedy for the cap:** one rerun of that (model, mode) with its stage command plus `MODES=<mode> MODELS_FILTER='^<model>$'` (or the loop narrowed to that model and mode), allowed in the analysis with `--allow-extra-log FILE`, each recorded as a Deviations row. If the rerun also passes the cap, that (model, mode) stays excluded. A billing refusal is topped up first.
- **Unfinished log** (status not `success`, for example after an interrupt): the same rerun command; the earlier log is not a success, so no `--allow-extra-log` is needed. `run_all.sh` never deletes or overwrites a log.
- **Stall:** the frozen-v2.1 lines have no per-attempt timeout (Ruling 3). If a model's log file has not changed for 45 minutes while its `inspect` process is alive and the run is past its expected time, kill that process and rerun the mode as above. A rerun that needs an open-weight model runs before stage 2's teardown or after a fresh stage 0.
- **Budget:** a rerun is launched only if cumulative spend + that (model, mode)'s high estimate ≤ the hard cap; otherwise the owner decides. One Neon mode ($525–788) does not fit twice.

## Teardown

- After stage 2, after any stop while Modal is up, and at the end: `bash scripts/modal_teardown.sh && modal app list`. Expected: no `capacitybench*` app live. `python scripts/preflight_v2.py --stage secondary --tag "$RUN_TAG"` fails its `modal` check while any is.
- After stage 4c: no sandbox container left (the `docker ps -a` line above).

## Time

From the measured per-sample times at 16 connections per model: stage 1 about 1–2 h for the API models and 2–7 h for DeepSeek; stage 2 about 1–3 h; stage 3 about 8 h for Kimi (about 600 s a sample) and 6 h for Neon (about 470 s); stage 4 about 1–3 h.

## Rulings

- **Ruling 1: the run tag.** The gates name `frozen-v2.2`. The run launches from the commit that contains specs 13, 14, 15 and 17 and the owner's go-ahead row "spec 17 row (b)", tagged; the tag is cut only after the go-ahead is committed. If the owner set `frozen-v2.2` earlier (for example at spec 14's merge), the run uses the next `frozen-v2.*` tag on that later commit, and `--tag` names it (G2, G3 and G4 check it). Why: the preflight and price sheet of this spec, spec 15's amendments and the go-ahead must all be in the tagged tree the run comes from.
- **Ruling 2: the prompt variants run as stage 2, right after the registered models.** The task order given was registered, secondary, arms. The variants are registered (preregistration section 6.2) and use only registered models, so they follow stage 1 while the Modal apps are warm, saving a DeepSeek cold start ($6–22).
- **Ruling 3: no per-attempt timeout on the frozen-v2.1 lines.** Spec 14 left this to the scored-run spec. `INSPECT_EVAL_ATTEMPT_TIMEOUT` could set one without editing `models_v2.txt`, but it would change the registered run command, and a flat value risks cancelling healthy long calls on the open-weight servers, whose throughput under load was never measured. The stall rule above handles a hung stream within the registered rerun rule.
- **Ruling 4: the git check allows run records after the tag, and nothing else.** The run writes its logs (the `RUN_LOG_DIRS` directories, `logs-v2-secondary` included; not gitignored), its run sheet and cost reports (`results/v2/scored_run/`) and appended Deviations rows and A8 notes while it runs, so the preflight of a later stage would otherwise fail on the run's own records. HEAD may be the tag or a descendant; the two docs may only gain lines; any other path that differs from the tag, committed or not, fails by name (code-review of PR #26).
- **Ruling 5: the Kimi price is carried as unverified,** and the estimate's high uses the official `kimi-k3` price as the bound. The official K3 table did not render on 2027-01-02.
- **Ruling 6: the Modal cap for the run is new, not a change to `TOTAL_CAP_USD`.** Serving does not book into the profiling ledger, so raising that constant would bound nothing the run spends.

## What may change

New: `docs/tasks/17-scored-run.md`, `scripts/preflight_v2.py`, `tests/test_preflight_v2.py`, `data/v2/prices_secondary_2027-01-02.json`, `tests/test_prices_secondary.py`. Edited: `docs/v2/preregistration.md` (one appended Deviations row, "spec 17 row (a)"), `docs/thesis.md` (one A8 line). No file in AGENTS.md rule 10's lists changes; `data/v2/prices.json` is unchanged. At run time: the log directories, `results/v2/scored_run/` (run sheet and cost reports), and Deviations rows (b) onward.

## Acceptance criteria

Run in bash from the worktree root. `PY` is the project venv's Python; `PT` is `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts= -p no:cacheprovider`; `OWN` is `origin/v2-integrate...HEAD`.

**This PR (no spend):**

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-1 | Preflight: each check passes and fails as specified (platform, numpy against the lock, `inspect` on PATH, tasks sha256, env by name and length with the value never printed, `google.genai` for `secondary`, Docker only for `python`, stray and allowed Modal apps; the git check passes at the tag, on a descendant with only run records and with an untracked run sheet, and fails on a non-descendant, a missing tag, a changed code file (named) or a removed prereg line, including against a real temporary repository); and the exact G4 command gives `0` on a prereg with row (a) only (and on the current prereg) and `1` with rows (a) and (b); the allowed log directories are exactly those this spec's commands write, `logs-v2-secondary` included, and any other (such as `logs-v2-pilot`) fails | `PT tests/test_preflight_v2.py` | 21 passed |
| AC-2 | The price sheet prices exactly Opus 5.6, gpt-6.3-astra, Gemini 4 Neon and Kimi K3.1 Pro, none already in `data/v2/prices.json`, each with a source, an access date and a verified flag (Kimi false), and a Modal GPU-hour basis; `analysis/cost_report.py`'s `load_prices` merges it with `data/v2/prices.json` without refusal | `PT tests/test_prices_secondary.py` | 4 passed |
| AC-3 | The preflight runs on the build machine and exits non-zero while the gates do not hold | `python scripts/preflight_v2.py --stage registered; echo exit=$?` | `FAIL git` (no `frozen-v2.2`), `FAIL env` when no key is exported, `exit=1`; the other checks `PASS` on an arm64 lock venv |
| AC-4 | One Deviations row appended, none edited | `git diff OWN -- docs/v2/preregistration.md \| grep -c '^+\| '`; then the same with `'^-\| '` | `1`, then `0` |
| AC-5 | Thesis A8 gains the spec 17 line | `grep -c 'spec 17 row (a)' docs/thesis.md` | `1` |
| AC-6 | Only this spec's files changed; nothing frozen | `git diff --name-only OWN` | exactly the paths under "What may change" |
| AC-7 | No local path or secret in the diff (this spec's own patterns excluded) | `git diff OWN -- . ':!docs/tasks/17-scored-run.md' \| grep -cE '/Us[e]rs/\|/priv[a]te/tmp\|sk-[A-Za-z0-9]{20}\|AIza[0-9A-Za-z_-]{20}'` | `0` |
| AC-8 | Full suite | `PT` | 0 failed |

**At run time (controller):**

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| R-0 | Every gate | G1–G5 above | as stated there |
| R-1 | Preflight before each stage | `python scripts/preflight_v2.py --stage <stage> --tag "$RUN_TAG"; echo exit=$?` | `exit=0` before stages 1, 2, 3, 4a–4d |
| R-2 | Every registered (model, mode) admitted on the full set | the registered `v2_report.py` command of preregistration section 8, then `python -c "import csv; r=list(csv.DictReader(open('results/v2/report/admission.csv'))); print(sum(x['admitted']=='True' for x in r), [(x['model'], x['mode'], x['reason']) for x in r if x['admitted']!='True'])"` | 14 admitted registered rows (7 models × 2 modes), plus the secondary rows; any exclusion is reported with its reason, not fixed |
| R-3 | No Modal app left | `bash scripts/modal_teardown.sh && modal app list` | no `capacitybench*` app live |
| R-4 | Spend within the cap | the final `cost_report.py` command above, plus `modal billing report --start <run start date> --show-resources` | API ≤ $3,000, Modal ≤ $400, both written in the run sheet and a Deviations row |
| R-5 | Arm pilots pass their bar | the 4a check | every log `success`, `errors 0`, `limit_hits 0` |

## Sources (prices read 2027-01-02)

- Anthropic: https://platform.claude.com/docs/en/about-claude/pricing (Opus 5.6 $4 / $20, cache hit $0.20, 5-minute write $5; the registered Claude prices there match `data/v2/prices.json`).
- OpenAI: https://developers.openai.com/api/docs/pricing and https://developers.openai.com/api/docs/models/gpt-6.3-astra (gpt-6.3-astra $8 / $40, cached $0.40; above 272K input $16 / $60, cached $0.80).
- Google: https://aistudio.google.com/docs/pricing (Gemini 4 Neon $3 / $15 including thinking, implicit cache $0.15).
- Moonshot: **not verified.** https://platform.kimi.ai/docs/pricing/chat did not render its K3 table; the help page https://www.kimi.ai/help/kimi-api/api-pricing links to it with no figures. $2 / $10 and cache hit $0.20 are from secondary sites (for example https://getdeploying.com/llms/kimi-k3.1-pro). The official `kimi-k3` row ($3 / $15, cache hit $0.30; https://kimi.com/resources/kimi-k3-pricing, updated 2026-12-30) is the estimate's upper bound.
- Modal: https://modal.com/pricing and `modal billing rates` (H100 $4.29/h, H200 $4.99/h, memory $0.008/GiB/h, CPU $0.0473/core/h).
