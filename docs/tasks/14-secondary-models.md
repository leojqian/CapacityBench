# 14: secondary models and a dated inclusion rule (reviewer objection 4)

**Who:** Leo (owner decisions of 2027-01-02) and Claude. **Cost:** pilots under $10 of API credit (measured below). The scored-run cost of these models belongs to the scored-run spec. **Size:** one PR. It changes `models_v2.txt` (frozen under rule 10; the owner approved this change), adds two models files for the effort sweep, tests, one prereg Deviations row, a thesis A9 paragraph and the AGENTS.md frozen list.

Reviewer objection 4 (the soundness and publishability review) is the model roster: 7 registered models plus one secondary model, no Google model, Opus and Sonnet 5.5 superseded two days before the freeze, and no effort sweep. The common remedy is to add secondary models under a dated inclusion rule, report them descriptively, and leave the registered roster and the confirmatory tests alone. That is what this spec does.

## Owner decisions (2027-01-02)

- Add three **secondary** (not REGISTERED) models:
  - Gemini 4 Neon, with max tokens 32000 and its documented default thinking level;
  - Claude Opus 5.6, at its documented default effort;
  - Kimi K3.1 Pro, through a paid API, disclosing the serving provider and its quantisation.
- Add the effort-sweep lines of spec 13 item 4: `anthropic/claude-opus-5-5` and `openai/gpt-6.3-astra`, each at low and high effort.
- The registered models, V3–V5 and every registered family stay unchanged.
- Under rule 10, `models_v2.txt` may change for this, with a disclosure and a new tag. The owner sets `frozen-v2.2` on the merge; this branch does not.
- Kimi runs through Moonshot's official API with Inspect's `openai-api` provider (controller, 2027-01-02).

## Branch and gate

- Branch `task-14-secondary-models` from `frozen-v2.1` (82afa0b, on `v2-integrate`). The PR goes into `v2-integrate`. This branch neither merges nor tags.
- No frozen code changes. These are byte-identical to `frozen-v2.1`: `analysis/v2_report.py` and the other registered analysis modules, `scripts/run_all.sh`, `capacitybench/`, `modal_serving/`, `pyproject.toml`, `requirements-lock.txt` and `data/`.
- The prereg gains exactly one appended Deviations row, "spec 14 row (a)". No other prereg line changes.

## The inclusion rule (registered in the prereg row)

> **Inclusion rule (dated 2027-01-02).** Besides the 7 registered models, v2 reports (1) each closed vendor's current flagship as of 2027-01-02, from Anthropic, OpenAI and Google, and (2) the top open-weight model on the Artificial Analysis Intelligence Index as of 2027-01-02. Each runs at its provider's documented default reasoning setting, on the registered harness and commands. Models added under this rule are always descriptive (`secondary_models.csv` and the per-model tables). They never enter the registered family (max-T, the all-pairs Holm family, V1, V6, V7, ranking stability), V3–V5 or the H5 pair, whatever their results. For a model served through an API with no dated snapshot, the date of each run is recorded with its results. A model released after 2027-01-02 is not added to v2 under this rule.

How the rule picked each model on 2027-01-02:

| Slot | Model | Evidence |
|---|---|---|
| Anthropic flagship | Claude Opus 5.6 (`claude-opus-5-6`, released 2026-12-21) | The models overview says "If you're unsure which model to use, start with Claude Opus 5.6 for most workloads" [A1]. See "Open items" 1 on Claude Fable 5.2. |
| OpenAI flagship | gpt-6.3-astra (secondary since 2026-12-23) | Its model page says "Our flagship model for your hardest projects" [O1]. |
| Google flagship | Gemini 4 Neon (`gemini-4-neon`) | The models page says "Frontier-level intelligence with fast task completion" [G1]. See "Open items" 1 on Gemini 4 Carbon. |
| Top open-weight model on the Artificial Analysis index | Kimi K3.1 Pro (`kimi-k3.1-pro`) | Artificial Analysis Intelligence Index v5.1.1, open-weight list, read 2027-01-02: Kimi K3.1 Pro (Max) 43, Ling 3.3 Flash 41, DeepSeek V4.1 Flash 1214 (Max) 40 [AA1] |

## The lines

In `models_v2.txt`, after the existing eight lines (whose text is unchanged):

```
google/gemini-4-neon --max-tokens 32000 --temperature 1.0 --reasoning-effort high --attempt-timeout 900 --max-retries 10
anthropic/claude-opus-5-6 --max-tokens 16000 --temperature 1.0 --reasoning-effort medium --attempt-timeout 600 --max-retries 10
openai-api/moonshot/kimi-k3.1-pro --max-tokens 32000 --reasoning-effort max --attempt-timeout 2700 --max-retries 10
```

For the effort sweep, two new files, neither with a `# REGISTERED:` line:

```
# models_v2_effort_low.txt
anthropic/claude-opus-5-5 --max-tokens 16000 --temperature 1.0 --reasoning-effort low --attempt-timeout 600 --max-retries 10
openai/gpt-6.3-astra --max-tokens 16000 --reasoning-effort low --attempt-timeout 900 --max-retries 10
# models_v2_effort_high.txt
anthropic/claude-opus-5-5 --max-tokens 16000 --temperature 1.0 --reasoning-effort high --attempt-timeout 600 --max-retries 10
openai/gpt-6.3-astra --max-tokens 16000 --reasoning-effort high --attempt-timeout 900 --max-retries 10
```

Each flag is explicit, following the file's existing conventions:
- `--max-tokens` is on every line.
- `--temperature` is set wherever the provider accepts one.
- `--reasoning-effort` is each model's documented default, or the sweep level.
- `--attempt-timeout N` is on every line spec 14 adds. In Inspect 0.3.295 it wraps each API attempt in a cancel scope (`anyio.move_on_after`); on expiry the attempt is abandoned with `AttemptTimeoutError` and always retried, and it does not cap total retry time [I4]. This cuts a stream that stalls inside one attempt: two pilot runs without any timeout hung mid-stream for over 17 minutes.
  - **Why not `--timeout`, which the pilots used.** `timeout` is the total retry budget for one generate call, checked only between attempts (tenacity `stop_after_delay`) [I4]. So it does not cut a stalled attempt on the Anthropic, OpenAI or OpenAI-compatible providers, and a long run of 429 backoffs past 600 s would error the sample. Only Google's provider also uses it as the HTTP request timeout.
  - **Disclosed difference.** The counted Neon, Kimi and Opus 5.5 high pilots ran with `--timeout 600`, not the committed flag. It never fired: had it fired, the call would have raised and its sample would have errored, and no sample errored. Their longest attempts (Neon 199 s, Kimi 182 s, Opus 5.5 high 51 s) are far below the committed attempt timeouts, so they would have run the same under them. The Opus 5.6, Opus 5.5 low and both Astra pilots ran with neither flag (longest call 117 s).
  - **N per line.** An attempt timeout also cancels a healthy call that runs too long, and a call cancelled every time would retry forever. So N is at least twice the time of a call that uses the full `--max-tokens` at the slowest throughput seen in the pilot (calls of at least 500 output tokens), rounded up to a multiple of 300 s, minimum 600 s:

    | Line | max tokens | Slowest pilot throughput | Full-budget call | N |
    |---|---|---|---|---|
    | Opus 5.6 | 16,000 | 81 tok/s | 197 s | 600 |
    | Opus 5.5 low, high | 16,000 | 83, 95 tok/s | 193, 169 s | 600 |
    | Astra low, high | 16,000 | 43 tok/s (the low pilot had no call of 500 tokens; the high pilot's rate is used) | 376 s | 900 |
    | Gemini 4 Neon | 32,000 | 78 tok/s (its large calls ran at about 160) | 411 s | 900 |
    | Kimi K3.1 Pro | 32,000 | 24 tok/s (its large calls ran steadily at 24–29) | 1,310 s | 2700 |

    Kimi is slow enough that a flat 600 s would cut a healthy call after about 15,000 tokens and then retry it until the retry bound below.
- `--max-retries 10` is on every line spec 14 adds, after `--attempt-timeout`. Without it the retries never stop: Inspect's retry loop stops only on `max_retries` or `timeout`, both unset by default ("defaults to unlimited"), and it always retries an `AttemptTimeoutError` ("we rely on `timeout` and/or `max_retries` for termination") [I4]. So a provider that stalls every attempt would loop forever, billing each cut attempt.
  - **What it counts.** `max_retries` counts retries of the one generate call, whatever the cause: the stop condition compares tenacity's `attempt_number` with it, and attempt timeouts, HTTP 429 and 5xx all go through the same loop. Ten retries allow 11 attempts [I4].
  - **Why 10.** Inspect's backoff before retry *k* is 3·2^(*k*−1) s plus 0–3 s of jitter, capped at 1,800 s (`wait_exponential_jitter`, multiplier 3, in `model/_retry.py`; the same formula in tenacity 9.2.1 and 9.1.4). Ten retries therefore wait at least 3·(2^10 − 1) = 3,069 s (51 minutes) in all. Each Inspect attempt also carries the provider SDK's own retries (`DEFAULT_MAX_RETRIES = 2` in openai 3.65.0 and anthropic 2.17.0, which honour `retry-after`). Ordinary per-minute 429s clear within the first few retries (the first five wait 93 s in all), so only a rate-limit or outage episode of about an hour errors a call. That sample then becomes an errored sample, which `run_all.sh`'s `--retry-on-error=3` reruns, under the preregistration's infrastructure-error rules.
  - **The bound.** At most 11 attempts per generate call, each capped at the line's `--max-tokens`. With the attempt timeouts that is at most 11 × N + about 3,100 s per call: Kimi's worst case is about 9 hours, and then the sample errors instead of running forever.
  - **Why not `--stream-idle-timeout`.** Inspect 0.3.295 has it, but "setting it requests streaming … it has no effect on calls that do not stream" [I4]. It would change how every request of these lines is sent relative to their pilots. It also bounds nothing by itself: an idle-timed-out attempt "is abandoned and retried according to `max_retries`".
  - **Disclosed:** no pilot set `--max-retries`; the counted pilots ran with Inspect's unlimited default. The bound would not have changed them. Their model events record `retries`: 0 on every call, except 2 of Astra high's 18 calls with 1 retry each, far below 10.
- None of these flags is a generate-config field that `v2_report` compares (`GEN_FLAGS` has none of `timeout`, `attempt_timeout` and `max_retries`), so none can cause or hide a refusal (AC-7 passes on the pilot logs against the committed lines). The eight `frozen-v2.1` lines, including Astra's main line, are untouched (AC-6) and run with no per-attempt timeout and no retry bound.

| Model | Flag | Value | Source |
|---|---|---|---|
| Gemini 4 Neon | reasoning | `high`; Inspect sends `thinkingLevel: HIGH` (seen in the pilot request) | "gemini-4-neon: On (high); levels low, medium, high, xhigh" [G2]. Inspect's Gemini 3+ mapping keeps `high` [I2]. |
| | temperature | 1.0 | The Gemini API's `models.get` for `gemini-4-neon` returns `temperature: 1` (also `topP: 0.95`, `topK: 64` and an output limit of 65,536), read 2027-01-02 [G3]. |
| | max tokens | 32000 | Owner decision. It follows DeepSeek's precedent and the 2026-12-23 `gemini-4-carbon` pilot, which needed 32,000 to submit (Deviations, 2026-12-23). |
| Claude Opus 5.6 | effort | `medium` | "The following models default to medium: Claude Opus 5.6 … Setting the effort parameter to the model's default produces exactly the same behavior as omitting it" [A2]. |
| | temperature | 1.0 | As on the other Claude lines. The pilot shows that Inspect does not send it ("anthropic models do not support the 'temperature' parameter (removed in API version 2026-10-21)"), so the log records 1.0 and the request carries none. This matches the 2026-12-23 Deviations row for the registered Claude lines. |
| | max tokens | 16000 | As on the other Claude lines. |
| Kimi K3.1 Pro | effort | `max` | "reasoning_effort … supports low, high, and max (default max)" [K1, K2]. |
| | temperature, top_p | not set | "temperature=1.0, top_p=0.95, n=1, presence_penalty=0, and frequency_penalty=0 are fixed; omit them from requests" [K3]. |
| | max tokens | 32000 | The same budget as Gemini and DeepSeek. The API's default is 131,072 [K3]. In the pilot the largest call used 5,242 (below). **Enforced:** Inspect's `openai-api` provider sends it as `max_tokens` (it renames to `max_completion_tokens` only for gpt-5 and o-series models) [I5]. A direct request on 2027-01-02 to `kimi-k3.1-pro` with `max_tokens: 64`, effort max and a prompt asking for a 1,500-word essay returned HTTP 200, `finish_reason: length` and `completion_tokens: 64`, of which 61 were reasoning tokens. So the cap binds on all output, reasoning included; `max_completion_tokens: 64` gave the same. Inspect records `length` as stop reason `max_tokens` [I5], so the pilot's count of max-token stops would have caught a hit. |
| Opus 5.5 sweep | effort | `low`, `high` | The Models API lists low, medium, high, xhigh and max for `claude-opus-5-5` [A3]. Every other flag is as on its registered line. |
| Astra sweep | effort | `low`, `high` | "choose low, medium, high, xhigh, or max" [O1]. The default is medium: "When you omit effort in either API, the model defaults to medium" [O2]. |

**Kimi's serving and provider string.**
- **Serving:** Moonshot's official API (`https://api.moonshot.ai/v1`) [K3]. No third party serves it.
- **Provider string:** `openai-api/moonshot/kimi-k3.1-pro`, Inspect's OpenAI-compatible provider. It reads `MOONSHOT_API_KEY` and `MOONSHOT_BASE_URL` [I1].
- **The generate-config check holds.** The line pins no parameter that the API fixes (temperature, top_p), so no provider has anything to drop. The log's recorded generate config therefore equals the line, which is what `v2_report`'s check compares. This is the controller's requirement, and it holds under `openai-api`.
- **Empty assistant content: checked, no problem.** Inspect's native `moonshot/` provider does three things the `openai-api` provider does not [I3]:
  - it replaces empty assistant content, which Moonshot rejects, before replaying a turn;
  - it drops the fixed sampling parameters;
  - it maps a named `tool_choice` to `required` for K3.

  So the pilot after the balance top-up had to show that multi-turn tool calls work under `openai-api`, and they did. All 19 calls returned HTTP 200, including 17 turns that replayed earlier tool calls, and there was no 400. The line stays on `openai-api`. Had a replay turn failed, the fallback was `moonshot/kimi-k3.1-pro`, which pins the same flags and so records the same generate config.
- **Quantisation:** the open checkpoint `moonshotai/Kimi-K3.1-Pro` (revision `c51ef0766d2cef8b78c972f97710245f9866c939`, about 2.78T parameters) is "MXFP4 weights / MXFP8 activations (quantization-aware training)" by its model card. Its `config.json` has `quantization_config` `mxfp4-pack-quantized`, group size 32 [K2].
- **Served precision:** Moonshot's API docs do not state the precision they serve. The checkpoint's native precision is the likely serving precision, but that is an inference, not a documented fact.

**Why the effort sweep has its own files.** `v2_report.load_models_file` keys each line by its model string (`models[t[0]] = t[1:]`). A second `anthropic/claude-opus-5-5` line in `models_v2.txt` would silently replace the registered one, and the generate-config check would then refuse every registered Opus log. So each level gets its own models file and log directory:

| Level | Models file | Log directory | Opus 5.5 | Astra |
|---|---|---|---|---|
| low | `models_v2_effort_low.txt` | `logs-v2-effort-low` | low | low |
| medium | `models_v2.txt` (the scored run) | `logs-v2` for Opus 5.5, `logs-v2-secondary` for Astra | medium (registered) | medium (secondary) |
| high | `models_v2_effort_high.txt` | `logs-v2-effort-high` | high | high |

This needs no change to frozen code, and it gives two safety properties, both tested:
- A low or high log in the main log directory is refused by `models_v2.txt`'s generate-config check (`reasoning_effort` differs), so the sweep cannot reach the registered report.
- A main-run (medium) log in a sweep directory is refused by that sweep file.

**A known confound of the sweep: the medium lines carry no attempt timeout and no retry bound.** The low and high lines carry `--attempt-timeout` (Opus 5.5 600, Astra 900) and `--max-retries 10`. The medium points are the frozen `frozen-v2.1` lines of Opus 5.5 (registered) and Astra, which carry neither, and adding them would be a rule-10 edit of frozen model lines, one of them registered. Neither flag changes what a request asks for; both change only how a stalled or over-long attempt ends. At low and high, an attempt that runs past N s is cut and retried, and a call errors after 10 retries. At medium, an attempt runs until the provider or SDK ends it, and retries never stop. So a difference between medium and low or high could partly come from these retries, not from the effort. How often that happened can be counted from the logs: each model event records its `retries`. Spec 13's sweep analysis should report, per level, the calls with retries and the samples that errored.

**Spec 13 owns the sweep's run and analysis:** which 24 tasks, how they are selected, and which script summarises them.
- `run_all.sh` takes `MODELS_FILE` and `LOG_DIR`, so a sweep run is `MODELS_FILE=models_v2_effort_low.txt LOG_DIR=logs-v2-effort-low TASK_FILE=capacitybench/inspect_task_v2.py TASKS=data/v2/tasks.jsonl bash scripts/run_all.sh`, plus spec 13's subset selection.
- The sweep files have no REGISTERED lines, so `v2_report --models-file models_v2_effort_low.txt` would treat every model in those logs as the family. Spec 13 must not use `v2_report`'s family outputs for the sweep.
- What these files are for is the generate-config check: `check_logs(..., models=load_models_file(<sweep file>))`.

**What the registered analyses see.** Preregistration section 8's commands over `logs-v2` are `sensitivity.py` (V2's input and the latency-shift arm), `v2_report.py`, `robust_regrade.py` and `robustness_arms.py`; `variant_compare.py` reads the variant directories. How each treats a model without a `# REGISTERED:` line in its logs:

| Command | Secondary logs in its directory | Tested here |
|---|---|---|
| `v2_report.py` | `split_family` puts them in `secondary_models.csv`; every registered family, V2–V5 and H5 is computed without them. V2 reads only the Opus and Haiku rows of `pertask_shifted.csv`. | AC-4: end to end, every output byte-identical with and without a secondary log directory, except `secondary_models.csv`, `admission.csv` and the one `report_output.txt` line naming them. |
| `robustness_arms.py`, `variant_compare.py` | Filtered to the REGISTERED models (`split_family`; Kendall τ over `registered`). | Their own tests, unchanged. |
| `sensitivity.py` | **Not filtered.** It re-grades every admitted model in its directory into its summary, per-model tables and `pertask_shifted.csv`. Its "Does the conclusion survive?" lines check a model order over the models that have scores, against a label built from every models-file line (`load_models_file`, no REGISTERED filter). | AC-15 |
| `robust_regrade.py` | **Not filtered.** Its pooled log pass-flip rate covers "every v2 answer" in its directory. | By directory only (below). |

- **Pre-existing since `frozen-v2`: gpt-6.3-astra.** `models_v2.txt` at `frozen-v2` already had astra as a non-REGISTERED line, and preregistration section 1 ran it into `logs-v2`. So at `frozen-v2`, the registered `sensitivity.py` command would have re-graded astra's answers, included astra in the order check, and listed it in the "pre-registered order" label. `robust_regrade.py` would have pooled astra into its log flip rate. V2's estimand itself was never affected: `v2_report` takes only the Opus and Haiku rows.
- **The fix, with no frozen file changed:** the secondary invocations write to `logs-v2-secondary`, astra included. The registered commands over `logs-v2` then see only the 7 registered models.
  - For `sensitivity.py`, the order check (`order_holds`) and the printed actual order keep only models with scores, so both are registered-only.
  - `robust_regrade.py`'s pooled rate covers registered answers only.
- **What remains, disclosed:** `sensitivity.py`'s printed label "the pre-registered order …" still lists all 11 `models_v2.txt` lines in file order (at `frozen-v2` it listed 8, with astra). That is label text only; the verdict next to it is computed over the registered models. The v2 preregistration registers no model order from `sensitivity.py`: V2 is the Opus–Haiku difference-in-differences, and rankings are V7 in `v2_report`, over the registered family. So that line is not a registered quantity, and it reads correctly over the 7 registered models. Changing the label would mean editing the frozen `sensitivity.py`: a rule-10 decision for the owner, not made here.
- The registered-outputs claim is exactly what the table's last column says, no more: AC-4 for `v2_report`, AC-15 for `sensitivity.py`'s order over a registered-only directory, and the directory split (AC-15 also checks that this spec's three commands use `logs-v2`, `logs-v2-secondary` and `logs-v2-secondary`) for the rest.

## Scored-run invocation

`scripts/run_all.sh` launches every line of `MODELS_FILE` from one environment. Gemini cannot run in the lock environment ("Open items" 2). So the plain all-lines command in preregistration section 1 is **not** the scored-run command once spec 14 lands. The scored run launches the same `models_v2.txt` as three `run_all.sh` invocations, selected with `MODELS_FILTER`, a `grep -E` regex on the model string. Only Gemini needs the Gemini environment, so every other line runs from the lock environment. The lines stay in `models_v2.txt`, because `v2_report` reads the generate config of every model from that file.

**Invocation 1: the 7 registered models, from the lock environment** (arm64, Python 3.11.12, `requirements-lock.txt`):

```bash
TASK_FILE=capacitybench/inspect_task_v2.py TASKS=data/v2/tasks.jsonl MODELS_FILE=models_v2.txt \
  MODELS_FILTER='^(anthropic/claude-(opus|haiku|sonnet)-5-5|openai-api/(cbgptoss|cbgptoss120|cbqwen|cbdeepseek)/.+)$' \
  LOG_DIR=logs-v2 EPOCHS=3 bash scripts/run_all.sh
```

**Invocation 2: Astra, Opus 5.6 and Kimi K3.1 Pro, from the lock environment** (the same environment as invocation 1; none of them needs `google-genai`, and the Kimi and Opus 5.5 pilots ran in an arm64 lock environment):

```bash
: "${MOONSHOT_API_KEY:?}" "${MOONSHOT_BASE_URL:?}" "${ANTHROPIC_API_KEY:?}" "${OPENAI_API_KEY:?}"
TASK_FILE=capacitybench/inspect_task_v2.py TASKS=data/v2/tasks.jsonl MODELS_FILE=models_v2.txt \
  MODELS_FILTER='^(openai/gpt-6\.3-astra|anthropic/claude-opus-5-6|openai-api/moonshot/kimi-k3\.1-pro)$' \
  LOG_DIR=logs-v2-secondary EPOCHS=3 bash scripts/run_all.sh
```

**Invocation 3: Gemini 4 Neon alone, from the disclosed Gemini environment.**

The environment is arm64 Python 3.11.12, built outside the repository and activated, so that `run_all.sh` finds its `inspect`:

```bash
uv venv -p 3.11.12 ../.venv-gemini        # must report arm64: python -c "import platform; print(platform.machine())"
uv pip install --python ../.venv-gemini/bin/python -r requirements-lock.txt
uv pip install --python ../.venv-gemini/bin/python -e .
uv pip install --python ../.venv-gemini/bin/python google-genai==3.12.0 tenacity==9.1.4 google-auth==2.63.7 \
  cffi==2.1.1 cryptography==51.0.1 distro==1.9.0 pyasn1==0.6.5 pyasn1-modules==0.4.2 pycparser==3.13 websockets==17.4
```

It differs from the lock in exactly these ways: `tenacity` 9.1.4 instead of 9.2.1, because `google-genai` requires `tenacity<9.2.0`, plus nine added packages (`google-genai` and the eight dependencies pinned above). `tenacity` is a retry library, and Inspect's backoff formula is the same in both versions; numpy (2.4.6), inspect_ai (0.3.295) and everything the grader imports are the locked versions. Built this way on 2027-01-02, it froze byte-identical to the environment of the counted Gemini pilot. It must be arm64: the pilot's x86_64 attempt was refused by the grader (trace hash mismatch).

```bash
source ../.venv-gemini/bin/activate
: "${GOOGLE_API_KEY:?}"
TASK_FILE=capacitybench/inspect_task_v2.py TASKS=data/v2/tasks.jsonl MODELS_FILE=models_v2.txt \
  MODELS_FILTER='^google/gemini-4-neon$' \
  LOG_DIR=logs-v2-secondary EPOCHS=3 bash scripts/run_all.sh
```

- `MOONSHOT_API_KEY` and `MOONSHOT_BASE_URL` (`https://api.moonshot.ai/v1`) are required for Kimi: Inspect's `openai-api/moonshot/…` provider reads both. The `:?` lines stop before launch if a key is unset.
- Invocations 2 and 3 write to the same directory; their log files have distinct names, so they may run at the same time.
- **The secondary invocations write to their own directory, `logs-v2-secondary`; the registered one writes to `logs-v2`.** Every registered analysis command in preregistration section 8 reads `logs-v2` and stays literally as registered, so none of them sees a secondary log ("What the registered analyses see"). This also moves gpt-6.3-astra, which preregistration section 1 had run "with the same command" into `logs-v2`. That is disclosed, and it removes astra from the registered analyses, where it had been since `frozen-v2`.
- The secondary models' descriptive results come from runs that add `logs-v2-secondary`, each to its own output directory, so no registered output file is overwritten:
  - `python analysis/v2_report.py logs-v2 logs-v2-secondary` with the registered flags and `--out results/v2/report_with_secondary` (`secondary_models.csv`, `admission.csv`, `tokens.csv`). Its registered-family outputs equal the registered run's (AC-4).
  - `analysis/cost_report.py` (spec 13) with `--logs main=logs-v2 secondary=logs-v2-secondary …`.
- **Checked:** the registered regex selects exactly the 7 `# REGISTERED:` models, the lock-environment secondary regex exactly Astra, Opus 5.6 and Kimi, and the Gemini regex exactly Gemini 4 Neon. No line matches two of them, and together they cover every line. This was checked with `run_all.sh`'s own parse-and-filter loop over `models_v2.txt`, and it is tested by `tests/test_secondary_models.py::test_scored_run_filters_split_the_models_file_into_registered_and_secondary` (AC-14), which also checks that this section quotes all three regexes verbatim.
- The preregistration's re-run rule for an unfinished log (the registered command plus `MODES=<mode> MODELS_FILTER=<model>`) applies within each invocation, in that invocation's environment.

## Pilot

Each new line ran on the registered harness, in `loadtest` mode only: `inspect eval capacitybench/inspect_task_v2.py -T mode=loadtest -T tasks_path=data/v2/tasks.jsonl --epochs 1 --limit 2 <the line's flags>`. The `--limit 2` tasks are `v2b-steady-embed-bge-m3-k8-t0.8-k0-a0` and `v2b-steady-rerank-deep-t0.8-k0-a0`. The logs stay outside the repository and are not committed. The pilots started at 05:41 UTC on 2027-01-02. Their scores were not used for any decision.

| Line | Pilot (UTC) | Errored samples | Submitted | Calls stopped at `max_tokens` | Output tokens (reasoning), both samples | Largest output of one call | Flag seen in the request |
|---|---|---|---|---|---|---|---|
| Opus 5.6, medium, 16000 | 05:41:09–05:41:50 | 0 of 2 | 2 of 2 | 0 of 9 | 6,295 (4,358) | 1,247 | `output_config.effort: medium`, adaptive thinking, `max_tokens: 16000` |
| Gemini 4 Neon, high, 32000 | 06:57:11–07:05:31 (fourth attempt; see below) | 0 of 2 | 2 of 2 | 0 of 18 | 140,558 (138,967) | 23,500 | `thinkingLevel: HIGH`, `temperature: 1.0`, `maxOutputTokens: 32000` |
| Kimi K3.1 Pro, max, 32000 | 07:08:25–07:21:14 (second attempt; see below) | 0 of 2 | 2 of 2 | 0 of 19 | 32,219 (29,532) | 5,242 | `max_tokens: 32000`, `reasoning_effort: max`, no sampling parameters |
| Opus 5.5, low (sweep) | 05:41:10–05:41:29 | 0 of 2 | 2 of 2 | 0 of 9 | 3,009 (1,536) | 853 | `output_config.effort: low` |
| Opus 5.5, high (sweep) | 06:02:46–06:04:05 (rerun) | 0 of 2 | 2 of 2 | 0 of 8 | 11,954 (10,020) | 5,053 | `output_config.effort: high` |
| Astra, low (sweep) | 05:41:08–05:41:27 | 0 of 2 | 2 of 2 | 0 of 10 | 731 (61) | 138 | `reasoning.effort: low`, `max_output_tokens: 16000` |
| Astra, high (sweep) | 05:41:09–05:54:15 | 0 of 2 | 2 of 2 | 0 of 18 | 9,493 (8,303) | 5,137 | `reasoning.effort: high` |

- **Tool calling.**
  - Every completed sample called `load_test`, then `submit`, in the registered format.
  - Every Claude and OpenAI call ended with stop reason `tool_calls`. Gemini reports `stop` on every call, including tool-call turns, which is how Inspect maps Gemini's finish reason.
  - Opus issued several `load_test` calls in one turn (up to 8 per sample in at most 5 calls), all within the budget of 8.
- **Max tokens** were not binding for any completed line. The largest single call used 5,137 of 16,000 on the 16,000-token lines, and 23,500 of 32,000 (73%) for Gemini 4 Neon. Gemini thinks far more than the others: 63,036 and 77,522 output tokens per sample, against at most 7,774 for any other line. So 16,000 would not have been enough for it, and 32,000 leaves about 27% headroom on these two tasks.
- **Gemini 4 Neon took four attempts.** Only the fourth counts as the pilot.
  1. 05:41:15: both samples were refused with "Your prepayment credits are depleted", from AI Studio's prepay. The request still showed every flag reaching the API.
  2. 06:31:56, after the owner's top-up: one call finished (75 s), then two calls stayed open for over 17 minutes. This is the stalled-connection pattern of the first Opus 5.5 high run, so the run was stopped.
  3. 06:47:45, the same flags plus `--timeout 600`: calls ran normally (17 calls, 9–199 s each). But one sample errored with `TraceMismatchError` (trace hash mismatch for seed 5259276700) and the run was stopped. The cause was the scratch venv: uv had built it on an x86_64 (Rosetta) Python 3.11.18, and trace hashes match only on arm64, the reference platform. This came from the environment, not the model: the grader refuses loudly, as designed.
  4. 06:57:11, the same command in a scratch venv rebuilt on the arm64 Python 3.11.12 (the lock plus `google-genai==3.12.0`): 0 errors. Both samples made 8 `load_test` calls and one `submit` over 9 calls, and both passed.
  - Gemini must run from an arm64 environment in the scored run, like every other model (see "Open items" 2).
- **Kimi K3.1 Pro took two attempts.**
  1. 05:52:19: `GET /models` succeeded, but every chat request returned HTTP 429 `exceeded_current_quota_error` ("account … is suspended due to insufficient balance"). Two runs went side by side, one as `openai-api/moonshot/…` and one with the native `moonshot/…` provider. Both were stopped after 42 HTTP retries, with no completed call and no tokens billed.
  2. 07:08:25, after the owner's recharge, run once as committed (`openai-api/moonshot/kimi-k3.1-pro`, the arm64 project venv, `--timeout 600`): 0 errors, and both samples submitted.
     - One sample sent an off-grid config (`max_containers=1`). The harness answered with an `invalid config` error that uses no budget, so that sample made 9 `load_test` calls, 8 of them counted.
     - Kimi at `max` thinks about twice as much as Opus 5.6 at medium (32,219 output tokens, against 6,295), but only a quarter as much as Gemini 4 Neon.
- **The first Opus 5.5 high run was stopped.** One generate call opened at 05:41:51 UTC with HTTP 200 and was still streaming after 20 minutes. That is longer than 16,000 tokens at the observed 20 tokens/s, so it was treated as a stalled stream and killed.
  - It was rerun with the same flags plus `--timeout 600`. `timeout` is not a field that `v2_report` checks, and the rerun finished in 80 s.
  - The stopped run wrote no usage, so its cost is bounded, not measured. Its trace shows 6 calls: 4 completed and 2 still streaming when killed. Each is capped at 16,000 output tokens, so the cost is at most about $1.
  - Every line spec 14 adds now carries an `--attempt-timeout`, which does cut a stalled attempt (the `--timeout 600` used here does not), and `--max-retries 10`, which bounds the retries (see "The lines"). The `frozen-v2.1` lines set none of these; whether to add them is a question for the scored-run spec.
- **Spend:** about $4.3 from the logged usage, at list prices:
  - Opus 5.6: $0.21;
  - Opus 5.5 low: $0.12, high: $0.34;
  - Astra low: $0.08, high: $0.48;
  - Gemini 4 Neon: $2.71, at $3 input, $15 output and $0.15 cached input per MTok (implicit caching) [G4];
  - Kimi K3.1 Pro: about $0.39 at an unverified $2 / $10 per MTok with cache reads free; at most about $0.71 with cache reads at the full input price.

  The stopped runs wrote no usage, so their costs are bounds:
  - the Opus 5.5 high run: at most about $1;
  - Neon attempts 2 and 3: about $2.9 at a generous 200 tokens/s over their traced call time, plus at most about $1 if attempt 2's two stalled calls were billed in full.

  Kimi's first attempt was refused before billing. The worst case is therefore about $9.5, and the likely total about $6, under the $10 cap.
- **AC-7** passes on the pilot logs, with Opus 5.6, Gemini 4 Neon and Kimi K3.1 Pro in `main`: `main []`, `low []`, `high []`. The check against `models_v2.txt` refuses both `low` logs by name, citing `reasoning_effort='low' (models file: 'medium')`.

**Pilot commands, as run.** Gemini's needs an arm64 environment with `google-genai` ("Open items" 2):

```bash
inspect eval capacitybench/inspect_task_v2.py -T mode=loadtest -T tasks_path=data/v2/tasks.jsonl --epochs 1 --limit 2 \
  --model google/gemini-4-neon --max-tokens 32000 --temperature 1.0 --reasoning-effort high --timeout 600 --log-dir $PILOT/main
inspect eval capacitybench/inspect_task_v2.py -T mode=loadtest -T tasks_path=data/v2/tasks.jsonl --epochs 1 --limit 2 \
  --model openai-api/moonshot/kimi-k3.1-pro --max-tokens 32000 --reasoning-effort max --timeout 600 --log-dir $PILOT/main
```

**Every new line met the pilot bar:**
- every sample ended with a `submit` call;
- no call stopped at `max_tokens`;
- zero errored samples;
- AC-7 passed.

No line changed because of the pilot. Any change to a line before the tag is a Deviations row.

## What may change

- `models_v2.txt`: three appended model lines and their comment block, and the updated header line that names the secondary models. No existing model line changes.
- New: `models_v2_effort_low.txt` and `models_v2_effort_high.txt`, which join the rule-10 frozen list.
- `tests/test_models_v2.py`: the count test allows the three new lines (11 lines, with Gemini and Kimi at 32000). New: `tests/test_secondary_models.py`.
- `docs/v2/preregistration.md`: one appended Deviations row, "spec 14 row (a)", holding the inclusion rule, the rule-10 disclosure and the pilot.
- `docs/thesis.md`: one A9 paragraph in the v2 disclosures.
- `AGENTS.md`: rule 10's v2 list names the two effort files and this spec.
- This spec.

## Open items for the owner

1. **"Flagship" is a judgement call for two vendors.**
   - Anthropic's overview recommends Opus 5.6 as the default, but it also lists Claude Fable 5.2 ($8 / $40 per MTok, default effort `high`) "for demanding reasoning and long-horizon agentic work, or when your evals on Claude Opus 5.6 at higher effort still fall short" [A1].
   - Google calls Gemini 4 Carbon "Our strongest reasoning model for complex software engineering", and Neon "Frontier-level intelligence with fast task completion" [G1].
   - The owner chose Opus 5.6 and Neon. The rule as registered reads "flagship" as each vendor's recommended general-purpose frontier model.
   - A reviewer may argue for Fable 5.2 or Carbon. Carbon's 2026-12-23 pilot and its deferral are already in the Deviations table.
2. **Gemini needs `google-genai`, which the lock does not allow.** `requirements-lock.txt` pins `tenacity==9.2.1`, and every `google-genai` release from Inspect's minimum (3.3.0) on requires `tenacity<9.2.0`. So `uv pip install -c requirements-lock.txt google-genai` has no solution.
   - The pilot ran in a scratch venv on the arm64 Python 3.11.12: the lock plus `google-genai==3.12.0`, with tenacity downgraded to 9.1.4. Any Gemini environment must be arm64, or the grader refuses to score (pilot attempt 3).
   - Running Gemini in the scored run needs one of these:
     - (a) a `gemini` extra plus lock lines with tenacity 9.1.4. This changes the frozen `pyproject.toml` and `requirements-lock.txt` under rule 10, with a Deviations row.
     - (b) running Gemini from a separate, disclosed environment. This is what "Scored-run invocation" specifies: Gemini runs from an arm64 lock-plus-`google-genai` environment with `tenacity` 9.1.4, as its own `run_all.sh` invocation (invocation 3); the other secondary models run from the lock environment.
     - (c) dropping Gemini.
   - This branch changes neither file.
3. **Billing.**
   - Google's AI Studio prepay was topped up on 2027-01-02, and Neon's pilot then ran.
   - Moonshot's account was suspended for insufficient balance until the owner's recharge on 2027-01-02. Kimi's pilot then ran.
4. **Dollars for the new models.** `data/v2/prices.json` is frozen and lists only the Anthropic models, so `tokens.csv`'s `cost_usd` is blank for every secondary model. Prices read 2027-01-02:
   - Opus 5.6: $4 / $20 per MTok [A1]
   - Gemini 4 Neon: $3 / $15 [G4]
   - gpt-6.3-astra: $8 input, $0.40 cached, $40 output, up to 272K input [O3]
   - Kimi K3.1 Pro: $2 / $10, from a secondary source only, because the table on Kimi's pricing page did not render; unverified.

   Spec 13's cost script can carry its own dated sheet.
5. **The scored-run spec** runs these lines alongside the registered ones. It records a run date for Neon, Astra and Kimi, which have no dated snapshot; Claude IDs are pinned snapshots [A1].

## Sources (read 2027-01-02)

- [A1] https://platform.claude.com/docs/en/about-claude/models/overview: the latest models, their IDs, default effort and prices.
- [A2] https://platform.claude.com/docs/en/build-with-claude/effort: "Default effort level".
- [A3] Anthropic Models API `GET /v1/models`: `claude-opus-5-6` (created 2026-12-21; `effort` low to max; adaptive thinking only) and `claude-opus-5-5`.
- [O1] https://developers.openai.com/api/docs/models/gpt-6.3-astra: effort values, "flagship", 128,000 max output, no dated snapshot.
- [O2] https://developers.openai.com/api/docs/guides/reasoning: the default effort is medium.
- [O3] https://developers.openai.com/api/docs/pricing.
- [G1] https://aistudio.google.com/docs/models (ai.google.dev redirects here).
- [G2] https://aistudio.google.com/docs/thinking: the default thinking level for each model.
- [G3] Gemini API `GET /v1beta/models`: `models/gemini-4-neon` (version 3.0, input 1,048,576, output 65,536, temperature 1, topP 0.95, topK 64, thinking true).
- [G4] https://aistudio.google.com/docs/pricing.
- [K1] https://platform.kimi.ai/docs/guide/use-thinking-effort: the model ID `kimi-k3.1-pro`; efforts low, high and max, default max.
- [K2] https://huggingface.co/moonshotai/Kimi-K3.1-Pro (the card and `config.json` at `c51ef07`): quantisation and default effort.
- [K3] https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart: the base URL, fixed sampling, and `max_completion_tokens` (default 131,072).
- [AA1] https://artificialanalysis.ai/models/open-source: Intelligence Index v5.1.1 and its open-weight ranking (the page gives no date for the index).
- [I1] Context7 `/ukgovernmentbeis/inspect_ai`, `docs/providers.qmd`: the `openai-api/<provider>/<model>` convention and the `<PROVIDER>_API_KEY` / `<PROVIDER>_BASE_URL` variables.
- [I2] inspect_ai 0.3.295, `model/_providers/_google_reasoning.py`: `gemini_thinking_level`, and the levels Neon accepts.
- [I3] inspect_ai 0.3.295, `model/_providers/moonshot.py`: drops the fixed sampling parameters, maps K3 effort (`max` passes through), fills empty assistant content, and maps a named `tool_choice` to `required` for K3.

- [I4] Installed `inspect_ai` 0.3.295: `model/_retry.py` (`timeout` as a tenacity `stop_after_delay` stop condition, checked after each attempt), `model/_model.py` (`attempt_timeout` as a per-attempt `anyio.move_on_after`; `AttemptTimeoutError` always retried), `model/_generate_config.py` (field docs), `model/_providers/google.py` (`timeout` also sets the Gemini HTTP timeout). Context7 `/ukgovernmentbeis/inspect_ai` (0.3.292), `design/stream-idle-timeout.md`: "`timeout` — the total retry budget per generate call … `attempt_timeout` — a per-attempt `anyio.move_on_after` cancel scope … on expiry the attempt is abandoned with `AttemptTimeoutError` and retried".
- [I5] Installed `inspect_ai` 0.3.295: `model/_openai.py` (`params["max_tokens"] = config.max_tokens`; `needs_max_completion_tokens` is true only for gpt-5 and o-series), `model/_providers/openai_compatible.py` (the rename), `model/_model_output.py` (`as_stop_reason`: `length` becomes `max_tokens`).

**Not verified:**
- Kimi K3.1 Pro's API price.
- The precision Moonshot serves.
- The date of index v5.1.1: the Artificial Analysis page does not give one, so the ranking is as read on 2027-01-02.

## Acceptance criteria

In the commands:
- **`PY`** is the project venv's Python. Every Python command runs from the worktree root as `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY ...`.
- **`PT`** is `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts= -p no:cacheprovider`.
- **`OWN`** is `origin/v2-integrate...HEAD`.
- **`PILOT`** is the directory of pilot logs outside the repository, with the subdirectories `main` (the `models_v2.txt` lines), `low` and `high`.

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-1 | The 7 REGISTERED lines and the H5 pair are unchanged | PT `tests/test_secondary_models.py -k registered_family` | 1 passed |
| AC-2 | The three new lines and Astra's carry exactly the flags in "The lines", and none is REGISTERED | PT `tests/test_secondary_models.py -k secondary_lines` | 1 passed |
| AC-3 | The effort files differ from the main lines, in the checked generate config, only in `reasoning_effort`. A sweep log is refused by `models_v2.txt` and accepted by its own file, and a medium log is refused by a sweep file | PT `tests/test_secondary_models.py -k "effort_files or sweep_log"` | 2 passed |
| AC-4 | The registered-family outputs are byte-identical with and without secondary logs (end to end, through `v2_report.main`) | PT `tests/test_secondary_models.py -k registered_outputs_identical` | 1 passed |
| AC-5 | Every models line splits as `run_all.sh` splits it, and the budget test allows the new lines | PT `tests/test_secondary_models.py -k split_like_run_all`; then PT `tests/test_models_v2.py` | 3 passed; then 5 passed |
| AC-6 | No model line of `frozen-v2.1` is removed or changed | `git diff frozen-v2.1 -- models_v2.txt \| grep '^-[^-#]'` | no output |
| AC-7 | The pilot logs pass `v2_report`'s log and generate-config checks against the committed files | AC-7 command below | `main []`, `low []`, `high []` |
| AC-8 | One Deviations row is added and none is edited | AC-8 commands below | `1` and `0` |
| AC-9 | Thesis A9 and AGENTS.md are updated | `grep -c "spec 14" docs/thesis.md AGENTS.md` | each at least 1 |
| AC-10 | This branch touches only the files in "What may change" | `git diff --name-only OWN` | exactly `AGENTS.md`, `docs/tasks/14-secondary-models.md`, `docs/thesis.md`, `docs/v2/preregistration.md`, `models_v2.txt`, `models_v2_effort_high.txt`, `models_v2_effort_low.txt`, `tests/test_models_v2.py`, `tests/test_secondary_models.py` |
| AC-11 | No frozen code or data changed | `git diff --name-only OWN -- capacitybench analysis scripts modal_serving pyproject.toml requirements-lock.txt data`; then `git diff --name-only --diff-filter=MDR frozen-v2.1 HEAD -- capacitybench analysis scripts modal_serving pyproject.toml requirements-lock.txt data` (only files that existed at the tag: spec 13, merged before this branch, added new files under these paths) | no output; then no output |
| AC-12 | No local paths or secrets are committed | `git diff OWN \| grep -nE '^\+.*(/Us[e]rs/\|/priv[a]te/tmp\|sk-[A-Za-z0-9]{20}\|AIza[0-9A-Za-z_-]{20})'` (the bracket classes stop the pattern matching this line) | no output |
| AC-13 | The full suite is green | PT | 0 failed |
| AC-14 | The three scored-run filters split `models_v2.txt` into exactly the registered lines, the lock-environment secondary lines and Gemini, and only spec 14's lines carry `--attempt-timeout` and `--max-retries 10`, at the values in "The lines" | PT `tests/test_secondary_models.py -k "scored_run_filters or attempt_timeout"` | 2 passed |
| AC-15 | Both secondary invocations write to `logs-v2-secondary` and the registered one to `logs-v2`; over a registered-only directory, `sensitivity.py`'s order check and printed order contain only the registered models (its label lists every models-file line, disclosed) | PT `tests/test_secondary_models.py -k sensitivity_sees_only_registered` | 1 passed |

AC-7 (`main` holds the Opus 5.6, Gemini 4 Neon and Kimi K3.1 Pro pilots):

```bash
for d in main low high; do f=models_v2.txt; [ $d = main ] || f=models_v2_effort_$d.txt
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -c "
import sys; sys.path.insert(0, 'analysis'); import v2_report as v2
print('$d', v2.check_logs(['$PILOT/$d'], 0, False, 'data/v2/tasks.jsonl', models=v2.load_models_file('$f')))"; done
```

AC-8:

```bash
git diff OWN -- docs/v2/preregistration.md | grep -c '^+| '
git diff OWN -- docs/v2/preregistration.md | grep -c '^-| '
```
