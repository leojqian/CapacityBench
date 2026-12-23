# CapacityBench v2 red-team (pre-tag), 2026-12-23

Checkout: main at 9599695. Read-only; no model calls, no deploys. Every number below
came from a local script run in this session (scripts in :
fixed.py, probe.py, probe2.py, v2mech.py; the other checks were inline `python -` runs against the repo venv).
Items already on the known list are not repeated.

Count: 2 blockers, 4 should-fix-before-tag, 4 disclose, 2 nits.

---

## B1 (blocker). A trivial 8-probe template search scores 0.869. It beats both registered comparators and the "ceiling reference", and the decision space collapses to GPU × min_containers

**Evidence.**
- The v2 oracles are nearly one template. Of 96 oracles, `wait_ms`=0, `buffer_containers`=0, `max_containers`=4 and `scaledown_window_s`=10 together with `max_batch_size` 32 or 16 make up 47 configs (top 4 configs: 16, 14, 9 and 8 tasks). The most common v2 oracle, (A100, 32, 0, 1, 0, 4, 10), is also the most common v1 oracle (5 of 24 in `data/tasks.jsonl`). v1 is public, so the template can be derived without any v2 data.
- **Template probe** (probe.py). Load-test the 8 configs {L4, A100} × min_containers {0, 1, 2, 4}, with batch 32, wait 0, buffer 0, max 4 and scaledown 10, on the dev trace. Pick the cheapest that meets the targets, with no margin. Grading on held-out gives:
  - v2: **mean 0.869, pass 0.885** (steady 0.921, diurnal 0.871, burst 0.814).
  - v1 tasks: 0.860 (v1 Opus 5.5: `oneshot` 0.909, `loadtest` 0.891).
- Against the registered baselines (prereg §9): `plan_probe` (V3 comparator) 0.524, `queueing_v2` (V4 comparator) 0.486, `dev_exhaustive` ("ceiling reference") 0.768, `sibling` 0.621.
- Ceiling of the template family (probe2.py): picking the best of the 8 configs per task in hindsight on held-out gives **0.952**. Restricting the answer to 8 of 5,184 configs loses about 5% of the achievable score.
- `oneshot` analogues (fixed.py):
  - The single fixed v1-modal config (A100, 32, 0, 1, 0, 4, 10) on all 96 tasks: 0.408, pass 0.51.
  - "A100 if the profile is rerank-large, else L4", with the rest of that template: 0.480 (in-sample on the v2 oracles). That ties `queueing_v2` (0.486).
- The pilot (`logs-v2-pilot/`, 2 tasks) shows the same thing. Opus, Sonnet and gpt-6.3-astra scored 1.000 in both modes. Their answers are template configs, for example (A100, 32, 0, 1, 0, 4, 10) and (A100, 32, 0, 2, 0, 4, 10).

**Why a reviewer cares.**
- V3 ("beats the information-matched non-LLM comparator") and V4 will be "confirmed" against comparators that lose 0.35 to a rule a reviewer can write in ten minutes from the public v1 table.
- `dev_exhaustive` is labelled "ceiling reference" (prereg §9 table), but a budget-8 rule beats it.
- The benchmark mostly measures whether the agent knows the template and picks min_containers among 4 values. Frontier models will cluster at 0.9 or above, so V7 rankings among Opus, Sonnet, GPT and Gemini will be noise.
- The workshop-plan diversity gate (`constant` ≥ 0.5) missed this. It tests one leave-slot-out config, not a small family plus probes.

**Minimal fix (before the tag).**
- Register `template_probe` in `search.py` as a reference baseline. Build its template from v1 oracles only (the v1 modal config, varying GPU and min_containers), and add its rows to `results/v2/search_baselines.csv`.
- Either make it the V3 comparator, or state V3 as "Opus vs the stronger of {plan_probe, template_probe}", with that rule fixed now.
- Add the single fixed v1-modal config as a `oneshot` reference next to V4.
- Rename `dev_exhaustive` from "ceiling reference" to "overfit dev-trace reference".
- Add a limitation: wait/buffer/max/scaledown are near-constants in the oracles (pinned shares: wait 71%, buffer 79%, max 1%; modal values 0/0/4), and an 8-config family reaches 95% of the attainable score.

## B2 (blocker for V2's interpretation). V2's interaction is mechanically positive for any pair where A is more efficient than B; it does not test "latency scale"

**Evidence** (v2mech.py, on the 15 v1 tasks feasible at +45 ms, using the committed `results/sensitivity/oracles_shifted.csv` and `analysis/sensitivity.perturb(..., shift_target=True)`):

| Pair (no LLM involved) | gap(0) | gap(45) | D = gap(0) − gap(45) |
|---|---|---|---|
| frozen oracle config − (oracle config with min_containers one grid step up) | 0.551 | 0.100 | **+0.451** |
| template-probe config − (the same bumped config) | 0.484 | 0.140 | **+0.344** |

The prereg's v1 LLM estimate is +0.324. The frozen oracle itself, the perfect +0 planner, scores 0 at +45 on 10 of these 15 tasks.

**Why.** The answers were chosen for the stated (+0) tables, and the models never see the +45 tables. Re-grading under +45 service time with a +45 target adds queueing load, so it moves the feasible boundary. Answers that sit on the +0 boundary (high score) fail, and slack-heavy answers survive. So D > 0 follows from gap(0) > 0 (V5) plus "the perturbation breaks efficient answers". It is not evidence that the capability gap depends on the latency scale, which is how §3 words V2 ("does the Opus–Haiku gap depend on the latency scale?"). V2's confirmation is close to implied by V5's, so the family has about three independent claims, not four.

**Minimal fix.** Choose one:
- (a) Re-render the prompt with the +45 tables and targets, run the models on it, and compare the gaps (a real latency-scale test).
- (b) Reword V2 as "robustness of fixed answers to service-model misspecification", and register a non-LLM null: D for (oracle config − baseline) pairs, or D predicted from each answer's `slack_ms`. Test the LLM D against that null.
- (c) Move V2 out of the confirmatory family.

Whichever you choose, the paper must not read a confirmed V2 as "the gap is an artefact of the latency scale".

## S1 (should-fix). Provider and infra errors score 0 as model failures; nothing retries them

**Evidence.**
- Prereg §7 and ruling R25: "errored or unscored sample is an invalid answer scoring 0, with no retry".
- `scripts/run_all.sh` passes `--no-fail-on-error` and no `--retry-on-error`. Inspect 0.3.295 supports `retry_on_error` (`inspect_ai/_eval/eval.py:172`).
- With `--no-fail-on-error`, a run whose samples error still finishes. `report.sample_to_record` marks those samples `errored` and they score 0. The only cause it separates out is `error:context_length` (`analysis/report.py:53-64`).
- The pilot already hit non-model failures:
  - gemini-4-carbon: "Quota exceeded … Free Tier … limit: 0", in both modes (`logs-v2-pilot/*FMU2pofa*`, `*3Yngnp2K*`);
  - gpt-6.3-astra: "400 – Invalid model ID". The model string carried the flags, `"model": "gpt-6.3-astra --max-tokens 16000 --reasoning-effort medium"` (`*Aw3PSaDo*`, `*HEEKhq3H*`).

**Why it matters.** Adding Gemini, DeepSeek and Kimi brings new rate-limit and quota regimes. One quota event writes a block of zeros that reads as "the model can't plan", and v1's context-length zeros came from the serving config, not the model.

**Fix.**
- Add `--retry-on-error 3` to `run_all.sh`.
- In `report.py`, classify errors as infra (HTTP 429/5xx, quota, timeout, connection, our serving context limit) or model.
- Register a rule: infra-errored samples are re-run with `inspect eval-retry` up to N times; whatever remains is reported per (model, mode); a cell with more than X% infra errors is excluded and listed.

## S2 (should-fix). The analysis never checks a log's generation settings against `models_v2.txt`

**Evidence.**
- `v2_report.check_logs` / `log_refusal` check the task file, `variant` and `tasks_path` only.
- `_logs.samples_from_logs` keys on `lg.eval.model` and "later log wins".
- `grep generate_config analysis/` finds nothing.
- The pilot logs record `model_generate_config` (for example `{'max_tokens': 16000, 'temperature': 1.0, 'reasoning_effort': 'high'}`), so the check is possible.

**Why.** A re-run with wrong or missing flags, such as a hand-typed `inspect eval` or a different effort, merges silently into the registered model's cells. The known fixes to effort and Qwen flags rely on the flags being honoured, but nothing verifies it.

**Fix.** In `check_logs`, parse `models_v2.txt` and refuse, by file name, any log whose `model_generate_config` `temperature`, `top_p`, `max_tokens` or `reasoning_effort` differs from the model's line, or whose model is not in the file. Secondary models go in their own models file and log directory.

## S3 (should-fix). Adding secondary models changes the registered secondary results for the original 6

**Evidence** (`analysis/v2_report.py`):
- `build_headlines` takes `models = sorted({r["model"] for r in llm})` from whatever is in the logs.
- The max-T crit runs over `mx_models` (every model in the mode), and the within-mode Holm runs over all pairs (`clustered_paired`). With 10 models that is 45 pairs instead of 15.
- V6 has n = number of models, and the prereg says "n = 6".
- `rank_intervals`, `split_half_tau` and `ranking_stability` use the *intersection* of tasks over all models (`_score_matrix`, line ~372; `ranking_stability`, line ~72). One incomplete secondary model (say, rate-limited Gemini) shrinks the task set for every model, and the k = 96 stability becomes NaN.

**Why.** The prereg's secondary families are defined over "the 6 models in models_v2.txt". Silently widening them changes every secondary interval and p-value, and the incomplete-model shrinkage changes results for models that ran cleanly.

**Fix.** Before the tag, pick one:
- Freeze the family membership: compute max-T, Holm, V6 and V7 over the 6 registered models, and report the added models in a separate exploratory block with their own families.
- Amend the prereg to list all models now.

Either way, compute rankings over the registered models' tasks, not over the intersection with optional models.

## S4 (should-fix). Reasoning effort is not matched across providers, and V7 ranks across providers

**Evidence.**
- `models_v2.txt` gives `--reasoning-effort high` to Anthropic and `medium` to gpt-oss.
- The pilot logs for the added models record gpt-6.3-astra `{'max_tokens': 16000, 'reasoning_effort': 'medium'}` (no temperature) and gemini-4-carbon `{'max_tokens': 16000, 'temperature': 1.0, 'reasoning_effort': 'medium'}`. The known fix covers Claude-vs-v1 effort, not effort across providers.

**Why.** With frontier models already near ceiling (B1), "high" against "medium" can decide the order among Opus, Sonnet, GPT and Gemini. A reviewer will read V7 and the per-model table as a capability ranking.

**Fix.** Register one rule for every provider, such as "provider default, recorded" or "the maximum documented effort", and put it in the models file with the max-token budget the rule implies. Label every cross-provider comparison "at the stated settings".

---

## D1 (disclose; cheap to fix). Ties inflate the "dev-trace position" metric

`v2_report.dev_percentile` counts held-out traces with `p95 <= dev p95`. Exact p95 ties are common, because latencies take discrete table values. On v2:

| Config | P(≤) | P(<) |
|---|---|---|
| reference config | 0.679 | 0.385 |
| oracle config | 0.560 | 0.506 |

With ties counted as one half, both are about 0.5: the dev trace is not systematically atypical. The registered `≤` figure would wrongly suggest it is pessimistic. Fix: count ties as 1/2 (mid-rank), or report `<` and `=` separately.

## D2 (disclose, or fix the sentence before the tag). The prompt misdescribes the oracle, and the score cap hides answers that beat it

- `prompts.RULES`, which v2 reuses unchanged, says the oracle is "the cheapest config on the grid that passes", meaning on held-out traces. In fact it is chosen on the oracle seeds. Five oracles fail held-out (known).
- Agents can also beat the oracle on held-out. From `results/v2/search_baselines.csv`, re-graded:
  - 228 distinct non-oracle passing configs score exactly efficiency 1;
  - on **17 of 96 tasks**, at least one baseline config passes held-out at a mean cost strictly below the oracle's. That is a lower bound, from baseline configs only. The largest raw ratio, oracle ÷ agent, is 1.162 (`burst-embed-small-t1.0-k1-a0`), and the median of the 44 is 1.011.
- `min(1, ·)` maps all of these to 1, so "score 1" does not mean "found the cheapest passing config". A risky answer that gets lucky on held-out earns full marks.

Fix:
- State it in the paper.
- Optionally log the uncapped ratio per answer.
- Correct the RULES sentence in `prompts_v2` ("cheapest config that passes on separate oracle traces") before the tag.

## D3 (disclose). Construct claims that the benchmark cannot support as worded

- §3 says V2 is "does the gap depend on the latency scale". See B2.
- §1 says a score "says how close the answer comes to the cheapest passing config". See D2: it is capped against a config chosen on other seeds.
- The thesis and paper text about "planning across six knobs" should be checked against B1: four knobs are near-constant.

## D4 (disclose). Headroom-normalised gain (V6) is ill-conditioned near the ceiling

- `headroom_gain = (lt − os) / (1 − os)` divides by a near-zero denominator for models at 0.9 to 0.97, which is most frontier models given B1. For example, os 0.97 and lt 0.95 give −0.67.
- `report.spearman` does not drop NaN. `np.argsort` puts NaN last, and `v == u` is False for NaN, so a model at oneshot = 1.0 (headroom NaN) is silently ranked as the *largest* gain instead of being excluded.

Fix: drop NaN before ranking, report the raw gain next to it, and treat V6 as descriptive only.

---

## N1 (nit). Answer strictness and naming

- `Answer`/`Config` use `extra="forbid"`, so a harmless extra key such as `"notes"` scores 0.
- The prompt intro names the knob `scaledown_window` (Modal's name), but the grid key is `scaledown_window_s`. v1 saw 2 misspelled `scaleddown_window_s` answers.

Both are formatting failures counted as planning failures. Report the valid rate next to the score (already in `metrics.csv`) and say so in the paper.

## N2 (nit). Target rounding

`sample_task` sets `p95_ms = round(tightness × ref_p95, 1)`, which can round *below* the reference config's dev p95 at t = 1.0. It has no effect on grading; noted only for the generator description.

---

### Checked and found sound (no finding)

- `load_test` budget: the check and the increment run with no `await` between them, so parallel tool calls cannot overspend. Invalid configs return before the budget check, by design.
- No seed, trace, oracle or task id reaches the prompt. `render` uses the profile, scenario, tables, traffic parameters and grid only.
- The scorer re-parses only the last `submit` call.
- Off-grid answers are rejected, never rounded (`ConfigSpace.validate_config`).
- The grader refuses to score on a missing or mismatched trace hash.
- Calling the reference config through `load_test` reveals the tightness (target ÷ dev p95). That is harmless, because it adds nothing about held-out traces.
- `.venv/bin/python -m pytest -q` passed in this session (exit 0, all dots).
