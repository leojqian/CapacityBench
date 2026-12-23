# Fix eleven things, then freeze CapacityBench v2

CapacityBench v2 is now robust enough for a strong workshop paper, but not yet "zero holes". It is not robust enough for an ICML 2027 or NeurIPS main-track acceptance without the v3 realism work. Amendment A and the hardening PR closed most of what the earlier audit ranked as blocking:
- slot-clustered inference;
- named V3/V4 arms;
- an interaction-form V2;
- planner v2 and the information-matched `plan_probe`;
- GP-BO and warm-started search;
- a power table;
- a coherent v2 prompt with paraphrases;
- fresh-trace regrading.

On statistics, pre-registration and baselines, v2 sits above nearly every published agent benchmark. Only **16.0%** of 445 LLM benchmarks run any statistical test ([Bean et al.](https://arxiv.org/html/2511.04703v1)), and CapacityBench's search-baseline ladder is more complete than any serving peer's. Three kinds of hole remain.

**First, new, concrete defects in the model protocol that must be fixed before `frozen-v2`.** The file that freezes at the tag records three of them as if they kept v1's behaviour:
- `models_v2.txt` sets effort `high` for Opus and Haiku, whose documented default (what v1 ran at) is `medium`;
- the Qwen flags rest on a model that is not the one served;
- the open-weight serving budgets are unequal, in DeepSeek's favour.

**Second, a written record that is currently false.** The pre-registration still opens "no LLM has been run on any v2 task", although 12 pilot logs exist. Six of them are from open-weight models and appear in no Deviations row.

**Third, holes that are open by design: no sim-vs-real validation and no code-enabled condition.** They are disclosed and scoped for a workshop. Every main-track reviewer will still find them, because each serving-optimisation peer since mid-2026 grades on real GPUs.

The path is eleven pre-tag fixes, mostly text, flags and small code guards; a set of independent checks that run beside the scored run; and the realism package in v3.

## CapacityBench beats its peers on rigour and trails them on realism

The fairest comparison set is the 2025–2026 cluster of infrastructure-agent and simulator-graded benchmarks. On the axes reviewers can check from the paper, CapacityBench v2 is above the bar on most and clearly below it on one.

| Axis | Peer practice (accepted or recent) | CapacityBench v2 | Verdict |
|---|---|---|---|
| Tasks | 3–20 on real hardware (ServerBench, InferenceBench, RSIBench-Infra); 48–700+ in simulated or live environments (AIOpsLab, ITBench, SimuHome, DevOps-Gym) | 96 tasks in 24 slot clusters | At bar; the binding constraint is 24 clusters, not 96 tasks |
| Models | 6 (Infrathon, ConstraintBench), 9 (HAL), 11 (ServerBench), 18 (SimuHome) | 7 (3 Claude, 4 open-weight); no OpenAI or Google | Low end; single closed provider |
| Repeats | Often 1 run per pair (ServerBench); 3 attempts is common; pass^k up to 8 | 3 epochs × 5 held-out traces | At bar |
| Non-LLM baselines | None or defaults in most; BO, random and grid (NoeVera); hyperparameter search (InferenceBench) | Constant, random, local, TPE and warm TPE, GP-BO, planner v2, `plan_probe`, dev-exhaustive | **Above every peer** |
| Human or expert anchor | Rare; only RE-Bench times experts | None | At bar for systems benchmarks |
| Environment validated against reality | Real GPUs (ServerBench, InferenceBench, Infrathon, RSIBench-Infra); NoeVera's simulator at Spearman ρ 0.83 against vLLM | Synthetic latency; the v1 calibration was 10–36% optimistic on p95 | **Below bar** |
| Contamination controls | Disjoint held-out seeds; sealed tasks; canaries in agent benchmarks | Held-out seeds never shown; procedural generator; weak canary | At or above bar |
| Statistics | 16% run any test; multiplicity correction "almost absent" | Slot-cluster t, Holm across V2–V5, max-T, power table | **Well above bar** |
| Pre-registration | Essentially absent outside the NeurIPS 2020–21 workshops | Full registration with a "seen before registration" ledger and a Deviations table | **Well above bar** |

Sources for the rows: [ServerBench](https://arxiv.org/html/2611.06841), [NoeVera](https://arxiv.org/html/2611.29255), [InferenceBench](https://icml.cc/virtual/2026/67887), [Infrathon](https://arxiv.org/abs/2611.11995), [RSIBench-Infra](https://arxiv.org/abs/2611.24395), [AIOpsLab](https://arxiv.org/abs/2501.06706), [SimuHome](https://openreview.net/forum?id=LCS1WsGvha), [RE-Bench](https://arxiv.org/html/2411.15114v1), [ICLR 2026 blogpost on evaluation statistics](https://iclr-blogposts.github.io/2026/blog/2026/why-ai-evaluations-need-error-bars/) and [PMLR v181](https://proceedings.mlr.press/v181).

**Simulator-graded benchmarks do reach main tracks, but each has a grounding story CapacityBench lacks.**
- **SimuHome** (ICLR 2026 Oral) implements the Matter industry protocol over 600 human-validated episodes.
- **DC2Grid** (NeurIPS 2026 E&D) drives its physics engines with real workload and weather traces. A reviewer still wrote that "it is not clear how hard to calibrate the simulator to real-world scenarios".
- **DynaSchedBench** (ICML 2026) is framed as a formal scheduling problem, where the simulator *is* the task definition. It still drew a complaint about "bias introduced by the calibration process".

Sources: [SimuHome](https://openreview.net/forum?id=LCS1WsGvha), [DC2Grid](https://openreview.net/forum?id=mWywbjkaJ4), [DynaSchedBench](https://openreview.net/forum?id=zouCZ6s5Zj).

CapacityBench claims real-world planning skill but holds only formal-problem evidence. It is also more exposed than DC2Grid on calibration. Its label is pass or fail at a tight p95 boundary, and its own +45 ms sensitivity showed the v1 headline ranking was no longer detectable once latency moved. A fidelity reviewer can argue that the oracle itself is wrong on real hardware, not merely imprecise. SimVerity adds that two simulators agreeing is not validation: "only physical measurement exposed their shared blind spots" ([SimVerity](https://arxiv.org/abs/2608.25067)). CapacityBench's pruned-equals-exhaustive and fresh-trace checks therefore prove internal correctness, not external validity.

The NeurIPS 2026 E&D reviewer guidelines soften this but do not remove it:
- simulators and contamination go unmentioned;
- "beating a baseline is not required";
- authors "should be rewarded rather than punished for being up front about the limitations".

The same guidelines make missing code a reject and a missing or invalid Croissant file a desk reject ([E&D reviewer guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines); [extended guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsExtendedReviewerGuidelines)).

**The novelty claim survives a December re-check.** No paper found as of 2026-12-23 grades LLM agents on serverless provisioning and autoscaling against an exact cost-optimal oracle. The November wave optimises engines and code for speed on real hardware: Infrathon, RSIBench-Infra, ServerBench. BatchBench remains a position paper with no results ([BatchBench](https://arxiv.org/abs/2605.12272)). Four infrastructure-agent benchmarks appeared in November alone, so the window is narrowing, and a v2 preprint protects priority.

**On the owner's questions: is 96 tasks too small, and should there be more models?** Ninety-six tasks is not small next to peers. The real limit is **24 clusters**, below the roughly 50 balanced clusters that econometric guidance treats as comfortable ([MacKinnon, Nielsen & Webb 2023](https://econpapers.repec.org/RePEc:eee:econom:v:232:y:2023:i:2:p:272-299)). Seven models from one closed provider is the weaker axis. SimuHome's Oral reviews still asked for newer models, small models and thinking modes ([SimuHome reviews](https://openreview.net/forum?id=LCS1WsGvha)).

## Amendment A closed the statistics and baseline holes; the new holes sit in the model protocol

The repository re-read (main @ 9599695, PR #4 @ 8fde505, no `frozen-v2` tag yet) gives this status for the earlier audit's 14 holes. "Lands" says where the remaining work belongs.

| Rank | Hole | Status now | What remains | Lands |
|---|---|---|---|---|
| 1 | No code-enabled condition | Open, scoped | The construct is renamed "unaided planning against a stated service model with a fixed experiment budget" ([prereg](../../../docs/v2/preregistration.md)). It is a near-certain main-track objection | v3 |
| 2 | Ranking depends on a synthetic simulator; fragile at +45 ms | Partly fixed | V2 is now a one-sided interaction test. Not adopted: the pre-registered robust score, the `embed-small` latency-definition fix and any real-Modal validation | Robust score before the tag (recommended); validation in v3 |
| 3 | Baselines lose for nameable reasons | Fixed, minor gaps | Planner v2, `plan_probe`, GP-BO, warm TPE, `local_rs`, the δ family and repeat charging are all in. SMAC3, score-versus-budget curves and a spec-sampled exhaustive ceiling are missing | Beside the run, as exploratory rows |
| 4 | Degenerate, guessable distribution | Disclosed only | `max_containers` = 4 in 96/96 oracles. The sibling-oracle reference scores **0.621**, above `plan_probe` (0.524) and `queueing_v2` (0.486). The diversity gate is still absolute | Before the tag if the 48-cell expansion goes ahead; otherwise v3 |
| 5 | Mis-specified pre-registered statistics | Mostly fixed | Missing: a 5 ms slack grid, a matched null for V1, slot-level `ranking_stability`, extra epochs for noisy models and an external timestamp | Timestamp before the run; the rest is exploratory |
| 6 | One closed provider; effort uncontrolled | Partly fixed, **new defects** | Flags are now explicit, but the effort and Qwen rationales are wrong (below). Still all-Anthropic. gpt-oss-120b still gets 8,192 tokens | Before the tag |
| 7 | Reference fails its own pass rule on 5/96 | Mostly fixed | 96/96 oracles re-verified (same evaluator, disclosed); a 91-task sensitivity; a 50-trace regrade. Missing: a held-out feasibility report and an oracle-seed sensitivity | Beside the run |
| 8 | Contradictory `oneshot` prompt | Fixed | `prompts_v2.py`, `inspect_task_v2.py`, 3 paraphrases on a 24-task subset | Done |
| 9 | Release non-compliance | Open | No LICENSE, no CI, no Croissant, no datasheet | Beside the run; mandatory for E&D |
| 10 | No agent cost; no consistency metric | Partly fixed | `tokens.csv` and an unbiased pass^3 exist. Dollars need an unnamed `--prices` sheet; there is no cost-of-pass | Name the price sheet before the tag |
| 11 | Shallow failure analysis | Open | No annotation protocol | Beside the run |
| 12 | No human or expert anchor | Open | Not mentioned | v3 |
| 13 | Contamination of the public release | Partly fixed | The canary is a custom GUID in a README only. `grep -c CANARY data/v2/tasks.jsonl` returns 0. Oracles and seeds ship in clear | Canary before the tag; split and private seeds in v3 |
| 14 | Minor items | Partly fixed | Repeat charging and the cluster variable are fixed. The 120b < 20b anomaly and the Modal-engineer review are not addressed | 120b via serving parity before the tag |

Most of this comes from reading [repo_status](notes/repo_status_vs_earlier_audit.md) against the code. Three checks were run in that session: the task-file sha256 (`4fa4b7c8…`), a key listing of `tasks.jsonl` and a read of all 12 pilot logs. The test suite and baselines were not re-run.

**The most consequential new hole is the reasoning-effort setting (verified 2026-12-23).** Anthropic's model pages give the default effort as **medium for Opus 5.5 and Haiku 5.5 and high for Sonnet 5.5**. They also say that "setting the effort parameter to the model's default produces exactly the same behavior as omitting it" ([effort docs](https://platform.claude.com/docs/en/build-with-claude/effort); [Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/overview); [Haiku 5.5](https://platform.claude.com/docs/en/models/haiku-5-5/overview)). v1 left effort unset, so it ran Opus and Haiku at medium. `models_v2.txt` sets `--reasoning-effort high` for all three, with the comment that high "is that default effort, now stated". The pilot shows the consequence: Haiku used **16k–44k thinking tokens per sample against a v1 median of about 5.5k–6k**, while Opus and Sonnet stayed close to v1.

This is not cosmetic. A Haiku that thinks several times longer is plausibly a stronger Haiku. That would shrink the Opus−Haiku gap at both latency scales, so it confounds V5 (the H5 replication) and V2 (the gap interaction), two of the four confirmatory tests. The planned fix is right: Opus and Haiku to medium, Sonnet left at high, the comment corrected, and a Deviations row added. The fix is informed by pilot token counts and vendor documentation, not by scores, which makes it a legitimate pre-tag correction. One addition: rerun a one-task check after the change to confirm that `output_config.effort=medium` reaches the API and that Haiku's token use returns to the v1 range.

**The Qwen flags describe the wrong model.** `models_v2.txt` justifies `--temperature 0.6 --top-p 0.95` as Qwen's thinking-mode sampling and as the generation_config that vLLM applied in v1. The served checkpoint is `Qwen3-30B-A3B-Instruct-2507-FP8`. That model "supports only non-thinking mode", and its generation_config is **temperature 0.7, top_p 0.8, top_k 20** ([HF generation_config](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8/blob/main/generation_config.json); [model card](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8)). v2 therefore changes Qwen's sampling while claiming to preserve it. A paper calling it "Qwen3-30B-A3B" with thinking-mode sampling would misreport the model. The fix is either to set 0.7/0.8/20, or to keep 0.6/0.95 as a declared change, and to name the model in full everywhere.

**Open-weight serving budgets are unequal.** DeepSeek gets a 65,536-token context and 16,000 output tokens. gpt-oss-20b, gpt-oss-120b and Qwen get 32,768 and 8,192. DeepSeek also runs a newer vLLM build (0.35.0 against 0.34.0). Context overflow scores 0, and v1 already lost two Qwen `loadtest` samples that way. The open-weight comparisons therefore confound ability with budget, in DeepSeek's favour. The cleanest fix is to raise every open-weight model to DeepSeek's budget. That also gives the v1 gpt-oss-120b < 20b anomaly its fairest re-test.

Three smaller inconsistencies remain:
- PR #4's README says `--max-model-len 32768` while the code says 65,536.
- `modal_serving/` is not on the frozen-file list.
- No model sets a seed, and vLLM is not batch-invariant, so LLM samples are not reproducible. Only grading is deterministic, and the pre-registration does not yet say so ([vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/)).

**The run procedure leaves analyst forks open.** Records are keyed by (model, mode, task, epoch), and the later log wins. `run_all.sh` always runs both modes, so re-running a model whose `loadtest` failed silently redraws its successful `oneshot`. Nothing enforces the pre-registration's "only incomplete logs are re-run". Two further gaps:
- Infrastructure errors that survive Inspect's retries score 0 like model errors, with no error-rate cap.
- A task missing from the generation log silently becomes its own cluster, with no assertion of "96 tasks in 24 clusters".

## The statistics clear the ML bar, but four secondary choices fall below the methods literature

The primary estimator holds up. A paired Student-t on 24 equal-size slot-cluster means with df = 23 is the Ibragimov–Mueller construction. With balanced clusters and a pure mean contrast, CR1 and CR2/Bell–McCaffrey coincide with it, so a reviewer who asks for CR2 gets the same interval ([Ibragimov & Mueller 2010](https://doi.org/10.1198/jbes.2009.08046); [Imbens & Kolesár 2016](https://doi.org/10.1162/REST_a_00552)).

Against LLM-eval practice the design is far ahead:
- Anthropic's own error-bar guidance uses z critical values and never discusses few clusters or multiplicity ([Miller 2024](https://arxiv.org/html/2411.00640v1)).
- Holm over a confirmatory family plus max-T simultaneous intervals is rare in the field ([ICLR 2026 blogpost](https://iclr-blogposts.github.io/2026/blog/2026/why-ai-evaluations-need-error-bars/)).

Current econometric guidance still asks for corroboration at G ≈ 24, because "no method yields reliable inferences in every case" ([MacKinnon 2026](https://arxiv.org/abs/2604.02000)). Four secondary choices fall short of that literature.

**The corroborating interval is the wrong one.** The registered secondary is a slot-cluster percentile bootstrap. At this size it is expected to be *narrower* than the t interval, not more conservative ([Hesterberg](https://arxiv.org/abs/1411.5279); [Bowyer et al.](https://arxiv.org/html/2503.01747v3)). Presenting it as confirmation of the t is therefore misleading. The right second procedure is an exact sign-flip randomization test over all 2²⁴ (about 16.8M) sign patterns of the cluster-level differences. For a mean, that is what the wild cluster bootstrap with Rademacher weights reduces to, and it is valid under symmetry with few clusters ([Canay, Romano & Shaikh 2017](https://doi.org/10.3982/ECTA13081)).

The rank intervals share the weakness. Naive bootstrap ranks are unreliable near ties. Rank confidence sets projected from the max-T simultaneous intervals the code already computes are the rigorous version ([Mogstad et al. 2024](https://doi.org/10.1093/restud/rdad006)). There is also a small anti-conservative tilt to fix: the max-T bootstrap sets replicates with zero SE to t* = 0, which slightly lowers the critical value.

**The TOST leg of V2 cannot succeed with v1-like variance.** At +45 ms the v1 Opus−Haiku gap was +0.150 with interval [−0.069, +0.394] on 15 tasks, a half-width of about 0.23. On my calculation, a 90% interval at that variance has a half-width of about 0.19. That is nearly twice the ±0.10 margin, so "equivalent" cannot be declared even at a true gap of zero. TOST sits outside the Holm family, so no confirmatory verdict depends on it. The pre-registration should still state its near-zero power, or widen the margin on substantive grounds, before the tag ([Lakens 2017](https://doi.org/10.1177/1948550617697177)).

V2 has two further loose ends:
- The power table assumes 15 feasible clusters, but there is no rule for what happens if, say, only 8 remain.
- The re-solved +45 ms oracles get no validation-seed acceptance check, so V2 can include tasks whose shifted reference fails its own pass rule.

**The estimand and the floor are unstated.** The 24 slots are a designed 3 × 2 × 4 factorial, not a random sample. Slot clustering therefore targets "new slot-like configurations", while slot fixed effects target "these 24 configurations". Under the design-based view the claim should pick one ([Abadie et al.](https://arxiv.org/abs/1710.02926)). Slot-clustered as the primary is the conservative choice; say so.

Scores have point masses at 0 and 1. A model at the floor in most slots collapses the cluster variance, which is exactly where Bowyer et al. show CLT-type intervals fail. Pre-specify exact sign-flip p-values for those comparisons. A coverage simulation from a zero-one-inflated beta with slot effects, run beside the main run, would show empirically which of the three procedures to trust on this data.

**Power is honest but coarse, and the confirmatory family is weaker as evidence than it looks.** The registered MDEs are **0.150–0.253** at α = 0.0125. Against the effects seen, V3–V5 have power near 1, and the pre-registration concedes that V5 is "a sanity anchor, not new evidence". V3 and V4 are also near-certain rejections, given v1 Opus at 0.89–0.91 against baselines at 0.486–0.524. A sceptical reader will see three of four confirmatory tests as foregone, leaving V2 as the only informative one. That is defensible if the paper frames V2 and the secondary model comparisons as the scientific content. It also argues for raising the cluster count, which the next table quantifies using the pre-registration's own MDE formula (my calculation, V5 σ_d = 0.385).

| Design | Tasks | Clusters | MDE at ρ = 0.05 | ρ = 0.25 | ρ = 0.5 |
|---|---|---|---|---|---|
| Current: 24 cells × 4 replicates | 96 | 24 | 0.150 | 0.185 | 0.222 |
| 48 cells × 2 replicates | 96 | 48 | 0.139 | 0.151 | 0.166 |
| 48 cells × 4 replicates | 192 | 48 | 0.103 | 0.127 | 0.151 |

At the same API spend, 48 cells × 2 replicates cuts the MDE by **18–25%** at plausible ICCs. It also crosses the ~50-cluster comfort zone and weakens the sibling-copy reference (one sibling instead of three). Doubling to 192 tasks cuts the MDE by about a third but doubles the model-run bill.

## The process record beats most ML papers but currently states falsehoods

**Pre-registration integrity is strong in design and weak in execution of the written record.** The good parts exceed most ML practice:
- a "seen before registration" ledger listing the v1 numbers, the v2 baseline table and the δ = 0.10 observation ("seen and not used");
- a Deviations table;
- pilot logs kept apart from the scored logs;
- task and trace hashes;
- baselines committed before any model run.

Registered Reports practice permits exactly this kind of feasibility pilot, if it is "clearly distinguished from data obtained for the pre-registered experiment(s)" ([Nature Human Behaviour RR guidelines](https://media.nature.com/original/nature-cms/uploads/ckeditor/attachments/4127/RegisteredReportsGuidelines_NatureHumanBehaviour.pdf)). COS permits changes "up to the point of data analysis" if the original is preserved and the changes are specified with reasons ([COS](https://www.cos.io/blog/preregistration-plan-not-prison)).

The V3/V4 arms were named after the v2 baseline table was seen. They are the strongest non-reference baselines in each information condition, which makes the LLM-beats-baseline prediction harder, so that selection is conservative. Say so explicitly.

**The record must be corrected.** The pre-registration's first line says no LLM has run on v2. §9 on PR #4 says no open-weight model has run. Logs of gpt-oss-20b, gpt-oss-120b and Qwen in both modes, from 08:24–08:25 UTC, contradict both. An unrecorded pilot found by a reader of a public repository is the single most damaging process finding available, and it currently exists.

The timeline itself is clean:
- The Claude pilot ran at 07:52–07:54 UTC.
- The larger open-weight option was raised before that pilot launched and approved by the owner after it.
- DeepSeek was committed at 08:21 UTC, three minutes before any open-weight v2 output.
- Every flag reached the server except the Anthropic temperature, and the pilot produced 0 errors.

Each of these belongs in a Deviations row with UTC times. Four other items need rows too:
- the 2 pilot tasks are in the scored set and in the 24-task variant subset;
- the serving fix `8fde505` landed at 08:26 UTC, after the open-weight pilot;
- the Claude logs record `temperature=1.0` although Inspect sent none (the API default of 1.0 applied);
- the Holm family in PR #4's Deviations row is "14 to 20", not "15 to 21", because the code excludes the H5 pair, contrary to §6.1's "all model pairs".

**DeepSeek's addition is defensible, but it needs its own pilot and a stated scope.** V3–V5 use only Opus, Haiku and baselines, so adding a seventh model cannot move a confirmatory verdict. It does widen every secondary max-T interval and the pairwise Holm family. The pre-registration's §10 makes a flag-check pilot a condition for every model, and DeepSeek has none. The comment claiming that "`--reasoning-effort high`… maps to effort 50" has no source in the repo.

DeepSeek is also the only evaluated model released after the repo went public. The HF card was updated 14 Dec 2026, with no stated data cutoff ([HF](https://hf.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)). Disclose this, and run a cheap behavioural probe: ask it to complete the canary or recall a v1 oracle. The Claude snapshots have a June 2026 cutoff and pinned IDs, so their contamination is essentially ruled out ([Claude models overview](https://platform.claude.com/docs/en/about-claude/models/overview)).

**Timestamps are self-asserted.** A git tag can be deleted and re-pointed, and author dates are free text. 2026 pre-registered ML papers anchor externally through OSF DOIs, Zenodo or OpenTimestamps ([arXiv 2611.00643](https://arxiv.org/pdf/2611.00643)). Deposit the tagged commit SHA and the sha256 of the pre-registration, `tasks.jsonl` and `models_v2.txt` on OSF or Zenodo after tagging and before the first scored sample.

**The AI-agent-built pipeline is the process risk reviewers have not yet named, and they will.** Claude-family subagents implemented and reviewed the simulator, the oracle, the grader and the analysis. Model errors grow more similar as capability rises, so N Claude reviews are worth far less than N independent ones ([Goel et al.](https://arxiv.org/abs/2502.04313)). Audits of AI-scientist systems found post-hoc selection, undocumented data changes and metric misuse ([Luo et al.](https://arxiv.org/abs/2509.08713)). CapacityBench guards against the first two through pre-registration and hashes. Nothing yet guards against a shared misreading of the thesis that passes every test the implementer wrote.

The countermeasure that matters is independence:
- re-implement the grader and `p95`, and ideally the simulator core, from thesis A5/A6, by a human or a non-Claude model;
- differential-test the re-implementation on every task and baseline config;
- record human line-by-line review of the scoring-critical modules by name and SHA;
- add model-independent property tests: monotonicity, permutation invariance and closed-form M/D/c cases.

Disclosure is now a rule as well as good practice:
- ICLR 2027 *requires* disclosure when an LLM implemented methods or interpreted results, and treats LLM-produced falsehoods as grounds for desk rejection ([ICLR 2027 AI policy](https://iclr.cc/Conferences/2027/AIPolicyForAuthors)).
- NeurIPS 2026 requires documentation of "important, original, or non-standard" agent use ([NeurIPS 2026 handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)).
- ICML's policy lists hallucinated references as grounds for desk rejection ([ICML LLM policy](https://icml.cc/Conferences/2026/LLM-Policy)).

The paper must also disclose a conflict: Anthropic-built tooling designed the prompts and harness for a benchmark on which Anthropic models are expected to lead. The prompt variants and the open-weight models mitigate this; cross-provider closed models would address it directly.

## Eleven fixes before the tag, ten beside the run, realism in v3

The order of operations is fixed by what a change touches. Anything that alters a frozen file (task set, models, flags, prompts, analysis code, pre-registration text) goes before `frozen-v2`. After that tag, the external timestamp, then the scored run. Work that only adds outside files runs in parallel. Ranks combine reviewer likelihood and severity; they are judgements built from the cited evidence, not measured rejection rates.

### Must land before `frozen-v2`

| Rank | Fix | Why it blocks | Cost |
|---|---|---|---|
| 1 | Set Opus and Haiku to effort `medium`, keep Sonnet at `high`, correct the comment, add a Deviations row, and confirm with a 1-task check that medium reaches the API and Haiku's tokens fall to the v1 range | Confounds V2 and V5; a false statement in a frozen file (verified 2026-12-23) | Hours |
| 2 | Make the record true: rewrite the header line and §9; add Deviations rows for the open-weight pilot, the pilot tasks in the scored set, the DeepSeek decision provenance with UTC times, the `8fde505` timing, the temperature log mismatch and the "14 to 20" Holm count; reconcile §6.1 with the code | An unrecorded pilot in a public repo is the most damaging process finding | Hours |
| 3 | Fix the Qwen flags (0.7/0.8/top_k 20, or a declared change) and name it `Qwen3-30B-A3B-Instruct-2507-FP8 (non-thinking)` everywhere | Misdescribes a model in a frozen file | An hour |
| 4 | Pilot DeepSeek (2 tasks × 1 epoch × 2 modes), verify or delete the effort-50 claim, fix the README/code context mismatch, and pilot any added cross-provider model the same way | The §10 condition is unmet | Small spend |
| 5 | Equalise open-weight budgets (all at 65,536 context and 16,000 tokens), put `modal_serving/*.py` under rule 10, and write a serving-config table (vLLM version, GPU, TP, quantisation, template hash, parsers) | Budget confound in DeepSeek's favour; post-tag drift | Hours plus a re-serve |
| 6 | Close the run forks: `v2_report` refuses a second success log per (model, mode) unless allow-listed; mode-filtered re-runs keep every superseded log; an infrastructure-versus-model error rule with an error-rate cap; a minimum-coverage rule; an assertion of 96 tasks in 24 clusters; a rule for a missing V2 input | Re-run-until-satisfied is currently possible and invisible | A day |
| 7 | Replace the percentile bootstrap as the corroborating procedure with an exact sign-flip test; derive rank sets from max-T; fix the t* = 0 tilt; state the estimand, the floor/ceiling rule, TOST power, a V2 minimum-cluster rule, a validation-seed check for the +45 ms oracles, and which weak-oracle verdict headlines | The methods literature says the current secondary misleads at G = 24 | A day |
| 8 | Register the missing commands: prompt-variant τ (ordering rule, ties), the `robust_regrade` invocation, and a dated `--prices` sheet for dollars and cost-of-pass | "Every number comes from a registered command" is the paper's claim | Hours |
| 9 | Decide the owner's two open questions (cross-provider models; 48 cells) | Both change frozen files and cannot be added honestly later | Decision |
| 10 | Put a canary into `tasks.jsonl` itself, adding the BIG-bench GUID that filters look for, and say it is a filter request, not a guarantee | Changes the hashed file; cheap only now | An hour |
| 11 | After tagging, deposit the SHA and hashes on OSF or Zenodo before the first scored sample | Converts a self-asserted timestamp into a third-party one | An hour |

One further pre-tag item is strongly recommended if ICML stays a target: a **pre-registered robust score**, the mean over a family of service models (+0, +45 and +90 ms; alternative routing), with Kendall τ between the nominal and robust rankings. V2 tests one perturbation of one gap. A robust score makes the headline itself independent of a single latency model. It is CPU-only analysis code, so it costs a day before the tag and is impossible to add honestly after.

**On the two open questions, the evidence favours yes to both if the team can absorb about a week.**

Adding one OpenAI and one Google frontier model as secondary models answers four things:
- the single-provider objection;
- the SimuHome-style "outdated roster" review;
- the Anthropic-tooling conflict;
- the ≥9 models that a later rank-agreement study needs.

It must be piloted before the tag and kept out of V3–V5.

Expanding to 48 cells is worth it only if the new axis breaks the degeneracies, for example prices that make the T4 competitive and peaks that make the container cap bind. Re-check `max_containers`, the T4 share and the constant and sibling references before tagging. Built as 48 × 2, it keeps API spend flat and gives the MDE gain shown above. It also takes the pilot tasks out of the scored set. The cost: the task file, oracle verification, baseline table, power table and "seen before registration" ledger must all be regenerated and re-reviewed. If that cannot finish inside the workshop timeline, keep 24 cells and move the diversification to v3.

### Can run alongside the scored run

These touch no frozen file. If one finds a bug in a frozen file, that becomes a Deviations row and a new tag under AGENTS.md rule 10.

| Rank | Work | Purpose |
|---|---|---|
| 1 | Independent re-implementation of the grader and `p95` (and the simulator core if possible) by a human or a non-Claude model, differential-tested bit-for-bit on all tasks and baseline configs | Breaks the correlated-reviewer chain |
| 2 | Human line-by-line review of `sim.py`, `grade.py`, `sim.p95`, the oracle lower bound and `v2_report`'s cluster-t and Holm, recorded by name and SHA; hand recomputation of one model mean, one cluster interval and one Holm adjustment from raw logs | ICLR-style "verified by N authors" evidence |
| 3 | Model-independent property and metamorphic tests: monotonicity in containers and price, tiebreak-permutation invariance, oracle ≤ every passing baseline, closed-form M/D/c cases | Catches shared misreadings |
| 4 | Coverage simulation (zero-one-inflated beta with slot effects) for t(23), sign-flip and bootstrap; variance decomposition into slot, replicate and epoch | Justifies the procedure and K = 3 |
| 5 | Exploratory rows: SMAC3 at 8 probes; score-versus-budget curves; a spec-sampled exhaustive ceiling; V3 at δ = 0.10; a held-out feasibility report; oracle-seed sensitivity with 10–20 seeds | Pre-empts the "crippled searcher" and "ceiling" questions |
| 6 | Release package: LICENSE, CI, Croissant with RAI fields, datasheet, logs as an encrypted or gated archive in HAL style ([HAL](https://hal.cs.princeton.edu/)) | Desk-rejection items at E&D |
| 7 | AI-use disclosure, the conflict-of-interest statement, and a human check of every citation against its source | Required at ICLR 2027; desk-reject risk at ICML |
| 8 | DeepSeek contamination probe; run all models within a few days, logging response model IDs and request IDs; note the 5.5 models' legacy status | Reproducibility record |
| 9 | Two-annotator failure taxonomy on about 120 transcripts with Cohen's κ | Earlier rank 11 |
| 10 | Protocol and pilot for a small expert anchor (3–5 practitioners × 8–12 tasks) | Earlier rank 12; differentiator, not requirement |

### Deferred to v3

v3 carries the work that converts CapacityBench from a formal-problem benchmark into a grounded one:
- **Real-Modal validation:** fix the `embed-small` latency definition; a CPU-sleep dynamics sweep; about 150 (config, trace) pairs with repeats; an agent-answer rank-agreement study on ≥10 models.
- **Real arrival traces:** Azure Functions windows fitted to empirical CVs, partitioned by function ID across seed pools.
- **A sandboxed code-enabled condition,** with a hidden-semantics tier if code saturates it.
- **Diversified prices and profiles,** if the 48-cell expansion does not do it.
- **A reasoning-effort sweep.**
- **The full expert baseline.**
- **A second scaffold.**
- **A private seed split** with the prompt-facing fields split from the oracle fields.

The earlier audit priced the validation package at roughly $150–800 of Modal credit. Without it, a NeurIPS E&D submission is a coin flip at best. With it, the paper sits above the peer bar on every axis in the comparison table.

## Conclusion

The biggest change since the earlier audit is that the risk has moved. It used to sit in the statistics and baselines, and those are now among the strongest in the peer set. It now sits in two places. One is the generation settings, where three stated rationales in `models_v2.txt` turned out to be false on contact with vendor documentation and model cards. The other is the narrative record, where the pre-registration describes a world before the pilot. Both are cheap to fix and expensive to leave. A reviewer who finds the effort mismatch or the unrecorded open-weight pilot stops trusting the "every number is pre-registered" claim, which is the paper's real differentiator. The pilot did its job by surfacing the effort problem through token counts. The lesson is to treat every "this equals v1's default" comment as a claim needing a primary source.

"Zero holes" is not an achievable standard for v2, and claiming it would invite the attack. The honest and stronger position is a workshop paper that is pre-registered, slot-clustered, information-matched and independently re-implemented, with the realism gap stated as its boundary. For ICML 2027, the deciding question is not more tasks. It is whether a code-enabled condition and some sim-vs-real evidence can exist by 22 January. If they cannot, ICML is a long shot, and the effort is better spent making v2 airtight and v3 decisive for NeurIPS E&D.
