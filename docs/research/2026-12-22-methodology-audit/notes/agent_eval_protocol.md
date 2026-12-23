# Audit of CapacityBench v2's agent-evaluation protocol against the 2025–2026 norms for agent benchmarks

Scope: the agent side of the protocol only:
- which models, and with what generation settings;
- the prompt and scaffold, and whether a code tool is allowed;
- sampling and variance;
- contamination;
- reproducibility and cost reporting;
- failure analysis;
- headroom;
- what reviewers actually write.

The simulator, oracle, search baselines and venue logistics are covered in other notes. This file builds on `research_notes/CapacityBench publication viability/experimental_design_and_rigor.md` and `infra_agent_benchmarks.md` and does not repeat them.

Local facts come from the following files, all in ``:
- `docs/thesis.md` (A4, A5, A9);
- `capacitybench/prompts.py` and `capacitybench/inspect_task.py`;
- `models.txt` and `models_extra.txt`;
- `.superpowers/plans/v2-workshop.md`;
- `data/v2/tasks.jsonl`.

The OpenReview review excerpts come from the public `api2.openreview.net/notes/search` endpoint, fetched on 2026-12-22. They are a convenience sample of about 25 reviews, not a systematic survey.

## Q1. Model coverage: is 6 models enough, and are reasoning effort and thinking budget controlled?

### Takeaway
Six models is at the low end of the normal range but defensible. The real holes are elsewhere:
- **Every closed model comes from one provider.** Opus, Sonnet and Haiku are all Anthropic, and the pre-registered H5 pair is Anthropic vs. Anthropic.
- **The open-weight models are mid-size models from 2025:** gpt-oss-20b and gpt-oss-120b, and Qwen3-30B-A3B.
- **Reasoning effort is uncontrolled.** Provider defaults applied, and Opus used about 115k reasoning tokens in `loadtest`.

A reviewer will read "Opus > Haiku" as partly "more thinking tokens > fewer", and "Claude > open-weight" as "Claude vs. small 2025 open models". Accepted 2025–2026 papers cover 3–4 providers and either sweep reasoning effort or pin it explicitly.

### Cited Findings
**How many models, and from how many providers, comparable papers evaluate**

| Paper | Venue | Models | Providers and kinds | Reasoning settings |
|---|---|---|---|---|
| HAL | — | 9 models, 21,730 rollouts, about $40k | 4 providers: OpenAI (o3, GPT-4.1, GPT-5, o4-mini), Anthropic (Claude 3.7 Sonnet, Opus 4.1), DeepSeek (V3, R1), Google (Gemini 2.0 Flash) — [HAL, arXiv 2510.11977](https://arxiv.org/abs/2510.11977) | Varied for 4 models: none vs. high for the Claude models, low vs. high for o4-mini. "Higher reasoning effort does not improve accuracy" in 21 of 36 model–agent–benchmark combinations. Anthropic's "high" is LiteLLM's default of 4,096 thinking tokens; OpenAI does not disclose its budgets — [HAL HTML](https://arxiv.org/html/2510.11977) |
| ConstraintBench (the closest methodological analog: direct decisions graded against a solver optimum) | — | 6 models | 3 providers: GPT-5.2-pro, GPT-5.2, Claude Opus 4.6, Claude Opus 4.5, o4-mini, Gemini 3 Pro Preview | Pinned: OpenAI "reasoning_effort=high, 55K tokens"; Anthropic "Extended thinking enabled, same budget"; Gemini "Default reasoning" — [ConstraintBench, arXiv 2602.22465v2](https://arxiv.org/html/2602.22465v2) |
| TheAgentCompany | NeurIPS 2025 | 12 LLM backbones, all in OpenHands | Closed (Claude, GPT-4o, Gemini, Amazon Nova) and open (Llama, Qwen) — [arXiv 2412.14161v3](https://arxiv.org/html/2412.14161v3); [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/121705) | — |
| Claw-Eval | NeurIPS 2026 E&D poster | 14 frontier models | — | — |
| AM-Bench | NeurIPS 2026 E&D poster | 10 frontier models | — | — |
| FinMTM | NeurIPS 2026 E&D poster | 22 VLMs (6 proprietary, 16 open, per a reviewer) | — | — |
| General Agent Evaluation | NeurIPS 2026 E&D poster | 5 backbones (3 closed, 2 open-weight) × 5 agent architectures × 6 benchmarks | — | — |

The four NeurIPS 2026 E&D rows are all from [OpenReview search](https://api2.openreview.net/notes/search?term=agent%20benchmark%20frontier%20open-weight%20models%20evaluated&limit=25).

**What reviewers wrote about model coverage**
- **AM-Bench:** "prefer including more representative open-source models, such as GLM or other recent open-weight LLMs."
- **Claw-Eval:** "valuable to run the benchmark with models that have been recently released."
- **Agentick:** criticised for using "economical frontier variants (e.g. GPT-5 mini, Flash Lite, Haiku)" rather than flagship models.
- **SIRI-Bench** (ICLR 2026, withdrawn): "you only tested Doubao-1.6 with different thinking efforts". The reviewer asked whether the claim holds for other models and budgets.

All four are from [OpenReview search](https://api2.openreview.net/notes/search?term=agent%20benchmark%20frontier%20open-weight%20models%20evaluated&limit=25).
- **CEO-Bench** (NeurIPS 2026 E&D poster, rating 4): the comparison "fails to account for factors such as inference intensity settings and token budgets", and "token budgets and inference settings differ across models, so the capability gap isn't measured fairly." — [OpenReview search](https://api2.openreview.net/notes/search?term=agents%20cost%20efficiency%20benchmark%20prompt%20sensitivity&limit=15); [forum GtZU4mP4EI](https://openreview.net/forum?id=GtZU4mP4EI)

**Reasoning length can hurt as well as help**
- "Inverse Scaling in Test-Time Compute" (TMLR; ICLR 2026 poster page) builds tasks where longer reasoning lowers accuracy. It names five failure modes. Two are that Claude models become more distractible and that o-series models overfit to the problem framing. — [arXiv 2507.14417](https://arxiv.org/abs/2507.14417); [ICLR 2026 page](https://iclr.cc/virtual/2026/poster/10014059)

**CapacityBench facts**
- `models.txt` says: "Generation settings: provider defaults (temperature not set)". The flags are only `--max-tokens 16000` for the Claude models and `--max-tokens 8192` for the open-weight models. — `models.txt`
- Thesis A5 promised that the list "with each model's generation settings (temperature, maximum output tokens, reasoning effort), is written to `models.txt` before the freeze". A9 then discloses that "`models.txt` sets no temperature or reasoning effort, so provider defaults applied. Opus used about 115k reasoning tokens in `loadtest`." — `docs/thesis.md`
- The v2 plan freezes the same 6 models with "the same generation flags as `models.txt` and `models_extra.txt`". — `.superpowers/plans/v2-workshop.md`
- The v1 anomaly: gpt-oss-20b beat gpt-oss-120b in both modes (`oneshot` +0.073, Holm 0.010). The thesis calls this specific to "our serving setup (vLLM 0.34.0, the openai tool-call parser, 8,192 max tokens)". — `docs/thesis.md` A9

### Inferences
- **The count is fine; the mix is not.** Six models is the same as ConstraintBench and close to HAL (9). The single closed provider is the problem: the paper cannot separate "frontier models" from "Anthropic models".
- **Minimum fix:** add the current OpenAI and Google flagships (one large and one small each). Replace or add one current frontier-scale open-weight model (DeepSeek, Qwen-large, Kimi or GLM class), so the open-weight tier is not just mid-size models from 2025. That makes 8–10 models from 4–5 providers.
- **Reasoning effort is the biggest confound in the headline comparison.**
  - Pin it explicitly per model and write it into `models_v2.txt`: Anthropic thinking budget, OpenAI `reasoning_effort`, and gpt-oss's native low/medium/high. Today that file just says "defaults".
  - Run a small effort sweep on 2 models over at least 24 tasks: for example Sonnet with no/medium/high thinking, and gpt-oss-120b with low/high.
  - Report score against reasoning tokens. HAL's "more effort often does not help" result makes this an interesting finding either way, not just a robustness check.
- **The gpt-oss-120b < 20b result looks like a harness problem until shown otherwise.** gpt-oss defaults to a reasoning-effort level, its tool calling depends on the parser, and 8,192 max tokens is tight for a reasoning model. A reviewer will suspect a serving bug. Re-run gpt-oss-120b on a subset through a second serving path, or with explicit effort and more tokens. Otherwise drop the "bigger is not better" observation.
- **H5 is Anthropic vs. Anthropic.** The pre-registered separation test therefore cannot show cross-provider discrimination. For v2, either add a cross-provider pair to the pre-registration, or make the confirmatory test a ranking-stability statistic across all models.

### Gaps
- I could not verify which OpenAI, Google and open-weight model versions are current on 2026-12-22, so no specific names are recommended.
- I did not check whether Inspect's Anthropic provider turns extended thinking on by default for Claude 5.5. The 115k reasoning tokens suggest thinking was on. Whether that was adaptive thinking or a fixed budget is unknown, and must be found from the logs.

## Q2. Prompt and scaffold sensitivity, including a Python tool: what is expected, and would it change conclusions?

### Takeaway
CapacityBench v2 uses one prompt, one scaffold (Inspect `react`) and no code tool. It also knowingly reuses a `oneshot` prompt with a documented contradiction, because `prompts.py` is frozen.

The 2025–2026 literature and reviews treat a single template as a stated weakness: rankings flip under semantics-preserving rewording. Reviewers explicitly ask for "different agent frameworks, prompting strategies". A `loadtest+python` ablation was promised in thesis A4 and then dropped from the v2 plan. It is the single most predictable reviewer request, because the v2 plan itself adds a queueing calculator and search baselines that show the task can be solved with code.

### Cited Findings
**Prompt sensitivity is real and changes rankings**
- **ReliableEval** (2025) argues for evaluating over the space of meaning-preserving prompt perturbations. "Even top-performing models like GPT-4o and Claude-3.7-Sonnet exhibit substantial prompt sensitivity." — [arXiv 2505.22169](https://arxiv.org/abs/2505.22169)
- **Brittlebench** (NeurIPS 2026 page): semantics-preserving input perturbations can account for up to half of a model's performance variance. — [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/loc/sydney/poster/139284) (venue and date as shown on that page, not checked further)
- **Structured prompting study** (2025): without it, HELM underestimates performance by about 4% on average, and leaderboard rankings flip on 3 of 7 benchmarks. — [arXiv 2511.20836](https://arxiv.org/abs/2511.20836)
- **The opposing view** (Hua et al., EMNLP 2025): much of the measured sensitivity is an artifact of rigid answer matching or log-likelihood scoring. — [arXiv 2509.01790](https://arxiv.org/abs/2509.01790). CapacityBench uses structured JSON graded by a simulator, so this escape route only partly applies. Format failures already score 0: gpt-oss-120b had 24 of 72 `oneshot` answers invalid (`docs/thesis.md` A9).

**What reviewers wrote about prompts and scaffolds**
- **MCPHallu** (NeurIPS 2026 E&D poster, rating 5) asked for "a more detailed analysis of performance under different agent frameworks, prompting strategies, or planning algorithms" and "a more extensive sensitivity analysis of scoring weights and evaluation design choices." — [OpenReview search](https://api2.openreview.net/notes/search?term=benchmark%20LLM%20agents%20optimization%20simulator&limit=15)
- **PokeAgent Challenge** (NeurIPS 2026 E&D poster): LLM agents use particular harnesses "that may not represent the best approach", so the conclusion could change with stronger harnesses. — [forum j6gW9gBis0](https://openreview.net/forum?id=j6gW9gBis0)
- **MMA-SafetyBench** (NeurIPS 2026 E&D poster): "The evaluation prompts may bias the results."
- **Adaptive In-conversation Team Building** (ICLR 2025, rejected): "high variance on the final performance due to the prompt sensitivity of LLMs … The reproducibility of the results will also be questionable."

  Both are from [OpenReview search](https://api2.openreview.net/notes/search?term=agents%20cost%20efficiency%20benchmark%20prompt%20sensitivity&limit=15).
- **"Evaluating and Explaining Prompt Sensitivity"** (ICLR 2026, rejected): "Its significance is limited without testing paraphrases". In other words, template edits alone are not seen as enough. — same source

**Scaffold effects are large; HAL measures them as first-class**
- **Task-specific vs. generalist scaffold:** CORE-Agent beat a generalist smolagents scaffold on 9 of 12 CORE-Bench Hard runs and 11 of 12 SWE-bench Verified Mini comparisons. The generalist was cheaper in 20 of 24 comparisons.
- **Cost, Online Mind2Web:** about 9× cost difference (SeeAct + GPT-5 Medium at $171 vs. BrowserUse + Sonnet 4 at $1,577) for about 2 points of accuracy.
- **Conflicting instructions:** HAL found that conflicting instructions in AssistantBench, such as "not guess" vs. "answer with a false flag", lowered accuracy. It recommends that developers "check for conflicting instructions".

  All three points: [HAL HTML](https://arxiv.org/html/2510.11977)
- **ABC checklist item R.6:** a paper must state whether it evaluates the model or the model plus scaffold. — [ABC, arXiv 2507.02825](https://arxiv.org/abs/2507.02825)

**Is it acceptable to withhold code or solver access?**
- **ConstraintBench** justifies direct solving without a solver as testing "whether models have internalized constraint reasoning patterns". It concedes that "the direct-solution framing is arguably not the most practical deployment mode for OR", and limits its practical relevance to settings where "solver access is unavailable" or where answers are needed at low latency. — [arXiv 2602.22465v2](https://arxiv.org/html/2602.22465v2)
- **InferenceBench** (2026): agents beat default vLLM by 4.05× but fall below a simple hyperparameter search (11.53×), and "test only a few distinct configurations". — [arXiv 2607.20468](https://arxiv.org/abs/2607.20468) (from the earlier notes)

**CapacityBench facts**
- **Scaffold:** `react(tools=[load_test()] if loadtest else [], submit=AgentSubmit(answer_only=True, keep_in_messages=True))`, with `message_limit` 30 in `loadtest` and 6 in `oneshot`. There is no custom system prompt, so Inspect's `react` default system prompt applies. — `capacitybench/inspect_task.py`
- **The `oneshot` prompt contradicts itself.** The `oneshot` prompt says "There are no tools. Answer from the description alone." (`capacitybench/prompts.py`), while the submit tool and `react`'s default system prompt say tools exist. The effects:
  - gpt-oss-20b answered in plain text first in 55 of 72 `oneshot` samples, and `react` then nudged it, giving it a second turn;
  - 1 sample never submitted. — `docs/thesis.md` A9 disclosures
- **The Python condition was planned, then dropped.** Thesis A4: "A stretch ablation (`loadtest+python`) measures how much code execution changes scores … Without Docker, this stays a stated limitation." The v2 plan adds no prompt variants, no scaffold variants and no Python condition. It freezes `prompts.py` and `inspect_task.py` unchanged. — `.superpowers/plans/v2-workshop.md` Global Constraints
- **v1 already mixed prompt code with sampling.** The free-form probe's second sample used different prompt code, and Opus moved from 4/6 to 6/6 passes. The thesis says this "mixes prompt wording with sampling variation". — `docs/thesis.md` A9

### Inferences
- **The contradictory `oneshot` prompt is a self-inflicted hole that reviewers can see.** HAL names conflicting instructions as a known benchmark defect, and A9 documents its effect on gpt-oss-20b. Freezing it into v2 to keep v1 reproducible confuses two artifacts.
  - **Fix:** add `render_v2` / a `prompts_v2.py` and a v2 Inspect task with a coherent system prompt ("you have exactly one tool, submit"; in `loadtest`, two). Leave v1's files untouched. The `frozen-v1` guard still holds, because v1 is still graded with v1 prompts.
  - Report v1 vs. v2 prompt on the 24 v1 tasks as a free prompt-sensitivity data point.
- **Prompt sensitivity, minimum credible version:**
  - 3 prompt variants: the current verbose spec, a paraphrase, and a reordered version with the semantics block first. Run them on a stratified 24–32 task subset × all models × `oneshot`, 1–3 epochs.
  - Report the variance in score attributable to the prompt against the variance attributable to the model.
  - Report Kendall's τ of the model ranking across variants. If the ranking is stable, that is a strength to headline.
- **Scaffold sensitivity, minimum credible version:** compare `react` with a "plan-then-act" or "think tool" variant on one strong and one weak model. A full scaffold matrix is not needed. ABC R.6 only requires stating that the unit is model plus `react`.
- **The Python ablation is the one to run.** It decides the construct, as A4 already admits.
  - **Prediction.** The prompt specifies the simulator exactly, and the grid is small: 3 GPUs × 4 × 4 × 4 × 3 × 3 × 3 = 5,184 raw combinations, fewer once invalid ones are removed. So a strong model with Python could write a discrete-event simulator, simulate its own Poisson traces and grid-search them, probably approaching the oracle. That would show that "planning from an exact spec" is solved with code, and that the benchmark measures tool-less quantitative judgment or budgeted experimentation.
  - **Why reviewers will expect it.** InferenceBench, ADRS and the v2 plan's own analytic-planner and search baselines all invite "why not just give the agent code?" Without the ablation, reviewers will say the benchmark measures a handicap the authors imposed. The thesis says so itself (A4 "Evaluation" box).
  - **Cost.** Inspect sandbox with Docker; 2–3 models × 24–32 tasks × 1–3 epochs.
  - **Construct reframe if Python saturates it:** add a "hidden-semantics" `loadtest` mode. The prompt withholds the autoscaler and batching rules, so only load tests reveal them. Code then cannot shortcut the task, because there is no spec to reimplement. That matches A4's "real engineers do not have the exact system model".
- **A load-test budget sweep is the other cheap, expected ablation.** Reviewers will ask "why 8?". Budgets of k = 0, 2, 8, 32 on 1–2 models give a sample-efficiency curve, and line up with the budget-matched search baselines already in v2.

### Gaps
- I found no 2025–2026 agent-benchmark paper with a with-code vs. without-code ablation on an optimization or configuration task. ConstraintBench argues the no-solver framing; it does not ablate it. The closest is OptimAI's code-critic ablation ([arXiv 2504.16918](https://arxiv.org/abs/2504.16918)), which removes execution feedback, not execution itself.
- I could not quantify how much prompt variation typically moves scores in structured-output, simulator-graded agent tasks; the published numbers are for QA and multiple-choice.

## Q3. Sampling: temperature, epochs, pass@k vs. mean, and per-sample variance

### Takeaway
Three epochs at provider-default temperature, with the epochs averaged within each task before a task-level bootstrap, matches or beats common practice. ConstraintBench used 1 trial at temperature 0 and conceded it had no variance estimates. Two weaknesses remain:
- **Temperature is not uniform across providers.** "Not set" means different defaults on Anthropic and on vLLM.
- **No consistency metric is reported,** neither pass^k nor within-task variance. For a production configuration decision that is made once, consistency is the relevant metric.

v2 also needs to handle the fact that its 96 tasks are 4 replicates of 24 slots.

### Cited Findings
- **τ-bench** (ICLR 2025 poster, [OpenReview roNSXZpUDN](https://openreview.net/forum?id=roNSXZpUDN)) defines pass^k, the chance that all k i.i.d. trials succeed, with an unbiased estimator C(c,k)/C(n,k). GPT-4o succeeded on fewer than 50% of tasks, with pass^8 below 25%. — [arXiv 2406.12045](https://arxiv.org/abs/2406.12045). A τ-bench reviewer asked for the estimator to be derived and explained. — [OpenReview search](https://api2.openreview.net/notes/search?term=benchmark%20LLM%20agents%20optimization%20simulator&limit=15)
- **ConstraintBench:** temperature 0, "Trials per task | 1", which "precludes variance estimates from sampling". Re-running 20 tasks gave identical outputs. — [arXiv 2602.22465v2](https://arxiv.org/html/2602.22465v2)
- **CEO-Bench** (NeurIPS 2026 E&D poster) was criticised for reporting the best of 3 runs: GPT-5.5 "went bankrupt in two of three trials but was presented by its high-value run". The reviewer asked for averages and success rates. — [forum GtZU4mP4EI](https://openreview.net/forum?id=GtZU4mP4EI)
- **Other reviewer complaints about variance:**
  - Skill-Inject: "multiple-run variance analysis was only performed on a small subset";
  - Web Agents Are Still Greedy (ICLR 2026, withdrawn, rating 2): "does not show multi-seed means and variance or statistical significance tests";
  - CyBiasBench: "no confidence intervals or significance tests in the main text";
  - PhysicianBench: asked for CIs on subgroup results;
  - LiveOption: "No significance testing where it is feasible."

  All from [OpenReview search 1](https://api2.openreview.net/notes/search?term=agents%20cost%20efficiency%20benchmark%20prompt%20sensitivity&limit=15) and [search 2](https://api2.openreview.net/notes/search?term=benchmark%20LLM%20agents%20optimization%20simulator&limit=15).
- **HAL** does not report the number of runs per task, the seeds or the temperature in the portion read. — [HAL HTML](https://arxiv.org/html/2510.11977)
- **CapacityBench facts:**
  - 3 epochs; CIs are task-level bootstrap 95% intervals "with epochs averaged within each task first"; paired differences with Holm correction. — `docs/thesis.md` A9
  - v1 probe: "With one sample per task, a model's probe pass count moved by 2 of 6 between samples." — `docs/thesis.md` A9
  - v2 tasks are "4 replicates × the 24 v1 slot combinations". — `.superpowers/plans/v2-workshop.md`

### Inferences
- **Keep the mean as the headline** (not pass@k). Add three things:
  1. **pass^3**, the share of tasks where all 3 epochs pass, per model and mode. This is the production-relevant number: one bad deployment is a real outage. It costs nothing, because the logs already exist.
  2. **Within-task SD of score across epochs, and the share of tasks with mixed outcomes.** This separates "the model is inconsistent" from "the task is hard".
  3. **A variance decomposition** (task / epoch / prompt variant), if Q2's prompt variants are run.
- **Temperature: pin it or record it.** Either set temperature explicitly for non-reasoning paths (for example 1.0 everywhere, the Anthropic default), or record the effective temperature per provider, including vLLM's `generation_config` defaults for gpt-oss and Qwen. Some providers fix temperature when thinking is on; say so where that applies.
- **Clustering.** With 4 replicates per slot, a plain task-level bootstrap treats correlated tasks as independent and makes the CIs too narrow. Bootstrap clustered by slot (24 clusters), or at least report both. Miller (2024) gives the clustered-SE formula; see the earlier notes.
- **Power check before freezing.** Use the v1 effect sizes and v1 epoch variance to compute the minimum detectable difference at 96 tasks, for the Opus–Sonnet `loadtest` gap: +0.063, Holm 0.108 in v1. Pre-register it.

### Gaps
- I found no venue rule on the minimum number of epochs. "3 runs" is common (InfraBench uses 3 attempts per earlier notes; CEO-Bench uses 3 trials), but it is a convention.

## Q4. Contamination and memorisation

### Takeaway
The risk is low for the scored v2 run, because the tasks are procedurally generated with fresh seeds and agents have no web access. It grows for any future use of the public benchmark:
- the repository publishes task files, oracle configs, logs and full model transcripts with correct answers;
- the oracle structure is concentrated (in v1, `wait_ms` 0 in 22 of 24 tasks and `max_containers` 4 in 23 of 24);
- there is no canary string.

Standard 2025–2026 practice is a BIG-bench canary in every file, plus a private or regenerable held-out split.

### Cited Findings
- **Terminal-Bench** "includes the Big-Bench canary string in each file in its repository to aid in training corpus decontamination". It considered a private test set out of scope. — [arXiv 2601.11868](https://arxiv.org/pdf/2601.11868)
- **"How Can I Publish My LLM Benchmark"** (2025):
  - private benchmarks rely on "trust in a single organization" and still permit "test-set overfitting through repeated queries";
  - it proposes detecting contamination by checking for scores above a theoretical ceiling. — [arXiv 2505.18102](https://arxiv.org/html/2505.18102v4)
- **Memorisation of public benchmarks is measurable:** models name the buggy file from the issue text alone with up to 76% accuracy on SWE-bench, against up to 53% on repositories outside it. — [The SWE-Bench Illusion, arXiv 2506.12286](https://arxiv.org/abs/2506.12286) (NeurIPS 2025 page: [nips.cc](https://nips.cc/virtual/2025/137177))
- **Search-time contamination:** Claude Opus 4.6 found BrowseComp answers online in 9 of 1,266 problems, and in two cases used the canary string to decrypt the answer key. — [Anthropic](https://www.anthropic.com/research/eval-awareness-browsecomp). HAL's log analysis also found agents searching HuggingFace for the benchmark. — [arXiv 2510.11977](https://arxiv.org/abs/2510.11977)
- **Leaking scaffolds:** HAL excluded a τ-bench few-shot agent that leaked benchmark examples into its few-shot data. — [HAL HTML](https://arxiv.org/html/2510.11977)
- **CapacityBench facts:**
  - The raw logs ship with the repo (`logs/`, `logs-extra/`, `logs-pilot/`) — `docs/thesis.md` A9.
  - The repo is public.
  - A grep of `cb-v2` for "canary" finds only research notes, with no canary in task or data files (checked in this session).
  - Oracle knob concentration is disclosed in A9.

### Inferences
- **For the paper, the right argument is:** "Tasks are generated from fresh seeds at freeze time; the generator, not the instances, is the benchmark; agents have no network access; future users can regenerate unseen instances with a new `--seed`." That is stronger than most static benchmarks, and it should be said explicitly (ABC R.3).
- **Concrete fixes, all cheap:**
  - (a) Add the BIG-bench canary GUID to `data/v2/tasks.jsonl` metadata, `data/profiles.json`, the README and every released log directory.
  - (b) Hold back a private v2 seed set (for example 24 tasks from `--seed 2`) for re-testing future models, and publish only its sha256.
  - (c) Ship the logs as a gated HF dataset rather than raw in git.
  - (d) In the paper, report the score of a fixed "memorised default" config (the `constant` baseline v2 already adds). This bounds how much memorising the common oracle shape could buy.
- **What not to claim:** that procedural generation makes contamination impossible. The profiles, prices and grid are fixed, so a memorised "L4, batch 16–32, wait 0, min 1, max 4, scaledown 10" prior transfers across instances.

### Gaps
- I found no study of contamination specific to procedurally generated agent benchmarks.

## Q5. Reproducibility: version pinning, deprecation, open-weight replication, cost and token reporting, log release

### Takeaway
CapacityBench is better than typical on the grading side: a deterministic grader, hashed traces, byte-identical report regeneration, and logs released. It is below the 2025–2026 norm on the agent side:
- **No LLM token or dollar cost is reported per model and mode.** HAL and "AI Agents That Matter" treat this as required.
- **Generation settings are "defaults".**
- **Open-weight serving has one unexplained anomaly** (Q1).
- **No dated snapshot or deprecation plan is stated for the API models.**

### Cited Findings
- **HAL reports both dollars and tokens,** with accuracy-vs-cost and accuracy-vs-tokens Pareto frontiers.
  - Prices are fixed at a date (24 Sept 2025), and "o3's price dropped 80% after release".
  - The logs (2.5B tokens) are on HF (`agent-evals/hal_traces`).
  - It warns that "some providers swap model weights behind the same endpoint without notice" and that OpenRouter may serve different quantisations under one name. — [HAL HTML](https://arxiv.org/html/2510.11977)
- **Anthropic preserves weights,** but retired models are API-accessible only "by request". Anthropic committed to preserving the weights of all publicly released models for the company's lifetime ([Anthropic, deprecation commitments](https://www.anthropic.com/research/deprecation-commitments)). Claude Opus 3 was retired on 5 Jan 2026 and stays "available on the API by request" ([Anthropic, Opus 3 update](https://www.anthropic.com/research/deprecation-updates-opus-3)).
- **Reviewers flag the cost and compute of reuse:**
  - τ-bench reviewer: using only top-tier APIs is "very prohibitive";
  - MBABench reviewer: unsure the benchmark is reusable given its compute demands;
  - CyBiasBench reviewer: "costs several thousand USD and weeks of wall-clock time".

  All from [OpenReview search 1](https://api2.openreview.net/notes/search?term=benchmark%20LLM%20agents%20optimization%20simulator&limit=15) and [search 2](https://api2.openreview.net/notes/search?term=agents%20cost%20efficiency%20benchmark%20prompt%20sensitivity&limit=15).
- **UniClawBench** reviewer: "will the authors release the complete dataset/code". — same source
- **CapacityBench facts:**
  - Model strings are aliases such as `anthropic/claude-opus-5-5` — `models.txt`.
  - Modal spend is disclosed (about $8), but no LLM API spend or token table per model appears in A9.
  - Re-running `report.py` reproduces the CSVs byte for byte.
  - The gpt-oss-120b logs carry a different code revision; the diff over frozen files is empty.

  All from `docs/thesis.md` A9.

### Inferences
- **Add a cost column per model × mode.** Columns: input, output and reasoning tokens; LLM $ (at a dated price sheet); and **cost-of-pass**, the LLM $ per passing answer. This is thematically perfect for a cost benchmark: "Opus spends $X of tokens per task to save $Y of GPU per trace". It is also a cheap, distinctive table. It costs nothing, because Inspect logs already record usage.
- **Pin and record versions.** Record the exact snapshot ID returned by each API (from the Inspect log's model-usage metadata), the vLLM version, the tool-call parser, the reasoning parser, the chat template hash and the HF model revision SHA for each open-weight model.
- **Release:** put the v2 logs on HF as a dataset with a canary (Q4). Add an "Inspect eval-set" one-liner that reproduces any single model × mode.
- **Deprecation:** state in the paper that the deterministic grader means any logged answer can be re-graded forever. New models can be added at any time, because the generator and grader are frozen, and old API models may become unavailable. This is a real advantage over live-environment benchmarks.

### Gaps
- I did not verify whether Inspect logs record the provider-returned snapshot ID for Claude 5.5 models.

## Q6. Failure analysis and qualitative evidence

### Takeaway
v1 already has quantitative diagnostics that most papers lack:
- violated-target breakdown;
- invalid-answer causes;
- single-knob loss attribution;
- search-pattern statistics.

What it lacks is the transcript-level error taxonomy that 2025–2026 papers and reviewers now expect: what reasoning step went wrong, with counts, examples and (if hand-coded) inter-annotator agreement. HAL found that log review uncovers benchmark design flaws in about 40% of failed tasks. That is a reason to do it for validity, not just for colour.

### Cited Findings
- **HAL:** Docent analysis of 1,634 transcripts. "Unclear instructions and environmental barriers … appeared in roughly 40% of failed tasks in AssistantBench, CORE-Bench, and SciCode". HAL recommends making "systematic log analysis" a required part of agent leaderboards. — [HAL HTML](https://arxiv.org/html/2510.11977)
- **ConstraintBench's taxonomy:** 4,314 violations sorted into structural misunderstanding (2,758), entity hallucination (691), constraint-specific reasoning failures (615) and budget/capacity threshold violations (105). Separately, 18 of 22 non-constraint failures were token exhaustion. — [arXiv 2602.22465v2](https://arxiv.org/html/2602.22465v2)
- **Reviewer asks about failure analysis:**
  - MCPHallu: "additional quantitative analysis of annotation quality", and how often annotators disagreed;
  - CEO-Bench: the "success drivers" analysis is "too weak";
  - COMPASS (ICLR 2026, withdrawn): tool-use analysis is "only a case study … no quantitative method";
  - CyBiasBench: wanted "per-family confusion matrices";
  - UniClawBench: "only 50 trajectories and only 3 annotators", with no inter-annotator agreement reported.

  All from [OpenReview search 1](https://api2.openreview.net/notes/search?term=benchmark%20LLM%20agents%20optimization%20simulator&limit=15) and [search 2](https://api2.openreview.net/notes/search?term=agents%20cost%20efficiency%20benchmark%20prompt%20sensitivity&limit=15).
- **CapacityBench facts:**
  - In 35–78% of sub-1 answers, no single knob raises the score;
  - `max_batch_size` is the most common single fix for the Claude models;
  - open-weight models submitted configs they had never tested in 12–15% of samples;
  - invalid causes are mostly off-grid values;
  - overclaim rates are reported.

  All from `docs/thesis.md` A9.

### Inferences
- **Add a hand-coded taxonomy** of about 100–150 failing or low-efficiency transcripts, stratified by model and mode, coded by 2 annotators, with Cohen's κ. Candidate codes drawn from the A9 patterns:
  - (i) wrong capacity arithmetic: per-container throughput or utilisation;
  - (ii) ignores cold start vs. burst onset;
  - (iii) misreads the conditional buffer or the `min_containers` idle cost;
  - (iv) no safety margin against held-out variance (passes dev, fails held-out);
  - (v) off-grid or format error;
  - (vi) wastes the load-test budget or does not use it;
  - (vii) submits an untested config;
  - (viii) prompt or instruction confusion, such as the `oneshot` tool contradiction.
- **Two data-driven complements that are cheap here:**
  - **A dev-pass/held-out-fail rate** per model in `loadtest`: the overfitting-to-one-trace failure. The v2 slack analysis partly covers it.
  - **Predicted vs. actual p95 and cost error distributions,** already logged as `p95_rel_error` and `cost_rel_error`.
- **An LLM-assisted first pass is acceptable** under AGENTS.md: the "no LLM in grading" rule does not cover post-hoc analysis. It must be disclosed, and validated on a human-coded subset, as HAL validated Docent's flags.
- **Include 2–3 annotated transcript excerpts** in the appendix: one Opus near-oracle, one Haiku over-provision, one open-weight invalid. Reviewers routinely ask for these.

### Gaps
- I found no published error taxonomy for capacity-planning or autoscaling agents to borrow codes from.

## Q7. Saturation and headroom: is 0.909 a problem?

### Takeaway
Yes, it is the second most likely rejection reason after the missing Python ablation, and **v2 makes it worse.** v1 swapped out all six tightness-1.5 tasks because the pilot showed Opus at 0.981 efficiency. The v2 set re-adds 24 tightness-1.5 tasks (a quarter of the 96).

The ICML 2026 saturation study defines saturation as losing the ability to tell top models apart. The v1 Opus–Sonnet `loadtest` gap already fails Holm correction. Accepted benchmarks show headroom through difficulty tiers and scaling knobs, or by moving to secondary axes (cost, reliability) once accuracy plateaus.

### Cited Findings
- **"When AI Benchmarks Plateau"** (ICML 2026): of 60 LLM benchmarks, nearly half show saturation. Saturation rises with age, and resistance to it depends on expert curation rather than on whether test data is public. — [arXiv 2602.16763](https://arxiv.org/abs/2602.16763)
- **"Life After Benchmark Saturation: CORE-Bench"** (2026): after accuracy saturated, the benchmark stayed useful for efficiency, reliability, and model-vs-scaffold comparisons. The authors also found construct-validity threats (shortcuts) that "were hard to anticipate with less capable agents". — [arXiv 2606.26158](https://arxiv.org/abs/2606.26158)
- **Benchmarks designed for headroom by construction:**
  - TheAgentCompany: best agent completes 30% of tasks — [arXiv 2412.14161](https://arxiv.org/html/2412.14161v3);
  - MLE-bench: best setup reaches bronze in 16.9% of competitions — [arXiv 2410.07095](https://arxiv.org/abs/2410.07095);
  - ConstraintBench: no model exceeds 30.5% joint feasibility and optimality — earlier notes; [arXiv 2602.22465](https://arxiv.org/abs/2602.22465);
  - OPT-Engine: "controllable complexity" scaling — [arXiv 2601.19924](https://arxiv.org/html/2601.19924v1).
- **CapacityBench facts:**
  - Opus `oneshot` 0.909 [0.823, 0.976] with pass rate 0.94; 42 of 68 passing answers have efficiency exactly 1.0. "Opus's pass rate of 0.94 leaves little room for a `loadtest` gain." — `docs/thesis.md` A9
  - Opus−Sonnet `loadtest` +0.063, Holm 0.108, not significant. — `docs/thesis.md` A9
  - v1 swap: "all six tightness-1.5 tasks were replaced by tightness-0.6 reserves", triggered by Opus's pilot efficiency of 0.981. — `docs/thesis.md` A9
  - The v2 tightness counts, computed in this session from `data/v2/tasks.jsonl`: 0.6 ×22, 0.8 ×26, 1.0 ×24, **1.5 ×24**.

### Inferences
- **On v2 as built, expect the top 2–3 models near the ceiling** on half or more of the tasks: tightness 1.0 and 1.5 are 48 of 96. Reviewers will call it saturated for frontier models even if the open-weight models score low.
- **Fixes, in order of cost:**
  1. **Report the score per tightness** as a difficulty curve, and show it is monotone for every model. This turns tightness into a "difficulty knob" in OPT-Engine's style, and shows headroom where it exists (0.6).
  2. **Add a hard tier** where Opus is clearly below 0.7. Candidates:
     - (a) the hidden-semantics `loadtest` mode from Q2 (the agent must learn the autoscaler from load tests);
     - (b) more GPUs or prices, so the GPU choice is non-trivial (T4 is never optimal in v1);
     - (c) traffic with distribution shift between dev and held-out, such as a burst-timing shift;
     - (d) multi-endpoint tasks sharing an idle budget.

     Pre-register the tier before running.
  3. **Lead with axes that do not saturate:** pass^3 (Q3), LLM cost-of-pass (Q5), slack/robustness (v2 V1/V2), and calibration. This is CORE-Bench's post-saturation recipe, and it fits the paper's "robustness to the service model" headline.
- **Do not drop the tightness-1.5 tasks after seeing results.** That would be the v1 swap problem again. Decide before the freeze: either keep them as a declared "easy tier", or regenerate the v2 set without them, and state the reason.

### Gaps
- I could not find a quantitative rule for when a benchmark counts as "saturated" at a venue; it is reviewer judgment. The ICML study's formal index was not read.

## Q8. What OpenReview critiques recur for agent benchmarks in 2025–2026, and how exposed is CapacityBench?

### Takeaway
In the sampled NeurIPS 2026 E&D and ICLR 2025–26 reviews, these patterns recur:
1. missing non-LLM baselines;
2. a headline result that is fragile to environment assumptions;
3. synthetic or low-dimensional tasks seen as "sanity checks";
4. simulator calibration and realism;
5. too few tasks, or noisy subgroups;
6. missing CIs and significance tests, or best-of-n reporting;
7. unequal token or inference settings across models;
8. harness or prompt sensitivity;
9. judge validity and same-family bias;
10. release and reuse cost.

CapacityBench is strong on 1, 6, 9 and 10, mixed on 5, and exposed on 2, 3, 4, 7 and 8. Accepted E&D posters routinely carry several rating-4 reviews with these complaints, so they are survivable if addressed head-on.

### Cited Findings
- **LiveOption** (NeurIPS 2026 E&D poster, rating 4): "Missing non-LLM baselines"; "The headline positive result is fragile to execution assumptions"; "No significance testing where it is feasible." — [OpenReview search](https://api2.openreview.net/notes/search?term=benchmark%20LLM%20agents%20optimization%20simulator&limit=15)
- **CAED-Agent** (ICLR 2026, **rejected**, rating 2): its 3 PDE testbeds are "low-dimensional and deterministic", read as sanity checks rather than evidence of scalability. Harder regimes are unexplored, invalid configurations are not handled clearly, and "comparison with Bayesian optimization is limited to simple tasks". — [forum nGihWDdQFI](https://openreview.net/forum?id=nGihWDdQFI)
- **DC2Grid** (NeurIPS 2026 E&D poster, rating 5): asked how hard it is to calibrate the simulator to real-world scenarios. — [forum mWywbjkaJ4](https://openreview.net/forum?id=mWywbjkaJ4)
- **GPU traffic simulator** (ICLR 2025, rejected): missing comparisons with related simulators, baseline results inconsistent with the original papers, and scenario data not released. — [forum yr0l1IoyzV](https://openreview.net/forum?id=yr0l1IoyzV)
- **PhysicianBench** (NeurIPS 2026 E&D poster): "100 tasks across 21 specialties is small", with noisy subgroups and a request for CIs at specialty level. — [forum 4tHKkW6AK0](https://openreview.net/forum?id=4tHKkW6AK0)
- **Same-family bias:**
  - χ-Bench: "Claude Opus 4.7 is used in task construction, while Claude models are among the evaluated agents" — [forum UgC5P05iuV](https://openreview.net/forum?id=UgC5P05iuV);
  - UniClawBench: GPT-5.4 is both the simulator and an evaluated agent — [OpenReview search](https://api2.openreview.net/notes/search?term=benchmark%20LLM%20agents%20optimization%20simulator&limit=15).
- **Unequal settings and best-of-3:** CEO-Bench — [forum GtZU4mP4EI](https://openreview.net/forum?id=GtZU4mP4EI).
- **Harness and prompt sensitivity:** PokeAgent, MCPHallu, MMA-SafetyBench (Q2).
- **Narrow domain:** COMPASS: "an extension of TravelPlanner". — [forum bKh3SE7AAU](https://openreview.net/forum?id=bKh3SE7AAU)

### Inferences
How exposed CapacityBench is, critique by critique:

| # | Critique | CapacityBench status | Fix |
|---|---|---|---|
| 1 | No non-LLM baselines | **Strong.** naive/random/heuristic, plus v2's budget-matched search, queueing planner and constant guess | Present them in a single "baseline ladder" figure |
| 2 | Fragile headline (LiveOption's exact wording) | **Exposed.** H5 not detectable at +45/90 ms (A9) | v2's plan to make service-model robustness the pre-registered headline is the right response; keep it |
| 3 | Low-dimensional synthetic sanity check (CAED-Agent, rejected) | **Exposed.** A 7-knob grid of 5,184 raw combinations that can be searched exhaustively | Python ablation and hidden-semantics tier (Q2/Q7) show it is not trivial for agents even though it is trivial for search; frame the exhaustive oracle as a feature (ABC T.9) |
| 4 | Simulator calibration | **Exposed.** One real-Modal trace; p95 10–36% optimistic | Out of scope here; see the serving-realism notes |
| 5 | Task count and subgroups | **Mixed.** 96 tasks is fine, but 4 replicates × 24 slots means subgroup cells of 8–16 tasks | Clustered CIs (Q3) |
| 6 | CIs and best-of-n | **Strong.** Mean of epochs, paired bootstrap, Holm | Add pass^3 |
| 7 | Unequal inference settings (CEO-Bench) | **Exposed.** Provider-default reasoning effort and temperature | Pin them; effort sweep (Q1) |
| 8 | Harness and prompt sensitivity | **Exposed.** One prompt (with a known contradiction), one scaffold | Q2 fixes |
| 9 | LLM judge, same-family bias | **Strong.** No LLM in generation, grading or oracle. Small residual: both H5 models are Anthropic | Cross-provider pair (Q1) |
| 10 | Release and reuse cost | **Strong.** CPU-only deterministic grader; about $8 of Modal spend | Headline the per-model LLM cost table (Q5) |

### Gaps
- The review sample is small (about 25 reviews), found by keyword search. It over-represents NeurIPS 2026 E&D posters (accepted papers), so it shows complaints that are survivable rather than the ones that kill a paper. Only CAED-Agent, the GPU traffic simulator and "Adaptive Team Building" are confirmed rejections in the sample. I did not read meta-reviews or rebuttals.

## Q9. Ranked fixes by rejection risk (synthesis for the report writer)

### Takeaway
Ranked by rejection risk:
- **Must-do, cheap or moderate:** these six address critiques that recur in reviews and that the thesis already concedes in writing.
  1. Run the `loadtest+python` ablation.
  2. Pin and sweep reasoning effort.
  3. Add a second and third closed-model provider.
  4. Fix the contradictory `oneshot` prompt in a v2 renderer and run 3 prompt variants.
  5. Settle the tightness-1.5 headroom problem before freezing.
  6. Report LLM token and cost tables, plus pass^3.
- **Should-do:** a hand-coded failure taxonomy with κ, a canary and a private seed set, a re-check of gpt-oss-120b serving, clustered CIs.
- **Nice-to-have:** a scaffold variant, a load-test budget sweep.

### Cited Findings
- **The thesis's own unresolved concessions:**
  - A4: "a judge can still say we measure a handicap we imposed ourselves", with the `loadtest+python` ablation as the answer;
  - A9: generation settings were defaults; the `oneshot` prompt contradicts itself;
  - A9: the tightness-1.5 swap was triggered by pilot efficiency.

  All from `docs/thesis.md`.
- **The v2 plan has none of** the Python condition, prompt variants or effort settings. It freezes `prompts.py` and `inspect_task.py`, and copies the generation flags. — `.superpowers/plans/v2-workshop.md`
- The reviewer evidence for each item is in Q1–Q8 above.

### Inferences
Ranked list (rejection risk → fix → rough cost):

| Rank | Risk | Fix | Rough cost |
|---|---|---|---|
| 1 | **"Self-imposed handicap / why not code?"** Near-certain at E&D or ICLR. | `loadtest+python` (Inspect Docker sandbox) for 2–3 models, ideally including one non-Anthropic, on 24–32 tasks; pre-register the A4 interpretation rule. If it saturates, add the hidden-semantics tier. | Small API spend; 1–2 days of engineering |
| 2 | **"Comparison confounded by thinking budget; single provider."** | Pin `reasoning_effort` and thinking budget per model in `models_v2.txt`. Add current OpenAI and Google flagship and small models (8–10 total, 4+ providers). Effort sweep on 2 models. Add a cross-provider pair to the confirmatory tests. | API spend roughly proportional to the extra models; this is the largest $ item |
| 3 | **"Saturated for frontier models."** | Decide on the tightness-1.5 tasks before freezing; per-tightness difficulty curve; a pre-registered hard tier; lead with pass^3, cost-of-pass, slack. | CPU plus a little API |
| 4 | **"Single prompt; known instruction conflict."** | `prompts_v2` with a coherent tool statement and system prompt; 3 paraphrase variants on a subset; report τ of the rankings. | Small API |
| 5 | **"No cost / token reporting"** (HAL and Kapoor norm). | Per-model × mode token and $ table with a dated price sheet; cost-of-pass. | Zero (from the logs) |
| 6 | **"Shallow failure analysis."** | Two-annotator taxonomy of about 120 transcripts with κ; 3 annotated excerpts. | About 1 person-day |
| 7 | **"Open-weight results look like harness bugs"** (gpt-oss-120b < 20b). | Re-serve with explicit effort, more max tokens and a verified tool parser; or cross-check on a hosted endpoint; record serving metadata. | Small Modal |
| 8 | **"Variance / CIs too narrow."** | Slot-clustered bootstrap; within-task SD; power analysis in the pre-registration. | Zero |
| 9 | **"Contamination / future leakage."** | Canary GUID in all data and logs; private seed set with only its hash published; logs as a gated HF dataset. | Zero |
| 10 | **"Harness-specific results."** | One alternative scaffold (plan-then-act or a think tool) on 2 models; state ABC R.6 (the unit evaluated is model plus `react`). | Small API |
| 11 | **"Why budget 8?"** | Budget sweep k ∈ {0, 2, 8, 32} on 2 models, matched with the search baselines. | Small API |

- **Is the protocol "robust enough with zero holes"? No.** Ranks 1–4 are holes a careful reviewer will find from the paper itself, because the thesis discloses them. Ranks 1, 2 and 4 must be fixed before the `frozen-v2` tag: they change the prompt, the models and the conditions, so they cannot be added after the freeze without becoming post-hoc. Rank 3 must also be settled before the tag.

### Gaps
- I did not cost the extra API runs. The v2 plan's Task 8 cost-estimate step should be re-run with the added models and conditions.
