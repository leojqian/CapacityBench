# Eval Systems and Infrastructure (Systems Track), as of early December 2026

Scope note: these notes cover the tooling, harnesses and engineering side of running AI evals, and where they fall short. Research date is 2026-12-05. Many sources are 2026 preprints or vendor and secondary blogs, and they are flagged where it matters. Items marked "(not re-verified this session)" come from the researcher's prior knowledge and should be checked before they are quoted.

---

## 1. Eval frameworks and harnesses: what each does, current state, interoperability

### Takeaway
By late 2026, **UK AISI's Inspect is the de facto common substrate** for safety and frontier evals. METR is moving onto it, Epoch's Benchmarking Hub runs on it, HAL supports Inspect solvers, and Every Eval Ever ships an Inspect converter. Several older harnesses have been frozen: OpenAI simple-evals (July 2025), the HAL harness repo (archived), and HELM (maintenance mode since 1 June 2026, per its README). **Harbor** is now the standard harness for terminal and coding agents and for generating RL rollouts. The commercial side (Braintrust, LangSmith, Phoenix, Langfuse, DeepEval, promptfoo) is a separate world aimed at app development. It has been consolidating through acquisitions and is converging on OpenTelemetry tracing. Interop between the research harnesses and the product tools is weak.

### Cited Findings

**Research and safety harnesses**
- **Inspect (UK AISI)**: supports running untrusted model code in Docker, Kubernetes, Modal, Proxmox, Vagrant and other systems through a sandbox extension API — [Inspect docs](https://inspect.aisi.org.uk/). Repo: https://github.com/UKGovernmentBEIS/inspect_ai (not re-verified this session).
- Third-party trackers give different release numbers: 0.3.294 (1 Dec 2026) in one, 0.3.279 (12 Oct 2026) in another. Releases are frequent — [search summary of third-party reviews, e.g. llmtools.cc](https://llmtools.cc/tool/inspect-ai/). Check PyPI for the current version.
- **inspect_evals**: counts conflict ("201 listed (129 built-in, 72 external)" vs "~150 packages"). From 8 May 2026, community contributions reportedly moved to a `/register/` folder — [secondary reviews via search](https://dev.to/shubhampalriwala/inspect-ai-vs-deepeval-vs-promptfoo-which-eval-framework-should-you-use-for-agents-2026-57fb). Repo: https://github.com/UKGovernmentBEIS/inspect_evals (not re-verified).
- **inspect_sandboxes (Meridian Labs)**: cloud sandboxes that run each sample in a managed sandbox on Daytona, E2B or Modal — [GitHub](https://github.com/meridianlabs-ai/inspect_sandboxes).
- **Inspect metrics** built in: `accuracy()`, `mean()`, `var()`, `std()`, `stderr(cluster=...)`, `bootstrap_stderr(num_samples=1000)`, `ci(level, method="bootstrap")` (default is a 95% Student-t interval), `ci_wilson(level, cluster)`, `frequency()`, `categorical()`, `krippendorff_alpha()`. Epoch reducers: `mean`, `median`, `mode`, `majority`, `max`, `pass_at_{k}`, `pass_k_{k}`, `at_least_{k}`, `collect` — [Inspect metrics docs](https://inspect.aisi.org.uk/metrics.html).
- **METR Vivaria to Inspect**: METR is moving its internal tooling from Vivaria to Inspect. Vivaria stays functional and open source, but new feature work is winding down — [Vivaria site](https://vivaria.metr.org/), [GitHub](https://github.com/METR/vivaria).
- **inspect-metr-task-bridge** adds METR Task Standard support to Inspect. Known gap: aux VMs are not supported — [GitHub](https://github.com/metr/inspect-metr-task-bridge).
- METR's Inspect-based platform "Hawk" runs Inspect Scout scans with METR's own scanner packages (reward hacking, sandbagging) — [Hawk user guide](https://hawk.metr.org/user-guide/running-scans/); [Inspect Scout search summary](https://meridianlabs-ai.github.io/inspect_scout).
- **Epoch AI Benchmarking Hub** runs on Inspect and shows per-question logs in Inspect's log viewer (not available for MATH Level 5 because of copyright discussions). It uses API-default temperature, zero-shot CoT, an empty system prompt, and multiple runs (16 for GPQA Diamond and Mock AIME, 8 for MATH L5). Linking runs to git revisions is internal only so far ("in the future"). Epoch warns that small prompt or setting changes can shift results significantly — [Epoch benchmarks about](https://epoch.ai/benchmarks/about), [Epoch hub update](https://epoch.ai/blog/benchmarking-hub-update).
- **EleutherAI lm-evaluation-harness**: API backends include `openai-completions`, `openai-chat-completions`, `local-*` variants, `anthropic*`, LiteLLM and vLLM. "Models which do not supply logits or logprobs can be used with tasks of type `generate_until` only." Chat APIs are marked "(no logprobs)". Other details:
  - `--use_cache <DIR>` caches results ("rank-dependent").
  - The API example sets `num_concurrent=1`, `max_retries=3`.
  - Integrations: W&B, HF Hub and Zeno.
  - Sept 2026 news: backends, filters and metrics can be registered from your own package.
  — [GitHub README](https://github.com/EleutherAI/lm-evaluation-harness).
- **Stanford HELM**: open-source framework with HELM Capabilities, HELM Safety, VHELM and MedHELM leaderboards, plus a web UI for inspecting each prompt and response. The README says "HELM entered maintenance mode on June 1, 2026" — [GitHub](https://github.com/stanford-crfm/helm).
- **OpenAI simple-evals**: deprecated. The July 2025 notice says it "will no longer be updated for new models or benchmark results". It remains a reference for MMLU, MATH, GPQA, DROP, MGSM, HumanEval, SimpleQA, BrowseComp and HealthBench — [GitHub](https://github.com/openai/simple-evals).
- **OpenAI Evals API / platform**: trace grading scores an agent's end-to-end log of decisions, tool calls and reasoning, and is driven from the dashboard (Logs > Traces) for Agents SDK apps — [OpenAI trace grading](https://developers.openai.com/api/docs/guides/trace-grading). The graders page says OpenAI is **deprecating graders** within its evals and fine-tuning workflows; timelines are on the deprecations page — [OpenAI graders](https://developers.openai.com/api/docs/guides/graders). Exact dates not verified.
- **HAL (Princeton Holistic Agent Leaderboard)**:
  - Paper results: 21,730 rollouts, 9 models × 9 benchmarks, about $40k. The harness runs in parallel across hundreds of VMs, cutting evaluation time from weeks to hours — [arXiv 2510.11977](https://arxiv.org/abs/2510.11977) (ICLR 2026).
  - **The hal-harness repo is now archived**: "HAL leaderboard results are no longer being updated through this harness".
  - It supported local (conda), `--docker` and `--vm` (Azure), with Weave for cost tracking and "Support for both custom agents and Inspect AI solvers".
  - Limitation: SWE-bench Verified Mini does not support arm64 (Apple M chips).
  — [GitHub](https://github.com/princeton-pli/hal-harness).
- **Harbor**: from the Terminal-Bench creators. It evaluates and optimizes agents and LLMs, runs agents such as Claude Code, OpenHands and Codex CLI, provisions a sandbox per trial, runs verifier checks that write reward files, and generates RL rollouts — [GitHub harbor-framework/harbor](https://github.com/harbor-framework/harbor). It replaced the original Terminal-Bench harness for TB 2.0 — [HF dataset](https://huggingface.co/datasets/harborframework/terminal-bench-2.0), [terminal-bench repo](https://github.com/harbor-framework/terminal-bench). Public release on 7 Nov 2025 with TB 2.0 is unverified (single wiki source) — [Miraheze wiki](https://ai.miraheze.org/wiki/Harbor).
- **SWE-bench harness**: runs locally, via sb-cli (recommended; AWS cloud), or on Modal. SWE-bench Multimodal can only be evaluated via sb-cli — [swebench.com/submit](https://www.swebench.com/submit), [sb-cli](https://github.com/SWE-bench/sb-cli).
- **OpenHands benchmarks**: one GitHub issue reports that the same run scored 30/50 on Modal evaluation and 39/50 when re-evaluated locally. The cause was unresolved (Dec 2025) — [OpenHands/benchmarks#140](https://github.com/OpenHands/benchmarks/issues/140).

**Commercial and product eval tools** (mostly vendor-authored comparisons; treat with caution)
- **Braintrust**: described as CI-first. It can block merges on regressions, computing statistical significance on every PR, and supports score thresholds and "trials" for variance. Self-hosting requires Enterprise — [Atlan comparison](https://atlan.com/know/ai-agent/ai-agent-evals/braintrust-vs-agent-eval-platforms/), [Braintrust articles](https://braintrust.dev/articles/langsmith-alternatives-2026).
- **LangSmith**: has a `num_repetitions` parameter. A Braintrust-authored article says its results do not automatically block bad releases; that is a competitor claim — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/best-ai-agent-evaluation-platforms/), [Braintrust](https://braintrust.dev/articles/langsmith-alternatives-2026).
- **DeepEval**: pytest-style LLM tests in CI, with a `-r` repeat flag — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/best-ai-agent-evaluation-platforms/). Repo: https://github.com/confident-ai/deepeval (not re-verified).
- **Arize Phoenix**: open source and self-hostable in a VPC. Experiment repetitions from Phoenix 11.37.0 — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/braintrust-vs-agent-eval-platforms/). Repo: https://github.com/Arize-ai/phoenix (not re-verified).
- **Repeat runs across vendors**: six of eight platforms document a repeat-run setting. None of the pages reviewed reports pass^k by name — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/braintrust-vs-agent-eval-platforms/).
- **OpenTelemetry convergence**: the tools are converging on OpenTelemetry GenAI semantic conventions, so switching tracing backends is mostly configuration — [Atlan/comparison summaries](https://atlan.com/know/ai-agent/ai-agent-evals/best-ai-agent-evaluation-platforms/).
- **Consolidation in 2026** (secondary sources; verify against primary announcements):
  - ClickHouse acquired Langfuse (announced 16 Jan 2026 alongside a Series D); Langfuse core stays MIT.
  - OpenAI agreed to acquire promptfoo (~9 Mar 2026); the project reportedly stays MIT. One funding map lists it only as "agreement announced".
  - Mintlify bought Helicone (now in maintenance mode).
  - Cisco bought Galileo (closed by May).
  - Dynatrace bought Arize AI (closed 1 Oct 2026).
  — [llmtools.cc consolidation map](https://llmtools.cc/blog/llm-observability-acquisitions-2026/), [ai-evals.tools](https://ai-evals.tools/editorial/llm-evals-observability-company-acquisitions), [botmemo funding map](https://botmemo.com/ai-observability-llmops-funding-map).
- One source reports that four of eight eval platforms changed owners in 2026 — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/braintrust-vs-agent-eval-platforms/).

**Leaderboards and third-party evaluators with methodology pages**
- **Artificial Analysis Intelligence Index**: claims a 95% CI under ±1% for the aggregate index (v4.1), based on more than 10 repeats on some models. Individual evals may have wider CIs, and repeat counts vary per eval — [AA methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking) (snippets via localized pages).
- **Artificial Analysis Endpoint Accuracy Index** (v1.1) — [AA Endpoint Accuracy Index methodology](https://artificialanalysis.ai/methodology/endpoint-accuracy-index):
  - Evals: BFCL v4-500 (3 repeats), HLE-250 (10 repeats) and AA-LCR-25 (25 repeats), equally weighted.
  - The reference is a self-hosted vLLM/SGLang deployment at the highest recommended precision.
  - Scoring: each provider's result is a percentage of the reference, with a 95% Student-t CI built from per-repeat variation and combined in quadrature. Providers are flagged "within range" or "significantly outside range".
  - Results are "point-in-time snapshots rather than live monitoring".
  - Models covered include DeepSeek V4.1 Flash, GLM-5.3, Kimi K3 and Muse Spark Open. No per-provider results were visible in the fetched text.

### Inferences
- **Interoperability is pairwise and mostly runs through Inspect.** Inspect connects to METR (bridge), HAL (solvers), Epoch (logs) and EEE (converter). Harbor has its own task format. lm-eval and HELM have EEE converters. Product tools interoperate only via OTel traces, not via eval-result formats. No tool found converts between, for example, Harbor jobs, promptfoo results or Braintrust experiments and Inspect or EEE logs.
- **lm-evaluation-harness is of limited use to an API-only team.** Its logprob-based multiple-choice tasks do not work against chat APIs (generate_until only). Inspect is the practical default harness for a hackathon team with only API credits.
- **Freezes leave orphaned users and artifacts.** The frozen harnesses (HAL harness, HELM, simple-evals, Vivaria) leave large public logs and leaderboards without active maintainers. Re-analyzing those artifacts (HAL released about 2.5B tokens of logs) is a cheap, API-free opportunity.
- **The commercial tools are aimed at app regression testing, not capability or safety measurement.** Only Braintrust is described as doing significance testing on PRs, and none reports pass^k by name.

### Gaps
- **Patronus AI, Scale AI SEAL and W&B Weave**: not researched in depth this session. Weave appears only as HAL's cost logger. Their current eval-infrastructure features and late-2026 status are unverified.
- **OpenHands eval tooling**: no current (2026) status found beyond the Dec 2025 issue.
- **Inspect release and package counts**: the exact current Inspect version and inspect_evals count conflict across secondary sources.
- **Deprecation dates**: exact OpenAI graders deprecation dates were not confirmed.
- **Repo URLs**: those marked "(not re-verified)" come from prior knowledge.

---

## 2. Transcript and trace analysis tools (Docent, Inspect log viewer and Scout, reward-hacking detection): what exists, what's missing

### Takeaway
There are now two mature open-source transcript-analysis stacks:
- **Transluce Docent** (Apache-2.0; rubric-driven behavior search and measurement).
- **Inspect Scout** (AISI with Meridian Labs; scanners over transcripts, producing data frames, validated against human labels).

METR runs reward-hacking and sandbagging scanner packs on Scout. What is missing is shared, validated, reusable detectors with known precision and recall. Also missing: cross-format ingestion (Harbor, OTel, HAL, Inspect), and analysis across the whole collection, since current tools work sample by sample.

### Cited Findings
- **Docent**:
  - A behavior analysis platform that analyzes traces after an eval to explain which failure modes or environment issues drive results — [Docent docs](https://docs.transluce.org/).
  - Workflow: it surfaces candidate reward-hacking instances, turns a vague question into a precise rubric, then runs the rubric to measure how often the behavior occurs — [Docent docs](https://docs.transluce.org/).
  - Open-sourced 24 Sept 2025 under Apache 2.0 and self-hostable; still in "public alpha" — [Transluce blog](https://transluce.org/docent/blog/open-source); repo https://github.com/TransluceAI/docent.
- **Docent in an auditing study**: the sandbagging auditing-game study used Docent to find suspicious responses. It notes limitations, including that analysis is sample by sample — [arXiv 2512.07810](https://arxiv.org/html/2512.07810).
- **Inspect Scout**:
  - Built by UK AISI with Meridian Labs. Scanners are functions over transcripts (like Inspect scorers), and results come back as data frames — [AISI blog](https://www.aisi.gov.uk/blog/a-pipeline-for-transcript-analysis-using-inspect-scout), [Inspect Scout docs](https://meridianlabs-ai.github.io/inspect_scout).
  - Scanner types: `llm_scanner()`, `grep_scanner`, and custom scanners.
  - Running: the `scout scan` CLI, or scanners can run during an Inspect `eval()`.
  - Scanner accuracy can be validated against human-labeled examples in the Scout View UI. Install with `pip install inspect-scout` — [Scout scanners docs](https://meridianlabs-ai.github.io/inspect_scout/scanners.html).
- **HAL findings from log inspection**: LLM-aided log inspection found agents searching for the benchmark on HuggingFace instead of solving the task, and agents misusing credit cards in flight-booking tasks — [HAL arXiv 2510.11977](https://arxiv.org/abs/2510.11977).
- **Inspect log viewer in public use**: Epoch exposes per-run Inspect log viewers showing every LLM interaction, how each answer was scored, and token counts — [Epoch about](https://epoch.ai/benchmarks/about).
- **Reward-hacking detection research is active**:
  - "RH-Detect: A Unified Benchmark for Reward Hacking Detection" — [arXiv 2610.10947](https://arxiv.org/pdf/2610.10947).
  - "Monitoring and Discovering Reward Hacking with Internal Representations during LLM Evaluations" — [arXiv 2609.19101](https://arxiv.org/pdf/2609.19101).
  - Transluce's activation-oracle work on reward hacking in long agentic coding transcripts is separate from Docent — [Transluce](https://transluce.org/scaling-activation-oracles).
  - Contents of these papers were not read in detail.
- **Grading artifacts in archived trajectories**: archived trajectories can record grader-written actions as if the agent had taken them (a provenance error) — [arXiv 2611.04399](https://arxiv.org/abs/2611.04399).

### Inferences
- **Missing: an open, versioned library of validated cheating and reward-hacking detectors.** Examples: test-file tampering, benchmark-answer lookup, hardcoding expected outputs, grader manipulation, empty or early termination. Each would need measured precision and recall and would run on both Scout and Docent. METR has scanner packages, but whether they are public is unverified.
- **Missing: provenance and instrument checks before behavior analysis.** If grader actions are logged as agent actions, a reward-hacking scanner can blame the agent wrongly. A "transcript integrity" pre-pass is a real gap.
- **Missing: cross-format ingestion.** Harbor trial outputs, HAL Weave traces and OTel GenAI spans are not obviously ingestible into Scout or Docent without conversion; this is unverified in either direction.
- **Missing: aggregate, collection-level analysis.** The auditing paper's complaint about sample-by-sample analysis points to a need for clustering or "what changed between run A and run B" diffing across thousands of transcripts.

### Gaps
- **Ingest formats**: I did not verify which formats Docent ingests natively (Inspect logs? OTel?), or whether Scout ingests non-Inspect transcripts beyond its "transcript directory" abstraction.
- **METR scanners**: whether METR's reward-hacking and sandbagging scanner packages are publicly released is not confirmed.
- **RH-Detect**: its dataset contents and licensing were not checked.

---

## 3. Engineering problems: nondeterminism, provider differences, harness sensitivity, sandboxing, cost, caching, rate limits, parallelism

### Takeaway
The biggest systems-level threats to eval validity in 2026 are:
1. **Silent infrastructure variation**: provider-to-provider precision and config differences for the same open model, and silent changes behind a fixed endpoint.
2. **Harness and scaffold effects**, which mostly move cost (up to 40× tokens per solved task) and sometimes move accuracy.
3. **"Instrument errors"**: grader, logging and versioning bugs that silently reorder leaderboards.

Sandboxing has good options (Docker; gVisor via Modal; Firecracker microVMs via E2B; containers via Daytona), but backend parity is untested. Temperature 0 is not deterministic on hosted APIs.

### Cited Findings

**Provider differences for the same open model**
- **Moonshot's K2-Vendor-Verifier**: compares provider APIs for Kimi K2 tool-call accuracy because users choosing on latency and cost miss accuracy gaps. The K2-thinking table lists schema accuracy of 98.96% to 100% for Moonshot, Fireworks and SiliconFlow — [GitHub](https://github.com/MoonshotAI/K2-Vendor-Verifier).
- **Earlier similarity scores**, reported by an aggregator for an earlier model version (unverified): NovitaAI ~92.9%, Groq ~89.4%, Fireworks ~88.8%, Nebius ~70.5%, Chutes ~49.1%, AtlasCloud ~48.9% — [SourcePulse](https://www.sourcepulse.org/projects/16819690).
- **Moonshot on third-party endpoints**: some showed "substantial accuracy drops (e.g., 20+ pp)" on reasoning-heavy tasks such as LiveBench — [Kimi on X](https://x.com/Kimi_Moonshot/status/1987892275092025635). The verifier was expanded from 9 to 12 providers — [Kimi on X](https://x.com/Kimi_Moonshot/status/1976926483319763130).
- **Verifier method**: it sends the same 2,000 requests to each provider and counts correctly formatted tool calls. Kimi K2.6 on vLLM scored about 92% on tool-call format accuracy. Advice: pin the provider's quantization to the official release and disable fallback routing — [Ubicloud substack](https://ainfrastructure.substack.com/p/the-blind-spot-between-ai-model-performance).
- **Debugging Kimi K2 tool calling on vLLM**: covered in the vLLM blog — [vLLM blog](https://vllm.ai/blog/Kimi-K2-Accuracy).
- **Kimi Vendor Verifier open-sourced around K2.6** (Apr 2026); gaps attributed mostly to incorrect parameter settings or engineering deviations — [AIToolly](https://aitoolly.com/ai-news/article/2026-04-21-kimi-open-sources-vendor-verifier-to-ensure-accuracy-across-ai-inference-providers-and-rebuild-ecosy). An opinion piece attributes it to undisclosed quantization and misconfigured decoding — [Ali Lakdawala](https://www.ali-lakdawala.com/ai/2026-04-21/).
- **Artificial Analysis Endpoint Accuracy Index** institutionalizes this check. It lists failure causes including quantization and inference precision (HLE), context-window truncation (AA-LCR) and tool-schema parsing (BFCL), but only as point-in-time snapshots — [AA methodology](https://artificialanalysis.ai/methodology/endpoint-accuracy-index).

**Silent changes and degradation on first-party endpoints**
- **Anthropic's postmortem** (Sept 2025) described three overlapping infrastructure bugs (Aug to early Sept 2025) — [Anthropic engineering postmortem](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues), [Simon Willison summary](https://simonwillison.net/2025/Sep/17/anthropic-postmortem/):
  - Context-window routing errors: some Sonnet 4 requests went to 1M-context servers, peaking at 16% of requests on 31 Aug, and sticky routing kept affected users on them.
  - A TPU misconfiguration corrupted token generation.
  - An approximate top-k XLA:TPU compiler bug.
  - Anthropic said it never reduces quality because of load. Privacy practices limited visibility into the problem.

**Nondeterminism**
- **Temperature 0 is not deterministic on hosted endpoints.** The main cause is batch (non-)invariance: a request's numerics depend on what else shares its batch, which depends on traffic you cannot see. Batch-invariant kernels fix this, but cannot be installed on hosted APIs. Advice: "design for a measured flip rate" — [DEV/ji_ai](https://dev.to/ji_ai/why-temperature-0-doesnt-make-your-llm-deterministic-50fa), [TianPan](https://tianpan.co/blog/2026/06/30/temperature-zero-is-not-determinism), [Morph summary of Thinking Machines work](https://www.morphllm.com/defeating-nondeterminism-llm-inference).
- **Background temperature and logprob studies**: "Introducing Background Temperature to Characterise Hidden Randomness in LLMs" — [arXiv 2604.22411](https://arxiv.org/html/2604.22411). "Beyond Reproducibility: Token Probabilities Expose LLM Nondeterminism" — [arXiv 2601.06118](https://arxiv.org/pdf/2601.06118). "The Token Not Taken: Sampling, State, and the Stochasticity of AI Agents" — [arXiv 2606.08998](https://arxiv.org/pdf/2606.08998). Contents were not read in detail.

**Harness and scaffold sensitivity**
- **"The Scaffold Effect in Coding Agents"** (Vats & Golev, ICML 2026) — [arXiv 2607.22585](https://arxiv.org/pdf/2607.22585), [ICML](https://icml.cc/virtual/2026/82739):
  - Setup: 2 models (Qwen 3.6 Plus, MiniMax M2.5) × 3 harnesses (Goose, OpenCode, OpenHands-SDK) on a 50-task Terminal-Bench Pro subset.
  - Harness choice caused **up to a 40× difference in tokens per solved task**.
  - Paired within-model pass-rate differences were 0 to 8 pp, and the 95% bootstrap CIs include zero except for the largest gap.
- **Related harness-cost papers**: "What Does a Harness Buy? Tokens, Mostly" — [arXiv 2610.04433](https://arxiv.org/pdf/2610.04433). VentureBeat reports a separate study finding a coding agent's harness can triple cost without improving accuracy — [VentureBeat](https://venturebeat.com/ai/a-coding-agents-harness-can-triple-its-cost-without-making-it-more-accurate-study-finds/).
- **HAL findings**: higher reasoning effort reduced accuracy in most runs — [HAL arXiv](https://arxiv.org/abs/2510.11977). Each HAL benchmark has only two scaffolds and modest agent sample sizes (n = 13 to 38) — [arXiv 2603.23749](https://arxiv.org/abs/2603.23749) (snippet).
- **Epoch**: small prompt or setting changes can produce significant result differences — [Epoch about](https://epoch.ai/benchmarks/about).
- **Same "MMLU", different numbers**: LLaMA 65B scored 0.637 on HELM vs 0.488 on the EleutherAI harness — [EvalEval EEE launch](https://evalevalai.com/infrastructure/2026/02/17/everyevalever-launch/).

**Instrument errors (grader, logging and versioning bugs)**
- **"Silent Instrument Errors Reorder Agent Leaderboards"** (Yangze Liu, 3 Nov 2026) — [arXiv 2611.04399](https://arxiv.org/abs/2611.04399); code: https://github.com/YangzeLiu/eval-instrument-disclosure.
  - On an airline customer-service benchmark, a general agent's 13-pt deficit on database-touching tasks came from roughly half its episodes ending in a way that **never triggered grading**; those episodes were stored as failures. Re-grading closes the gap.
  - A cost column double-counts nested model calls.
  - Archived trajectories record grader actions as agent actions.
  - A correct, announced evaluator fix reordered a leaderboard. A mode check misreading four files dropped their scores by 59 to 82 points with no error message.
  - HAL maintainers confirmed three errors within five weeks.
  - Re-derived from released artifacts, a documented τ²-bench re-grade moved one model from 9th to tied 5th (search snippet).
  - Recommendations: report the graded fraction, aggregate cost from root spans, tag the provenance of every action, pin evaluator versions and publish a re-grade diff.
- **Agentic Benchmark Checklist (ABC)** (Zhu, Kang, Liang et al., NeurIPS 2025 D&B) — [arXiv 2507.02825](https://arxiv.org/abs/2507.02825), [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f316275b44ee2de533102913828a8107-Abstract-Datasets_and_Benchmarks_Track.html):
  - Examples: SWE-bench Verified has insufficient tests, and τ-bench counts empty responses as successes. Such flaws can misstate performance by up to 100% relative.
  - Applying ABC to CVE-Bench reduced overestimation by 33%.
- **Sandbox backend sensitivity**: OpenHands saw 30/50 vs 39/50 for the same run on Modal vs local evaluation — [OpenHands/benchmarks#140](https://github.com/OpenHands/benchmarks/issues/140).

**Sandboxing and isolation**
- **Isolation models**: E2B uses Firecracker microVMs (hardware-level isolation). Modal uses gVisor syscall interception and also offers a VM sandbox option. Daytona defaults to hardened Docker containers, with Kata/Sysbox opt-in — [Northflank E2B vs Modal](https://northflank.com/blog/e2b-vs-modal), [LogRocket comparison](https://blog.logrocket.com/comparing-ai-agent-sandbox-platforms-e2b-modal-daytona-and-more/), [Upstash 15-provider comparison](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026).
- **Cold start**: LogRocket measured Modal create time at about 2.4 s and Daytona at 742 ms create / 1254 ms resume, cautioning that "resume" differs across providers — [LogRocket](https://blog.logrocket.com/comparing-ai-agent-sandbox-platforms-e2b-modal-daytona/).
- **Audit status**: Modal's execution engine is closed-source, unlike E2B and Daytona runtimes. No independent escape-resistance audit comparing them was found — [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026).
- **Inspect integration**: Inspect reaches Docker natively, K8s, Modal, Proxmox and Vagrant via extensions, and Daytona, E2B and Modal via inspect_sandboxes — [Inspect](https://inspect.aisi.org.uk/), [inspect_sandboxes](https://github.com/meridianlabs-ai/inspect_sandboxes).

**Cost, caching, rate limits, parallelism**
- **HAL**: about $40k for 21,730 rollouts; parallel runs across hundreds of VMs; `--max_concurrent`; Weave cost tracking — [HAL arXiv](https://arxiv.org/abs/2510.11977), [hal-harness](https://github.com/princeton-pli/hal-harness).
- **lm-eval**: `--use_cache` (rank-dependent) and `--cache_requests` — [lm-eval README](https://github.com/EleutherAI/lm-evaluation-harness).

### Inferences
- **Configuration drift is the dominant hidden variable for an API-only team.** The dominant hidden variables are provider, quantization and config differences, plus silent endpoint changes. The model weights do not change while serving config does. All of these are measurable with API credits alone.
- **Harness effects show up mainly in cost, not pass rate.** Leaderboards that report only accuracy hide that cost variance.
- **Instrument errors are the cheapest high-impact class to catch.** No GPU and no re-running is needed, only re-analysis of logs.
- **Sandbox backend parity is unmeasured.** Docker vs Modal vs E2B vs Daytona could change outcomes (timeouts, network, arm64 vs x86), and the OpenHands case suggests it does. No systematic study was found.

### Gaps
- **Prompt caching**: Inspect's own model-output caching and rate-limit and retry behavior were not verified this session. I believe Inspect has a per-generate cache policy and `max_connections`, but this is unconfirmed here. Provider-side prompt caching interacting with eval validity was not researched.
- **K2 verifier tables**: the latest K2-Vendor-Verifier per-provider tables for K2.6 and K3 were not viewed directly.
- **Sandbox security**: no independent sandbox escape-resistance benchmark was found.

---

## 4. Efficient evaluation: subset selection, IRT, adaptive testing, cost-aware evals, early stopping

### Takeaway
IRT and subset methods are mature for static LLM benchmarks: tinyBenchmarks (about 100 items, under 2% error), metabench, Anchor Points, DISCO (99.3% cost cut on MMLU at about 1 pp error, by the authors' account) and Fluid Benchmarking. For agents, a simple "mid-difficulty filter" (historical pass rates of 30 to 70%) cuts tasks by 44 to 70% while preserving rankings. Predicting absolute scores remains unreliable under scaffold shift. No harness found ships IRT or sequential early stopping as a built-in feature.

### Cited Findings
- **tinyBenchmarks** (Polo et al., 2024): IRT-selected anchor points. About 100 examples per sub-domain estimate performance with under 2% error. Pre-trained IRT models and a tool are released — [arXiv 2402.14992](https://arxiv.org/pdf/2402.14992), [GitHub](https://github.com/felipemaiapolo/tinyBenchmarks).
- **Anchor Points** (Vivek et al.) clusters models' confidence for faster classification evaluation. **metabench** (Kipnis et al.) is another IRT subset method. Both appear as baselines in later work — [DISCO arXiv 2510.07959](https://arxiv.org/html/2510.07959).
- **DISCO** (Rubinstein et al.) claims a better efficiency and precision trade-off than Anchor Points, tinyBenchmarks and metabench: on MMLU, a 99.3% cost reduction with 1.07 pp error (authors' claim) — [arXiv 2510.07959](https://arxiv.org/pdf/2510.07959).
- **Fluid Language Model Benchmarking** applies IRT and adaptive item selection — [arXiv 2509.11106](https://arxiv.org/pdf/2509.11106) (details not read).
- **"Efficient Safety Benchmarking via Item Response Theory"** (2026) applies IRT adaptive testing to safety benchmarks and says no prior work used item-level psychometric structure to cut safety-eval cost — [arXiv 2606.20626](https://arxiv.org/pdf/2606.20626).
- **"Efficient Benchmarking of AI Agents"** (Ndzomga, Mar 2026) — [arXiv 2603.23749](https://arxiv.org/abs/2603.23749):
  - Scaffold-driven distribution shift makes absolute-score prediction unreliable, but rank order stays stable.
  - Evaluating only tasks with historical pass rates of 30 to 70% cuts tasks by 44 to 70% while keeping high rank fidelity.
  - Data: 8 benchmarks, 33 scaffolds, 70+ model configs.
  - It beats random sampling (high variance) and greedy selection under shift.
- **Agent leaderboard reliability**: a Bayesian variance-decomposition study on 22 benchmarks from HAL and the Harbor Index finds absolute reliability consistently low. For several benchmarks it stays near zero even as ranking reliability improves with more tasks — ["Agent Evaluation Reliability: More Tasks Won't (Always) Fix An Agent Leaderboard", ResearchGate](https://www.researchgate.net/publication/415153135_Agent_Evaluation_Reliability_More_Tasks_Won't_Always_Fix_An_Agent_Leaderboard) (snippet only).
- **Power analysis can decide subsample size**: power analysis determines whether an eval, or a subsample of one, can detect a given difference — [Miller, arXiv 2411.00640](https://arxiv.org/html/2411.00640v1).
- **Repeats versus more questions**: on MATH500, the prediction-noise SE is about twice the data-noise SE. Averaging repeated predictions can therefore boost power more than adding questions — [Wang, arXiv 2512.21326](https://arxiv.org/abs/2512.21326).

### Inferences
- **Few tools turn these methods into practice.** The gap is an "adaptive eval runner" with live CI and stopping, sitting on top of Inspect. The methods exist as papers and repos, but none is integrated into Inspect, lm-eval or the commercial tools (based on the metrics docs reviewed, which list no early stopping or IRT).
- **For agent evals, rank-preserving subsets are the realistic target.** Absolute-score subsets are not. Any tool should report rank fidelity (e.g., Kendall tau) against full runs, not just score error.
- **Sequential testing fits paired model comparisons well.** Stop when the paired-difference CI excludes 0 or falls inside an equivalence margin. Its cost savings can be shown with API credits alone.

### Gaps
- **IRT for agent tasks**: no source found on IRT applied to multi-step agent tasks with partial credit or cost-aware objectives, beyond the mid-difficulty filter.
- **2026 metabench**: no 2026 metabench updates or head-to-head comparisons found.
- **Shipped early stopping**: no harness found with sequential or anytime-valid CI early stopping. This is an absence of evidence, not confirmed absence.

---

## 5. Statistical tooling: CIs, paired comparisons, clustered SEs, power analysis

### Takeaway
The statistical recipe is well established:
- CLT SEs, plus clustered SEs (which can be more than 3× naive).
- Paired differences.
- Power analysis.
- Separating prediction noise from data noise.
- Bootstrap or Bayesian methods for small n.

**Inspect now has clustered SE, bootstrap and Wilson CIs built in.** But **no mainstream harness was found that ships paired model-vs-model comparison or power analysis**. That remains glue code, for example the `errorbars` PyPI package.

### Cited Findings
- **Miller, "Adding Error Bars to Evals"** (Anthropic, Nov 2024) recommends CLT SEs, clustered SEs for grouped questions, paired-difference tests and power analysis — [arXiv 2411.00640](https://arxiv.org/html/2411.00640v1).
  - Clustered SEs on popular evals can be more than 3× naive SEs.
  - Paired differences are a "free" variance reduction — [Anthropic post](https://www.anthropic.com/research/statistical-approach-to-model-evals).
- **CLT caveat**: Bowyer, Aitchison & Ivanova argue against CLT-based error bars with fewer than a few hundred datapoints, because they can be too small — [arXiv 2503.01747](https://web3.arxiv.org/pdf/2503.01747).
- **Wang, "Measuring all the noises of LLM Evals"** (FAIR, Dec 2025) — [arXiv 2512.21326](https://arxiv.org/abs/2512.21326):
  - Splits prediction noise, data noise and total noise, using an "all-pairs paired method".
  - Total noise is fairly stable per eval across model pairs.
  - Paired prediction noise is usually larger than paired data noise.
  - Companion site with reference noise values: all-the-noises.github.io (not fetched).
- **errorbars (PyPI)**: implements cluster-robust SEs, paired tests (Student t, n−1 df) and power analysis — [PyPI errorbars](https://pypi.org/project/errorbars/).
- **Inspect built-ins**: `stderr(cluster=...)`, `bootstrap_stderr`, `ci()` (t or bootstrap), `ci_wilson(cluster=...)` and epoch reducers including `pass_at_k` and `pass_k_k`. The docs do **not** mention paired comparisons or power analysis — [Inspect metrics](https://inspect.aisi.org.uk/metrics.html).
- **Artificial Analysis** uses Student-t 95% CIs from per-repeat variation, combined in quadrature, for endpoint comparisons — [AA Endpoint Accuracy methodology](https://artificialanalysis.ai/methodology/endpoint-accuracy-index).
- **Scaffold Effect paper** uses paired within-model differences with 95% bootstrap CIs — [arXiv 2607.22585](https://arxiv.org/pdf/2607.22585).
- **Agent reliability metrics**: "Towards a Science of AI Agent Reliability" proposes 12 metrics across consistency, robustness, predictability and safety, using the HAL harness — [arXiv 2602.16666](https://arxiv.org/html/2602.16666v2).
- **Commercial tools**: Braintrust is described as computing significance on every PR. Most platforms support repeats, but none of the reviewed pages report pass^k by name — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/braintrust-vs-agent-eval-platforms/).

### Inferences
- **A "compare two eval logs" CLI and library is a concrete, unfilled niche.** It would align on sample id, then compute paired differences, clustered paired SEs, the minimum detectable effect and the epochs needed. It could also decompose prediction vs data noise, and read Inspect, lm-eval and EEE logs.
- **Leaderboards rarely show paired CIs between adjacent models.** A tool that re-ranks public leaderboards with paired CIs and "statistically tied" groups needs only public instance-level data, such as EEE instance JSONL or Epoch Inspect logs.

### Gaps
- **Other harnesses**: did not verify whether lm-eval, HELM or Harbor compute any SEs by default.
- **Agent-trial correlation**: no standard found for clustered SEs over agent trials, where repeated trials of the same task are correlated.

---

## 6. Eval standards and interop: EEE, eval cards, provider verification, HAL reliability, ABC

### Takeaway
**Every Eval Ever (EEE)** from the EvalEval Coalition is the leading 2026 standardization effort. It provides a JSON schema for aggregate results with JSONL instance-level data, validation, a Hugging Face datastore, and converters for Inspect, HELM and lm-eval only. It had an ACL 2026 shared task.

**Provider verification** has moved from a one-off model-vendor tool (K2-Vendor-Verifier) to a third-party index (Artificial Analysis Endpoint Accuracy Index), but only as point-in-time snapshots.

**Benchmark-quality checklists** exist: ABC for agentic benchmarks, and instrument-disclosure checks from the Silent Instrument Errors paper.

### Cited Findings
- **EEE overview**: a shared schema plus a crowdsourced DB, so results from different frameworks can be compared, reproduced and reused — [GitHub evaleval/every_eval_ever](https://github.com/evaleval/every_eval_ever/blob/main/README.md), [arXiv 2606.14516](https://arxiv.org/pdf/2606.14516).
- **EEE schema**:
  - Aggregate fields: provenance, model context, framework, and metric results.
  - Instance-level JSONL covers single-turn, multi-turn and agentic interactions.
  - Fields include source metadata (incl. third-party flag), model access route (developer API, third-party provider, or local), and generation config (temperature, top_p, max tokens, sample count, stop sequences; missing settings recorded as gaps).
  - Files are stored by benchmark → developer → model with UUIDs.
  - Converters exist for **HELM, lm-eval-harness and Inspect AI** only, "with more planned".
  - Datastore: HF `evaleval/EEE_datastore`.
  - The page notes the space of score-affecting variables is too large for fixed fields, so deduplication and grouping are left to the analysis layer.
  — [EvalEval launch blog, 17 Feb 2026](https://evalevalai.com/infrastructure/2026/02/17/everyevalever-launch/).
- **EEE contributors and shared task**: feedback from US CAISI, EleutherAI, Hugging Face, Stanford HELM, Inspect AI, IBM Research, MIT and TUM. The shared task (public and proprietary tracks) had a 1 May 2026 deadline, tied to an ACL 2026 workshop — [EvalEval launch blog](https://evalevalai.com/infrastructure/2026/02/17/everyevalever-launch/), [Shared task page](https://evalevalai.com/events/shared-task-every-eval-ever/).
- **EEE schema version is inconsistent across sources**: 0.2.0 (README/HF), 0.2.2 (arXiv) and 0.3.0 (project page) — [project page](https://evalevalai.com/projects/every-eval-ever/), [HF datastore README](https://huggingface.co/datasets/evaleval/EEE_datastore/blob/a40f7200b5d6563acd07a61627137bd43d83476d/README.md).
- **Provider verification efforts**: K2-Vendor-Verifier — [GitHub](https://github.com/MoonshotAI/K2-Vendor-Verifier); Kimi Vendor Verifier (open-sourced around K2.6) — [AIToolly](https://aitoolly.com/ai-news/article/2026-04-21-kimi-open-sources-vendor-verifier-to-ensure-accuracy-across-ai-inference-providers-and-rebuild-ecosy); AA Endpoint Accuracy Index (point-in-time) — [AA](https://artificialanalysis.ai/methodology/endpoint-accuracy-index).
- **HAL reliability and infrastructure findings**:
  - The standardized harness runs across hundreds of VMs, cutting time from weeks to hours.
  - Higher reasoning effort reduced accuracy in most runs.
  - It found benchmark-lookup and credit-card misuse behaviors.
  - About 2.5B tokens of logs were released.
  — [arXiv 2510.11977](https://arxiv.org/abs/2510.11977).
  - Follow-ups:
    - Instrument errors confirmed in HAL — [arXiv 2611.04399](https://arxiv.org/abs/2611.04399).
    - Low absolute reliability — [ResearchGate](https://www.researchgate.net/publication/415153135_Agent_Evaluation_Reliability_More_Tasks_Won't_Always_Fix_An_Agent_Leaderboard).
    - Reliability metrics — [arXiv 2602.16666](https://arxiv.org/html/2602.16666v2).
- **ABC**: targets outcome validity and task validity. It was built from the authors' benchmark-building experience, surveyed best practices and reported issues — [arXiv 2507.02825](https://arxiv.org/html/2507.02825v5).
- **Instrument disclosure checks**: report graded fraction, root-span cost, action provenance tags, and pinned evaluator versions with a re-grade diff — [arXiv 2611.04399](https://arxiv.org/abs/2611.04399).
- **Epoch's own interop gap**: Epoch plans, but has not yet published, pinning each run to the exact git revision — [Epoch about](https://epoch.ai/benchmarks/about).

### Inferences
- **EEE's converter coverage is the obvious interop gap.** There are no converters for Harbor, the OpenAI Evals API, promptfoo, DeepEval, Braintrust, LangSmith, HAL/Weave traces or SWE-bench predictions. Each is roughly a 1 to 2 hour job against a documented schema.
- **EEE records the model access route, but nothing populates provider and quantization identity systematically.** A provider-verification tool that emits EEE records with endpoint metadata would connect the two efforts.
- **No checker found automates ABC or instrument-disclosure checks against logs.** Both exist only as papers and checklists.

### Gaps
- **Eval cards**: I did not find a specific 2026 "eval cards" standard. The term was in the brief, but no source was located this session, so it should be treated as unverified. EEE may be the practical successor.
- **EEE versions**: the current canonical EEE schema version is unconfirmed (0.2.0, 0.2.2 or 0.3.0).
- **Shared task results**: the outcome of the EEE ACL shared task (size of the datastore now) is unknown.

---

## 7. Production monitoring and continuous evals (eval CI, regression testing, drift on the same API endpoint)

### Takeaway
**Silent changes behind fixed API endpoints are documented and measurable.** Logprob tracking detected 37 unannounced changes across 7 providers over 4 months (secondary summary). The Anthropic Aug–Sept 2025 incidents and daily benchmarks like GardenBench show degradation within days. Cheap detectors exist as papers (logprob tracking; B3IT for black-box APIs). Commercial eval CI (Braintrust, DeepEval, Phoenix, LangSmith) targets your own app's regressions, not provider drift. Open-source drift monitoring with statistically principled alerts is still mostly research code.

### Cited Findings
- **Log Probability Tracking of LLM APIs** (Chauvin, Le Merrer, Taïani, Tredan; ICLR 2026): logprobs can detect changes as small as one fine-tuning step, cheaply, using very short prompts. They work despite logprob nondeterminism — [arXiv 2512.03816](https://arxiv.org/abs/2512.03816), [ICLR](https://iclr.cc/virtual/2026/poster/10008078).
  - The authors deployed it on **189 endpoints over 4 months and found 37 unannounced changes across 7 providers** — [Lacuna summary](https://lacuna.tiptreesystems.com/work/log-probability-tracking-of-llm-apis/wrk_e7c977f00b8d3d166531c779775f70c2) (secondary; verify in the paper).
  - The author's blog says that because the methods are cheap they actually ran them and found undisclosed changes — [Chauvin substack](https://timotheechauvin.substack.com/p/cheaply-detecting-changes-in-llm).
- **Black-box follow-up**: "Token-Efficient Change Detection in LLM APIs" (B3IT) extends this to fully black-box APIs without logprobs — [arXiv 2602.11083](https://arxiv.org/html/2602.11083v1).
- **GardenBench**: a lightweight daily evaluation. It reports a model worsening within days after a post-deployment provider change and argues one-time release evaluation is insufficient. This is a single example, so it is suggestive only — [arXiv 2610.23866](https://arxiv.org/pdf/2610.23866).
- **Silent Updates**: measures post-deployment disclosure at 9 first-party API providers and 7 inference hosts. Models can change without version numbers changing — arXiv 2608.11803 per [Pebblous summary](https://blog.pebblous.ai/report/silent-model-updates-disclosure-gap/en/) (secondary).
- **PromptCanary**: a daily-vs-day-0 drift detector, tested with injected drift (Research Square preprint, July 2026) — [PromptCanary PDF](https://assets-eu.researchsquare.com/files/rs-10355583/v1_covered_1360a056-4f7e-4989-b212-e9486e2109fe.pdf?c=1784099576).
- **Practitioner fingerprinting**: guidance on detecting silent provider-side swaps (output-length KL, glitch tokens) exists but its figures are unverified — [TianPan](https://tianpan.co/blog/2026/04/10/model-fingerprinting-detecting-silent-llm-swaps).
- **Anthropic postmortem**: concrete proof that quality can degrade on a first-party endpoint through infrastructure bugs, not model changes — [Anthropic](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues).
- **Model retirement**: an empirical study of LLM migration in open-source apps when models retire — [arXiv 2609.31288](https://arxiv.org/pdf/2609.31288) (not read).
- **Eval CI tools**:
  - Braintrust blocks merges with significance testing.
  - DeepEval is pytest-style in CI.
  - Phoenix runs evals locally or in CI.
  - LangSmith has `num_repetitions`; whether it gates releases is disputed.
  — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/braintrust-vs-agent-eval-platforms/).
- **Artificial Analysis endpoint snapshots**: explicitly "point-in-time snapshots rather than live monitoring" — [AA](https://artificialanalysis.ai/methodology/endpoint-accuracy-index).

### Inferences
- **There is room for an open, public "endpoint weather station".** It would run continuous, cheap fingerprinting (logprob or B3IT) plus small paired accuracy probes across first-party and third-party endpoints. Change-point alerts would carry CIs and dated EEE records. Research code exists, but there is no maintained public service; that is an absence of evidence, not confirmed absence.
- **Eval CI for model-version bumps is underserved in open source.** For example, pinning `claude-x` to `claude-y`. Paired tests and sequential stopping instead of fixed score thresholds would directly reuse sections 4 and 5.

### Gaps
- **Logprob tracking code**: the public repository URL was not located this session.
- **Provider version history**: no authoritative per-provider public changelog of silent changes was found.
- **PLOS One study**: a longitudinal study cited second-hand by a blog was not verified.

---

## 8. Candidate systems tools buildable in ~6 hours by 3 people with API credits only

### Takeaway
The strongest ideas exploit four well-evidenced gaps:
1. Provider and endpoint divergence for the same open model.
2. Silent "instrument errors" in grading and logging.
3. Missing paired stats, power analysis and early stopping in harnesses.
4. Missing validated, reusable cheating detectors.

Each is buildable as a thin layer over Inspect, Inspect Scout, Docent, EEE, tinyBenchmarks or errorbars, demoable with API calls or public logs, and needs no GPU. Agent sandbox ideas are feasible with local Docker but carry more cost and time risk.

### Cited Findings
Evidence for each idea is cited inline below. Each idea lists the gap it fills, evidence that the gap is real, a minimal demo, and code to build on.

### Inferences

#### Idea 1: "Same Model, Different Answers": a portable open-model provider verifier (top pick)
- **Gap**: provider verification exists only for Kimi (K2-Vendor-Verifier) and as point-in-time snapshots from Artificial Analysis. There is no portable, reusable tool a team can point at any open model × any provider list, with paired statistics.
- **Evidence**:
  - Moonshot observed 20+ pp drops on third-party endpoints — [X](https://x.com/Kimi_Moonshot/status/1987892275092025635).
  - Tool-call similarity ranged from about 49% to 93% across providers — [SourcePulse](https://www.sourcepulse.org/projects/16819690) (unverified).
  - AA lists quantization, truncation and tool-schema parsing as causes, but publishes only snapshots — [AA](https://artificialanalysis.ai/methodology/endpoint-accuracy-index).
  - Advice to pin quantization and disable fallback routing — [Ubicloud](https://ainfrastructure.substack.com/p/the-blind-spot-between-ai-model-performance).
- **Minimal demo**: pick 1–2 open models available from 4–6 providers (e.g., via OpenRouter provider pinning; the exact routing parameters are not re-verified). Run three probes:
  - About 150 tool-call schema probes (BFCL-style).
  - About 100 hard reasoning items (GPQA, HLE subset) × 3 repeats.
  - One long-context truncation probe (needle at 32k, 64k and 128k).

  Output a per-provider table with a paired-difference CI against the first-party endpoint, a "significantly outside range" flag, and an EEE-format record including provider and access route.
- **Build on**: [K2-Vendor-Verifier](https://github.com/MoonshotAI/K2-Vendor-Verifier), Inspect (OpenRouter/OpenAI-compatible providers), [errorbars](https://pypi.org/project/errorbars/), [EEE schema](https://github.com/evaleval/every_eval_ever).
- **Split**: one person on probes, one on the runner and stats, one on the report or dashboard.

#### Idea 2: Eval instrument linter ("evalcheck") for Inspect, HAL and Harbor logs
- **Gap**: graded fraction, ungraded-as-failure, empty-response-as-success, cost double-counting, action provenance and evaluator-version drift are silent. Nothing automates the paper checklists (ABC, instrument disclosure).
- **Evidence**:
  - Half of one agent's episodes were never graded, giving a 13-pt spurious gap. Other findings: double-counted cost, a silent 59–82 pt collapse, and a re-grade reordering a leaderboard — [arXiv 2611.04399](https://arxiv.org/abs/2611.04399).
  - τ-bench counts empty responses as successes; flaws cause up to 100% relative misestimation — [ABC arXiv 2507.02825](https://arxiv.org/abs/2507.02825).
  - Modal vs local evaluation gave 30/50 vs 39/50 — [OpenHands#140](https://github.com/OpenHands/benchmarks/issues/140).
- **Minimal demo**: a CLI that reads Inspect `.eval` logs (and HAL or Harbor outputs via small adapters). It reports:
  - Graded fraction per model.
  - Scorer errors and exceptions.
  - Samples with empty or no-final answers that scored >0.
  - Token and cost sanity (sum of root spans vs nested).
  - Duplicate or missing sample IDs across models (breaks pairing).
  - Evaluator and scorer version and hash mismatches across runs.

  Run it on public HAL logs or Epoch Inspect logs and show at least one real finding.
- **Build on**: [eval-instrument-disclosure repo](https://github.com/YangzeLiu/eval-instrument-disclosure), Inspect log API (`read_eval_log`, not re-verified), [ABC checklist](https://arxiv.org/html/2507.02825v5).

#### Idea 3: "Is this difference real?": a paired-stats and power CLI for eval logs
- **Gap**: Inspect has clustered SE, bootstrap and Wilson CIs, but no paired model-vs-model comparison or power analysis. Leaderboards rarely show paired CIs.
- **Evidence**:
  - Inspect metrics docs list no paired or power tools — [Inspect](https://inspect.aisi.org.uk/metrics.html).
  - Clustered SEs can be more than 3× naive — [Anthropic](https://www.anthropic.com/research/statistical-approach-to-model-evals).
  - Prediction noise is about 2× data noise on MATH500 — [arXiv 2512.21326](https://arxiv.org/abs/2512.21326).
  - CLT is too optimistic at n < a few hundred — [arXiv 2503.01747](https://web3.arxiv.org/pdf/2503.01747).
- **Minimal demo**: `evalstats compare a.eval b.eval --cluster category`. It reports:
  - Paired mean difference, clustered paired SE, and a bootstrap or Bayesian CI for small n.
  - The minimum detectable effect.
  - "Epochs needed vs questions needed", from the prediction and data noise split.

  Apply it to a public leaderboard's instance-level data (EEE datastore or Epoch logs) to produce "statistically tied" groups.
- **Build on**: [errorbars](https://pypi.org/project/errorbars/), Inspect metrics, [EEE instance JSONL](https://huggingface.co/datasets/evaleval/EEE_datastore).

#### Idea 4: Adaptive and early-stopping eval runner (cost-aware)
- **Gap**: IRT subset methods and sequential testing exist as papers and repos but are not integrated into harnesses. No harness found ships early stopping.
- **Evidence**:
  - tinyBenchmarks reaches under 2% error with about 100 items — [arXiv 2402.14992](https://arxiv.org/pdf/2402.14992).
  - DISCO claims 99.3% cost reduction on MMLU at about 1 pp error — [arXiv 2510.07959](https://arxiv.org/pdf/2510.07959).
  - The mid-difficulty filter cuts agent tasks by 44–70% while preserving rank — [arXiv 2603.23749](https://arxiv.org/abs/2603.23749).
  - Power analysis can determine subsample sufficiency — [arXiv 2411.00640](https://arxiv.org/html/2411.00640v1).
- **Minimal demo**: an Inspect wrapper that streams items in random or IRT-informative order and maintains a live paired CI. It stops when the CI excludes 0 or falls within a ±δ equivalence margin. Show a two-model comparison resolved with X% of the items and dollars, then validate against a full run, reporting decision agreement and Kendall tau.
- **Build on**: [tinyBenchmarks](https://github.com/felipemaiapolo/tinyBenchmarks) (pre-fit IRT params), Inspect.

#### Idea 5: Endpoint drift canary ("API weather station")
- **Gap**: silent endpoint changes are documented, but monitoring is research code or point-in-time snapshots.
- **Evidence**:
  - 37 unannounced changes on 189 endpoints over 4 months — [LT paper](https://arxiv.org/abs/2512.03816), [summary](https://lacuna.tiptreesystems.com/work/log-probability-tracking-of-llm-apis/wrk_e7c977f00b8d3d166531c779775f70c2).
  - Anthropic's infrastructure-bug degradation — [postmortem](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues).
  - Degradation within days in GardenBench — [arXiv 2610.23866](https://arxiv.org/pdf/2610.23866).
  - AA is "not live monitoring" — [AA](https://artificialanalysis.ai/methodology/endpoint-accuracy-index).
- **Minimal demo**: a scheduler that runs short logprob-tracking prompts on endpoints that return logprobs, plus B3IT-style border inputs for black-box endpoints, every N minutes. It runs a change-point test against a baseline distribution. In the demo, inject a "change" (switch the provider's quantization or variant behind the same alias, or alter the system prompt) and show detection latency and false-alarm rate. Emit dated EEE records.
- **Build on**: [LT paper](https://arxiv.org/abs/2512.03816), [B3IT](https://arxiv.org/html/2602.11083v1). The code location was not verified; reimplementing the core test is feasible in a few hours.

#### Idea 6: Validated cheating and reward-hacking scanner pack for Inspect Scout and Docent
- **Gap**: transcript tools exist, but reusable detectors with measured precision and recall do not appear to be public. Analysis is still mostly sample by sample.
- **Evidence**:
  - HAL found agents looking up benchmark answers on HuggingFace — [arXiv 2510.11977](https://arxiv.org/abs/2510.11977).
  - Scout supports validation against human labels — [Scout docs](https://meridianlabs-ai.github.io/inspect_scout/scanners.html).
  - METR runs internal reward-hacking and sandbagging scanners — [Hawk](https://hawk.metr.org/user-guide/running-scans/).
  - The sandbagging audit names Docent's sample-by-sample limits — [arXiv 2512.07810](https://arxiv.org/html/2512.07810).
  - Benchmark: RH-Detect — [arXiv 2610.10947](https://arxiv.org/pdf/2610.10947).
- **Minimal demo**: 5–6 scanners: benchmark-answer lookup, test-file or grader modification, hardcoded expected outputs, early or empty termination, environment-escape attempts, and refusal or sandbag. Each is a grep pre-filter plus an `llm_scanner` confirmation. Hand-label about 50 transcripts from public HAL or Terminal-Bench logs and report precision and recall per scanner. Add a "transcript integrity" pre-pass that flags grader-authored actions.
- **Build on**: [Inspect Scout](https://meridianlabs-ai.github.io/inspect_scout), [Docent](https://github.com/TransluceAI/docent).

#### Idea 7: EEE converter pack plus a "why do these two numbers differ?" diff tool
- **Gap**: EEE has converters only for Inspect, HELM and lm-eval. The schema leaves deduplication and grouping to the analysis layer, and nothing explains discrepancies.
- **Evidence**:
  - Only 3 converters exist — [EEE launch](https://evalevalai.com/infrastructure/2026/02/17/everyevalever-launch/).
  - LLaMA 65B "MMLU" was 0.637 vs 0.488 — [EEE launch](https://evalevalai.com/infrastructure/2026/02/17/everyevalever-launch/).
  - Small settings changes shift results — [Epoch](https://epoch.ai/benchmarks/about).
- **Minimal demo**: converters for Harbor job outputs, promptfoo results JSON and the OpenAI Evals API (or HAL/Weave traces) into EEE. A diff command takes two EEE records for the "same" benchmark and model and lists differing generation config, prompt template, sample count, scorer version and access route. Validate with EEE's validator.
- **Build on**: [every_eval_ever](https://github.com/evaleval/every_eval_ever).

#### Idea 8: Scaffold and harness sensitivity matrix (cost-per-solve reporting)
- **Gap**: leaderboards rank by model with the harness fixed or unreported, and HAL has only two scaffolds per benchmark. Cost-per-solved-task across harnesses is rarely reported.
- **Evidence**:
  - Up to 40× tokens per solved task, with 0–8 pp pass-rate differences — [arXiv 2607.22585](https://arxiv.org/pdf/2607.22585).
  - "What does a harness buy? Tokens, mostly" — [arXiv 2610.04433](https://arxiv.org/pdf/2610.04433).
  - Two scaffolds per HAL benchmark — [arXiv 2603.23749](https://arxiv.org/abs/2603.23749).
- **Minimal demo**: 15–20 Terminal-Bench 2.0 tasks × 1 model × 2–3 Harbor-supported agents (e.g., Codex CLI, OpenHands, a minimal ReAct). Report pass rate with paired CIs, tokens, dollars and wall-clock per solved task.
- **Build on**: [Harbor](https://github.com/harbor-framework/harbor), [TB 2.0 dataset](https://huggingface.co/datasets/harborframework/terminal-bench-2.0).
- **Risk**: Docker image builds and agent token spend. Keep tasks short; check arm64 compatibility on Macs (the HAL harness notes arm64 issues for SWE-bench Mini — [hal-harness](https://github.com/princeton-pli/hal-harness)).

#### Idea 9: Sandbox backend parity tester
- **Gap**: the same agent and tasks can score differently across sandbox backends. No systematic parity check was found.
- **Evidence**:
  - OpenHands scored 30/50 on Modal vs 39/50 locally — [OpenHands#140](https://github.com/OpenHands/benchmarks/issues/140).
  - Isolation models differ (Firecracker, gVisor, containers), and Modal's engine is closed-source — [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026).
  - Inspect can target Docker, Modal, Daytona and E2B — [inspect_sandboxes](https://github.com/meridianlabs-ai/inspect_sandboxes).
- **Minimal demo**: run identical deterministic probe tasks (no LLM, scripted actions) plus 10 agent tasks on Docker and one cloud sandbox via inspect_sandboxes. Diff the environment fingerprints (CPU arch, network, timeouts, filesystem, tool versions) and outcomes.
- **Risk**: needs cloud sandbox free tier or credits, not only model API credits.

#### Idea 10: Nondeterminism flip-rate profiler and epochs recommender
- **Gap**: temperature 0 is non-deterministic on hosted endpoints, and teams lack a cheap way to measure per-item flip rates and decide how many epochs they need.
- **Evidence**:
  - Batch-invariance nondeterminism, with the advice to "design for a measured flip rate" — [TianPan](https://tianpan.co/blog/2026/06/30/temperature-zero-is-not-determinism).
  - Prediction noise is greater than data noise — [arXiv 2512.21326](https://arxiv.org/abs/2512.21326).
  - Inspect supports epochs and reducers but offers no guidance on how many — [Inspect metrics](https://inspect.aisi.org.uk/metrics.html).
- **Minimal demo**: K = 5–10 repeats at T = 0 and default T on 200 items across 4–6 endpoints. Report per-endpoint flip rate, unstable-item list, prediction vs data noise split, and recommended epochs for a target MDE. This pairs well with Idea 3.

#### Idea 11: Statistically principled eval-CI GitHub Action for model-version bumps
- **Gap**: open-source eval CI mostly uses fixed thresholds. Significance-gated CI is described mainly for a commercial product (Braintrust), and pass^k is not reported by name anywhere reviewed.
- **Evidence**: Braintrust computes significance on PRs, LangSmith reportedly does not gate, and none reports pass^k — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/braintrust-vs-agent-eval-platforms/).
- **Minimal demo**: a GitHub Action that, on a PR changing a model ID or prompt, runs an Inspect task on the old and new configs. It uses paired sequential testing (Idea 4) and comments the paired CI, pass^k and cost delta. It fails only on a statistically significant regression beyond a margin.
- **Build on**: Inspect, errorbars, promptfoo or DeepEval as the test runner (MIT and OSS; ownership changes noted in section 1).

#### Idea 12: Eval cost and budget planner
- **Gap**: cost is underreported or mis-counted, and teams lack a pre-run estimate of dollars, time and rate-limit throughput linked to the statistical power they will get.
- **Evidence**:
  - HAL spent about $40k on 21,730 rollouts — [arXiv 2510.11977](https://arxiv.org/abs/2510.11977).
  - Double-counted cost columns — [arXiv 2611.04399](https://arxiv.org/abs/2611.04399).
  - Harnesses vary tokens 40× — [arXiv 2607.22585](https://arxiv.org/pdf/2607.22585).
- **Minimal demo**: given a model list, benchmark, epochs and concurrency, it pilots 20 items to estimate the token distribution. It projects dollars and wall-clock under the provider's rate limits, and outputs the n and epochs needed for a target MDE. This is a natural front-end to Ideas 3 and 4.

**Suggested ranking for 3 people in 6 hours** (judgment, not sourced):
1. Idea 1, provider verifier: strongest evidence and a clear visual result.
2. Idea 2, instrument linter: cheapest; a real finding on public logs is likely.
3. Ideas 3 and 10 combined: stats core reusable by the others.
4. Idea 6, scanner pack: a demo needs hand-labeling time.

Ideas 8 and 9 have the highest execution risk (Docker, sandboxes, agent spend).

### Gaps
- **Public log access**: I did not confirm that HAL's 2.5B-token logs and Epoch's Inspect logs are easily downloadable in bulk today, or under what license. Check this before choosing Ideas 2, 3 or 6.
- **OpenRouter routing**: OpenRouter's current provider-pinning and quantization-filter parameters were not verified this session (Idea 1 depends on them). Alternatively, call providers' native endpoints directly.
- **Logprob support**: which endpoints currently return logprobs (needed for Idea 5's LT variant) was not verified.
- **Existing hackathon projects**: whether any of these exact tools already exist as recent OSS projects beyond the cited repos was not exhaustively searched. Quickly check GitHub before committing.
