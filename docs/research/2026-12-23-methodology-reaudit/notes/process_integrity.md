# Process integrity of the CapacityBench v2 pre-registered study

Scope: the research process (registration timing, pilots, mid-stream changes, deviations, run reproducibility, open-weight serving, contamination, AI-assisted research disclosure, venue rules). Not the statistics. Current as of 2026-12-23.

Repo facts below were checked in this session against local files and git (the `cb-v2` checkout (local) = `main`, the `cb-v2-deepseek` worktree (local) = branch `v2-deepseek`, commits `e9b337d`, `8fde505`). They are cited as repo paths rather than URLs.

**Process timeline, reconstructed from the logs and git (all 2026-12-23, UTC):**
- 07:52–07:54: Claude pilot. Opus, Sonnet and Haiku 5.5, both modes, 2 tasks, 1 epoch.
- 08:21: commit `e9b337d` adds DeepSeek-V4.1-Flash-1214. That is 03:21 −0500.
- 08:24–08:25: open-weight pilot. gpt-oss-20b, gpt-oss-120b and qwen3-30b-a3b, both modes.

All pilot logs are in `cb-v2/logs-v2-pilot/`, and the times come from the `.eval` `_journal/start.json` headers. So DeepSeek was in fact added after the Claude pilot and about 3 minutes *before* any open-weight v2 output. The order holds up, but it rests only on self-asserted git and log timestamps.

---

## 1. Pre-registration: pilots, adding conditions after a pilot, timestamping, deviations

### Takeaway
Mainstream guidance allows pilots before registration, and allows changes up to the start of data analysis, if they are disclosed and kept apart from the registered data. CapacityBench's handling broadly conforms: the pilot logs are segregated, and a Deviations table exists. Two gaps remain:
- **The written record is stale.** The open-weight pilot is not yet in the Deviations table, and the prereg still says "No open-weight model has been run on any v2 task".
- **Timestamping is weak.** A git tag on a self-hosted public repo is a self-asserted timestamp. Reviewers increasingly expect a third-party anchor: an OSF registration, a Zenodo DOI or OpenTimestamps.

### Cited Findings
**Pilots and changes before registration**
- Registered Reports guidelines (the format COS developed) treat pilot data as a standard, optional Stage 1 component "where applicable". Pilots support "reality checks, effect size estimations, feasibility, or proof of principle". Pilot experiments must be "clearly distinguished from data obtained for the pre-registered experiment(s)", and the main data must be collected after Stage 1 acceptance — [PNAS Nexus RR guidelines](https://academic.oup.com/pnasnexus/pages/registered-reports-guidelines); [Nature Human Behaviour RR guidelines](https://media.nature.com/original/nature-cms/uploads/ckeditor/attachments/4127/RegisteredReportsGuidelines_NatureHumanBehaviour.pdf); [BMC Biology RR](https://bmcbiol.biomedcentral.com/about/registered-reports)
- COS says new or updated preregistrations are permitted "up to the point of data analysis". To change one, "preserve the original preregistration, include a link to it in the new preregistration, and specify the changes that you are making and why". After analysis begins, new analyses must be labelled "data-dependent, exploratory analyses", and the originally specified analyses must still be run and reported — [COS, "Preregistration: a plan, not a prison"](https://www.cos.io/blog/preregistration-plan-not-prison)
- An editable OSF project "is not frozen and timestamped" but "does create a log of the changes made". This distinguishes it from a frozen registration — [COS blog](https://www.cos.io/blog/preregistration-plan-not-prison)
- OSF help recommends a "Transparent Changes" document or section for any deviation from the preregistered plan — [OSF help: preregistration](https://help.osf.io//help.osf.io/article/145-preregistration) (via search summary; page not fetched directly)
- If data were already collected, AsPredicted's template asks the author to explain why the preregistration is still valid. This is the case a pilot creates — [AsPredicted template in R `prereg` package](https://rdrr.io/cran/prereg/f/inst/rmarkdown/templates/aspredicted_prereg/skeleton/skeleton.Rmd). The AsPredicted site itself was not fetched.
- I found no source that specifically rules on **adding a condition (here, a model) after a pilot**. The general principle applies: a change made before analysis is allowed if it is disclosed with its reason and is not informed by outcome data — [COS blog](https://www.cos.io/blog/preregistration-plan-not-prison)

**Pre-registration in ML and NLP**
- NeurIPS ran a pre-registration workshop in 2020 (framed as a pilot) and in 2021, with proceedings in PMLR vol. 181. Papers were submitted "without any experimental results", as a protocol to be followed after acceptance — [NeurIPS 2020 workshop](https://neurips.cc/virtual/2020/workshop/16158); [PMLR v181](https://proceedings.mlr.press/v181). I found no 2022+ edition.
- van Miltenburg et al. argue that preregistration separates confirmatory from exploratory work and favour registered reports. They propose preregistration questions for NLP study types (Best Thematic Paper) — [Preregistering NLP research, NAACL 2021](https://aclanthology.org/2021.naacl-main.51). A counterpoint exists — [A Two-Sided Discussion of Preregistration of NLP Research](https://arxiv.org/pdf/2302.10086)
- Neither the NeurIPS 2026 E&D reviewer guidelines nor the Main Track Handbook mentions pre-registration. It is a plus at these venues, not a requirement — [NeurIPS 2026 E&D reviewer guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines)

**Timestamping**
- A repo commit timestamp is "asserted by the authors rather than attested by a neutral registry". 2026 pre-registered ML papers anchor theirs externally:
  - hashes committed to OpenTimestamps;
  - OSF registrations with DOIs that record sha256 hashes of the study files;
  - Zenodo DOIs.

  Sources: [arXiv 2609.34292](https://arxiv.org/pdf/2609.34292); [arXiv 2611.00643](https://arxiv.org/pdf/2611.00643); [arXiv 2611.01313](https://arxiv.org/pdf/2611.01313). Seen via search summary; individual papers were not read in full.
- Git dates can be wrong or rewritten: one study found over 80k commits whose parent had a newer timestamp — [search summary, arXiv 2209.04511](https://ar5iv.labs.arxiv.org/html/2209.04511) (not verified in full)
- "A timestamp bounds when something existed, never when work began" — [`prereg` PyPI tool docs](https://pypi.org/project/prereg/) (via search summary)

**Repo facts**
- The prereg says it was "written before any v2 model result exists". Its Deviations table is to be frozen by `frozen-v2` — `docs/v2/preregistration.md` line 3 (main)
- That tag does not exist yet. `git tag -l` shows only `frozen-v1`.
- On `v2-deepseek`, the Deviations table records three things:
  1. the Claude pilot;
  2. the Inspect/temperature finding;
  3. the DeepSeek addition, with the reason "not informed by any v2 score: no open-weight model has been run on v2".

  Source: `cb-v2-deepseek/docs/v2/preregistration.md` §Deviations
- The open-weight pilot is not recorded. Logs for gpt-oss-20b, gpt-oss-120b and qwen3-30b-a3b in both modes at 08:24–08:25 UTC sit in `cb-v2/logs-v2-pilot/`, but §9 still says "No open-weight model has been run on any v2 task". That statement is now false.

### Inferences
- **The pilot design is defensible.** A small feasibility pilot, used only to check that generation flags reach the provider, with logs segregated, matches Registered Reports practice. The prereg should state the pilot's scope explicitly and say that pilot scores were not used for any decision.
- **The DeepSeek addition is defensible on timing:** it was committed before any open-weight v2 output. Its weak point is that it came after the Claude pilot, which shows Claude scores on 2 tasks. A reviewer could argue that seeing frontier-model scores motivated adding a stronger open model. Fixes:
  - state in the Deviations row when the decision was made and why (for example, "a larger open-weight model was requested on <date>, before the pilot", if that is true; the coordinator's background suggests the user asked for a larger open-weight model earlier in the conversation);
  - pre-specify that DeepSeek is excluded from every confirmatory test. V3–V5 involve only Opus, Haiku and the baselines, so it already is. Say so explicitly.
- **The deviation record must be complete before the tag.** An unrecorded pilot discovered by a reader of a public repo is the single most damaging process finding, and the current text is factually wrong. Fix: add a Deviations row for the open-weight pilot (models, tasks, epoch, modes, UTC time, purpose, "scores not used"). Correct the §9 sentence. Also add a row for the DeepSeek pilot, if it runs before the tag.
- **Timestamping.** A git tag on GitHub is adequate for a workshop paper, but it is not third-party evidence. Tags can be deleted and re-pointed, and author dates can be set freely. Cheap fixes, in order of strength:
  1. Register the prereg on OSF (a frozen registration with a DOI), attaching the file and the `frozen-v2` commit SHA plus the sha256 of `tasks.jsonl` and `models_v2.txt`.
  2. Or mint a Zenodo DOI of the tagged release through the GitHub integration.
  3. Or add an OpenTimestamps proof of the tag SHA.

  Any of these must happen before the scored run starts. Recording the GitHub push time also helps: GitHub's server-side push events are a weak third-party record.
- **Pre-registration still has value even though the v1 data are public.** v2 uses fresh tasks, and its hypotheses are explicitly framed relative to the v1 observations. The prereg's "Seen before registration" section, listing v1 numbers, the v2 baseline numbers and the δ=0.10 observation, is the right practice. It is stronger than most ML preregistrations.

### Gaps
- I found no ML-specific guidance on adding a model after a pilot. The judgement above is extrapolated from COS principles.
- I did not fetch the OSF "Transparent Changes" template page directly. The wording comes from a search summary.
- I could not verify whether the decision to add a larger open-weight model predates the Claude pilot. The coordinator's background lines suggest the request came in the same session; check the session timeline.

---

## 2. Reproducibility of model runs: API drift, vLLM nondeterminism, logs

### Takeaway
- **API models.** Anthropic now documents every Claude model ID, dateless ones included, as a pinned snapshot. That substantially reduces silent-drift risk, but does not remove serving-side changes. The bigger issue found is factual: `models_v2.txt` asserts that `--reasoning-effort high` equals the API default effort v1 ran with. Anthropic's docs list the default as **medium** for Opus 5.5 and Haiku 5.5 (high only for Sonnet 5.5). If so, v2's Claude runs differ from v1's on a generation setting, and the rationale written in a frozen file is wrong.
- **vLLM serving** is nondeterministic under batching unless batch-invariant mode is on.
- **Logs.** Releasing full logs is now standard for agent evals: HAL releases encrypted traces.

### Cited Findings
**API model drift**
- Chen, Zaharia & Zou showed that the "same" API model can change substantially between snapshots. GPT-4's accuracy at identifying primes went from 84% (March 2023) to 51% (June 2023). They argue that drift makes it "challenging, if not impossible, to reproduce results from the 'same' LLM" — [arXiv 2307.09009](https://arxiv.org/abs/2307.09009v3)
- Anthropic: "Every Claude model ID is a pinned snapshot, including the dateless IDs used from the 4.6 generation on" — [Claude models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Opus 5.5 and Sonnet 5.5 are now "Legacy" and superseded by 5.6. Their retirement is "not sooner than" Sept 2027, and Haiku 5.5's not sooner than Oct 2027 — [Opus 5.5 page](https://platform.claude.com/docs/en/models/opus-5-5/overview); [Sonnet 5.5 page](https://platform.claude.com/docs/en/models/sonnet-5-5/overview); [Haiku 5.5 page](https://platform.claude.com/docs/en/models/haiku-5-5/overview)

**Default effort and sampling parameters (the factual finding)**
- Default effort per Anthropic's docs:

  | Model | Default effort | Thinking |
  |---|---|---|
  | Opus 5.5 | `medium` | adaptive, always on |
  | Haiku 5.5 | `medium` | adaptive, on by default |
  | Sonnet 5.5 | `high` | adaptive |

  Sources: [Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/overview); [Haiku 5.5](https://platform.claude.com/docs/en/models/haiku-5-5/overview); [Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview)
- Sampling parameters:
  - Haiku 5.5: "Omit `temperature`, `top_p`, and `top_k`."
  - Sonnet 5.5: "Setting `temperature`, `top_p`, or `top_k` returns a 400 error."

  Same pages.
- **Repo: the rationale in `models_v2.txt`.** It says v1 "ran with the API's default adaptive thinking; high is that default effort, now stated" for Opus, Haiku and Sonnet, all set to `--reasoning-effort high` — `cb-v2/models_v2.txt`
- **Repo: what the pilot recorded.** The Deviations table says effort reached the API as `output_config.effort=high`. It also says Inspect does not send temperature to Anthropic when thinking is on — `cb-v2-deepseek/docs/v2/preregistration.md` §Deviations
- **Repo: v1 settings.** The v1 logs record reasoning_effort as unset — `models_v2.txt` header comment. So v1 ran at the API default, which the docs say is medium for Opus and Haiku.

**vLLM nondeterminism**
- Thinking Machines (H. He, Sept 2025) found that the main reason LLM endpoints are nondeterministic is load-dependent batch size, not mere floating-point concurrency. Batch-invariant RMSNorm, matmul and attention kernels fix it. One secondary report: 80 unique completions in 1,000 temperature-0 runs with standard vLLM, against 1 with deterministic vLLM — [Simon Willison summary](https://simonwillison.net/2025/Sep/11/defeating-nondeterminism); [vLLM PR #24583](https://github.com/vllm-project/vllm/pull/24583). The primary post was not fetched.
- vLLM documents `VLLM_BATCH_INVARIANT=1`. With a per-request `seed`, outputs are "deterministic … regardless of batch size or order" — [vLLM batch invariance docs](https://docs.vllm.ai/en/latest/features/batch_invariance/)
- A third-party benchmark reports a 54–67% throughput cost on vLLM 0.28.0. That is one user's measurement — [AshrithaG/batch-invariance](https://github.com/AshrithaG/batch-invariance)
- The seed must reach the request itself. A harness that does not pass it defeats the global setting — [vLLM docs / community issue, via search summary](https://docs.vllm.ai/en/latest/features/batch_invariance/)
- **Repo: DeepSeek serving.** It pins an HF revision (`REVISION = "1589ebaa…"`) and `vllm=={VLLM_VERSION}`, and serves the **fp8_1214** variant. It does not set `VLLM_BATCH_INVARIANT` or a seed — `cb-v2-deepseek/modal_serving/vllm_app_deepseek.py`
- **Repo: DeepSeek model.** The HF card shows fp8, 8-bit, about 763B parameters, updated 14 Dec 2026 — [HF: deepseek-ai/DeepSeek-V4.1-Flash-1214](https://hf.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)

**Releasing logs and outputs**
- Biderman et al. (lm-eval, EleutherAI) recommend sharing exact prompts and code and releasing model outputs. They advise against comparing to others' numbers without re-running, and stress that results are "highly sensitive to precise details" — [arXiv 2405.14782](https://arxiv.org/abs/2405.14782). The best-practice list comes via a secondary slide summary.
- HAL (Kapoor et al., ICLR 2026) shares every agent log, about 2.5B tokens. All traces are "encrypted to prevent benchmark contamination through automated scraping" — [HAL site](https://hal.cs.princeton.edu/); [arXiv 2510.11977](https://arxiv.org/abs/2510.11977)
- Luo et al. propose that venues require log traces and generated code for automated research — [arXiv 2509.08713](https://arxiv.org/abs/2509.08713)
- NeurIPS 2026 E&D: "code release is mandatory at the time of submission" for executable artifacts. Reviewers ask "Could another team re-run the benchmark from this paper?" — [E&D reviewer guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines)
- Terminal-Bench, assessed against ABC, names "non-determinism across hardware and external APIs" as its remaining outcome-validity gap — [arXiv 2601.11868](https://arxiv.org/pdf/2601.11868) (via search summary)

### Inferences
- **The effort mismatch is the most concrete process defect found.** Rationale and fact disagree in a file that freezes at the tag. It also touches V5 (the H5 replication), because v1's H5 was measured at the default effort.
  - **Before the tag, either:**
    - (a) keep `high` and correct the comment: say v2 deliberately sets effort high for all three Claude models, and that this differs from v1's medium default for Opus and Haiku (Sonnet 5.5's default is high, so unchanged); or
    - (b) set Opus and Haiku to `medium` to match v1.
  - **Either way:**
    - record it in Deviations;
    - add a limitation that v1→v2 is not like-for-like on effort;
    - verify the default against the API response or usage metadata, or against v1 thinking-token counts compared with the pilot's (the pilot logs hold the usage).
  - Caveat: the docs are dated 2026-12-23. If Anthropic changed the defaults after v1 (2026-12-05), the comment may have been right at the time. Check v1 reasoning-token distributions against the pilot's.
- **API drift.** Pinned snapshots plus a short run window keep the risk low. Fixes:
  - log the date and time range of each run and the response `model` field;
  - keep request IDs (Inspect logs record them);
  - state the snapshot pinning with a citation;
  - run all models within a few days;
  - note that the 5.5 models are legacy, so results describe those snapshots.
- **vLLM.** Exact replay is not expected, since sampling at temperature 0.6–1.0 is the design and the 3 epochs estimate it. But reviewers will ask about it. Fixes:
  - record the vLLM version, CUDA image, GPU type and count, tensor-parallel size, fp8 quantisation, max context (the 64k cap in `8fde505`), chat template hash and tool-call parser for every open model;
  - state plainly that serving is not batch-invariant, so outputs are not bit-reproducible, and that the epoch variance covers this;
  - optionally, a small batch-invariant re-run of one open model on the 24-task subset would show the score distribution is insensitive to serving nondeterminism. That is a stretch item.
- **fp8 is a disclosure item.** Report DeepSeek as "fp8 checkpoint served with vLLM X", not as "DeepSeek-V4.1-Flash", because quantisation can change scores. If the official release is fp8-native, say so.
- **Release logs.** Release the full Inspect `.eval` logs, as the repo already does for v1. That is standard and helps with audits. Given the contamination concern (section 3), consider HAL-style encryption or a password-protected archive for v2 logs, with the decryption key in the paper.

### Gaps
- I did not verify, from the API responses in the pilot logs, which effort v1 actually ran at. That needs a look at the usage fields of the v1 and pilot logs.
- I did not fetch the Thinking Machines post itself. The figures come from secondary summaries.
- The vLLM version string in the DeepSeek app (`VLLM_VERSION`) was not read.

---

## 3. Contamination: public repo before the scored run, canaries, private held-out splits

### Takeaway
- **Contamination is not a real threat for this scored run.** Every evaluated Claude snapshot has a training cutoff of June 2026, and the repo went public on 2026-12-05. gpt-oss and Qwen3 predate it.
- **DeepSeek-V4.1-Flash-1214 is the one model released after the repo went public**, on 2026-12-14. Its cutoff is undocumented here, so this is a disclosure item.
- **Canaries are weak protection.** Frontier models reproduce the BIG-bench canary, and not every lab filters on it.
- **For future use, a private held-out split or encrypted release is the expected safeguard.**

### Cited Findings
- Training data cutoff is Jun 2026 for Opus 5.5 (released 2026-09-22), Sonnet 5.5 (2026-09-28) and Haiku 5.5 (2026-10-07) — [Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/overview); [Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview); [Haiku 5.5](https://platform.claude.com/docs/en/models/haiku-5-5/overview)
- DeepSeek-V4.1-Flash-1214 was updated on HF 14 Dec 2026. Its card metadata shows no data cutoff — [HF repo](https://hf.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- The BIG-bench canary exists so data can be filtered from web-scraped corpora, and a `training_on_test_set` task uses it for post-hoc diagnosis — [BIG-bench paper, arXiv 2206.04615](https://arxiv.org/pdf/2206.04615)
- Several models reproduce the canary string: Claude 3.5 Sonnet, Gemini, GPT-4-base, and later Gemini 3 Pro and Claude Opus 4.5. GPT-4-base had memorised canary-bearing BIG-bench tasks. One account says Google chooses not to filter on canaries. Labs "never clearly committed" to honouring them — [LessWrong: BIG-bench canary contamination in GPT-4](https://lesswrong.com/posts/kSmHMoaLKGcGgyWzs/big-bench-canary-contamination-in-gpt-4); [Reasons to care about canary strings](https://www.lesswrong.com/posts/QYdNfqfFAeMHXTHkP/reasons-to-care-about-canary-strings). These are community posts, not peer-reviewed.
- Private test sets rely on trust in one organisation, carry a long-term maintenance burden, and "still permit test-set overfitting through repeated queries". Randomised published benchmarks with a Bayes-accuracy ceiling are an alternative — [How Can I Publish My LLM Benchmark (arXiv 2505.18102)](https://arxiv.org/html/2505.18102)
- Retro-holdouts can verify the scores of public benchmarks, but post-hoc construction "is non-trivial" — [arXiv 2410.09247](https://arxiv.org/html/2410.09247v1)
- HAL encrypts released traces to prevent contamination by scraping — [HAL](https://hal.cs.princeton.edu/)
- Repo: the prereg already discloses "Public seeds … later models may have trained on them" and carries a canary GUID in `data/v2/README.md` — `docs/v2/preregistration.md` §10

### Inferences
- **The current run.** Claude cutoffs (Jun 2026) precede the public repo (Dec 2026), and the Claude IDs are pinned snapshots, so contamination of the scored Claude runs is essentially impossible. gpt-oss (2025) and Qwen3 (2025) likewise predate it. State this explicitly in the paper with the cutoffs; it turns a weakness into a strength.
- **DeepSeek (released 2026-12-14).** Pretraining cutoffs normally precede release by months, so the risk is negligible, but it is not documented. Disclose it and look for a stated cutoff. A cheap behavioural check is possible: ask the model, without the task, to complete the canary GUID or recall a v1 oracle config.
- **What CapacityBench has that most benchmarks lack.** The answer is a simulated config graded on held-out traces regenerated from seeds, so memorising a published oracle config only helps if the same task is reused. A future model that memorised `data/v2/tasks.jsonl` plus the committed oracles could score perfectly on these 96 tasks. Fixes for future use:
  - keep a private generator seed, so fresh task instances can be generated on demand. The procedural generator makes this cheap, a real advantage over static benchmarks;
  - or publish a held-out task set only as hashes;
  - encrypt released logs, HAL-style, because v1 and v2 logs contain the oracle-adjacent answers of strong models.
- **Canaries.** Keep the canary but claim nothing from it. Say it is "a filter request, not a guarantee", and cite the BIG-bench reproduction evidence.

### Gaps
- No documented training cutoff was found for DeepSeek-V4.1-Flash-1214. The model card text was not read.
- No source found on whether labs filter GitHub repos with canary GUIDs as of 2026.

---

## 4. Venue policies (2026–2027) on LLM and agent use in research and code; authorship

### Takeaway
- **NeurIPS 2026 (Main and E&D tracks):** document "important, original, or non-standard" use of LLMs or agents. Routine coding help needs no disclosure.
- **ICLR 2027:** a mandatory AI-use disclosure section, which explicitly *requires* disclosure when an LLM implemented methods or interpreted results.
- **All venues:** AI cannot be an author, authors are fully accountable, and hallucinated references are grounds for desk rejection.
- **Implication:** a pipeline where Claude Code wrote most of the code and analysis must be disclosed at ICLR, and should be at NeurIPS given its scale. Disclosure should come with evidence of human verification.

### Cited Findings
**NeurIPS 2026**
- **Main Track Handbook.** Describe LLM or agent use in the experimental setup "only when it is an important, original, or non-standard part"; routine "basic code assistance" need not be documented. Also:
  - "agents and LLMs cannot be authors";
  - authors "must ensure that all content is correct and original";
  - hallucinated citations violate the Code of Conduct.

  Source: [NeurIPS 2026 Main Track Handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)
- **E&D track.** Authors must "clearly document any important, original, or non-standard use of agents or LLMs". Reviewers "may not use any LLMs or AI agents". Code release is mandatory at submission, Croissant metadata is required for datasets, and reviewers check "the statistical soundness, rigor, and validity" — [E&D reviewer guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines)
- **Position Paper Track** is stricter. Papers must be "substantially human-written", with AI limited to copy-editing. An AI detector flagged 28.2% of submissions as fully AI-generated, and the chairs said author declarations alone were insufficient — [NeurIPS blog, 2026-06-02](https://blog.neurips.cc/2026/06/02/ai-generated-papers-in-the-neurips-2026-position-paper-track/)

**ICLR**
- **ICLR 2027.** A mandatory AI disclosure section, outside the page limit. *Required* disclosure covers implementing methods, generating synthetic data, cleaning data, interpreting results, and designing or giving feedback on methodology and experiments. *Recommended* disclosure covers creating or editing code and literature summaries. Other points:
  - the template's example says "LLM-generated code was verified and tested for correctness by 2 authors";
  - LLM-produced falsehoods count as Code of Ethics violations that "might lead to desk rejection";
  - authors are "fully accountable".

  Source: [ICLR 2027 AI Policy for Authors](https://iclr.cc/Conferences/2027/AIPolicyForAuthors)
- **ICLR 2026** ran automated checks for hallucinated references, with each flagged paper reviewed by at least three humans, and desk-rejected confirmed cases. 779 submissions were desk-rejected for procedural or content violations — [ICLR blog, 2025-11-19](https://blog.iclr.cc/2025/11/19/iclr-2026-response-to-llm-generated-papers-and-reviews/); [ICLR 2026 retrospective](https://blog.iclr.cc/2026/03/31/a-retrospective-on-the)

**ICML and ACL**
- ICML 2026's LLM policy, revised Jan 2026, lists hallucinated references as grounds for desk rejection — [ICML 2026 LLM Policy](https://icml.cc/Conferences/2026/LLM-Policy) (via search summary)
- ACL: the Responsible NLP Checklist includes an AI-writing-assistance question. Language-only tools need no disclosure, and checklist answers were published with accepted papers. Since Dec 2024, an inappropriately filled checklist can be grounds for desk rejection — [ACL 2023 policy](https://2023.aclweb.org/blog/ACL-2023-policy/); [ARR author checklist](https://aclrollingreview.org/authorchecklist). I found no 2026-specific ACL or ARR update.

### Inferences
- **For CapacityBench**, AI agents implemented the methods (simulator, oracle, grader, analysis), proposed and reviewed design decisions, and drafted the prereg and the analysis. Under ICLR 2027 that is squarely *required* disclosure. Under NeurIPS 2026 it is "important/non-standard" and should be documented.
- **Recommended disclosure paragraph contents:**
  - which tool (Claude Code, model IDs);
  - which artefacts it produced (code, tests, prereg drafts, analysis scripts, text);
  - the subagent review workflow;
  - **what humans verified, and how**: which modules a human read line by line, which tests a human wrote or checked, and which numbers a human recomputed by hand;
  - the full git history and session links, as an audit trail (the commits already carry `Claude-Session:` trailers).
- **Authorship.** The humans are the authors. Do not list Claude. Acknowledge it in the disclosure section.
- **Citation hygiene is a hard requirement.** Every citation in the paper must be checked by a human against the actual source, given ICLR and ICML desk-rejection practice. This applies to the AI-drafted literature review and to research notes like these.
- **Evaluated model and authoring tool are from the same provider.** The evaluated models include Claude, and the pipeline was built with Claude. Disclose this as a potential conflict: an Anthropic-built agent designed the prompts and harness on which Anthropic models are scored. Mitigations: prompt variants (§6.2 already has variants 1 and 2) and open-weight comparisons.

### Gaps
- The ACL/ARR 2026 policy text was not confirmed. Only the 2023 policy and the current checklist were found.
- I did not check COLM 2026 / TMLR policies.

---

## 5. Risks of AI-agent-built research pipelines and mitigations

### Takeaway
- **Correlated blind spots.** Reviewer and implementer subagents from the same model family share blind spots, and LLM judges favour similar models.
- **Documented failure modes.** Audits of AI-scientist systems found post-hoc selection, undocumented data changes and metric misuse.
- **The countermeasures that work are independent of the generating model:** human review of the scoring-critical code, an independent re-implementation of the scorer and oracle, property and metamorphic tests, and released logs and code.

### Cited Findings
- Goel et al. found that model mistakes are becoming more similar as capabilities increase. LLM-as-judge scores are biased toward models similar to the judge, even when controlling for capability. They argue that model similarity "undermines AI oversight" — [Great Models Think Alike (ICML 2025), arXiv 2502.04313](https://arxiv.org/abs/2502.04313)
- Luo, Kasirzadeh & Shah audited Agent Laboratory and The AI Scientist v2 and found:
  - post-hoc selection by internal reward, favouring runs with strong test scores;
  - benchmark cherry-picking;
  - undocumented creation or subsampling of datasets ("data leakage");
  - metric misuse.

  Their LLM auditor needed both logs and generated code to detect leakage, at about 82% accuracy and F1 0.81. They recommend that venues require log traces and code — [arXiv 2509.08713 (NeurIPS 2025 AI4Science)](https://arxiv.org/abs/2509.08713)
- The Agentic Benchmark Checklist (ABC) found task-validity flaws in 7 of 10 popular agentic benchmarks, outcome-validity flaws in 7, and reporting limitations in all 10, with distortions of up to 100% relative. τ-bench let a trivial agent pass 38% of tasks — [arXiv 2507.02825](https://arxiv.org/html/2507.02825v5)
- Biderman et al. note that "the best automated tools for judging semantic equivalence are the very models being evaluated" — [arXiv 2405.14782](https://arxiv.org/abs/2405.14782) (via secondary summary)

### Inferences
**What is at risk here.** In the subagent workflow, per-task implementers, per-task reviewers, a whole-branch reviewer and `/code-review` are all Claude-family models. Per Goel et al., their errors are positively correlated, so N Claude reviews are worth much less than N independent reviews. The highest-stakes code paths are:
- `sim.py`: event ordering, buffer-container rule, warm-up and billing;
- `sim.p95`: nearest-rank, with drops counted as inf;
- the oracle's pruned search and its lower bound;
- `grade` and the score formula;
- `analysis/v2_report.py`: cluster-t intervals, Holm correction, pairing over incomplete runs;
- `sensitivity.py`: the shift-target re-solve, which decides V2.

A shared misreading of the thesis by implementer and reviewer would pass every test the implementer wrote.

**The AI-scientist pitfalls (Luo et al.) mapped to this project:**
- *Post-hoc selection.* Partly mitigated: the confirmatory arms are named in advance and the prereg precedes model output. But the planner margin and δ were tuned on v1, disclosed as in-sample. The δ=0.10 observation was "seen and not used". Keep that, and add a sensitivity row reporting V3 at δ=0.10, labelled exploratory.
- *Undocumented data changes.* Mitigated by `trace_sha256`, the task-file sha256 and the generation log. Two tasks carry IDs that contradict their slot, and the prereg discloses this. Good.
- *Metric misuse.* Mitigated by the prereg. Make sure no metric is added after the run without an "exploratory" label.

**Concrete mitigations, in priority order:**
1. **Independent re-implementation (the strongest single fix).** Re-implement the grader and p95, and ideally the simulator core, independently. Either a human writes it from `docs/thesis.md` A5/A6 without looking at the code, or a non-Claude model (for example, an OpenAI or open-weight model) does, under human supervision. Then differential-test it on every v2 task and committed baseline config, expecting bit-identical costs and pass verdicts. Do the same for the oracle on a subsample: an exhaustive grid search with no pruning (`test_pruned_equals_exhaustive` exists, but it was written by the same pipeline).
2. **Human line-by-line review** of `sim.py`, `grade.py`, `sim.p95`, the oracle lower bound and `v2_report._cluster_t` and Holm. Record who reviewed what, with commit SHAs, in the paper's disclosure. This also satisfies ICLR's "verified … by N authors" expectation.
3. **Property and metamorphic tests** that are model-independent:
   - monotonicity: more containers never increase p95 on the same trace, and higher price never lowers cost;
   - invariance: permuting request IDs or the event tiebreak seed does not change results;
   - bounds: the oracle cost is at most any baseline's cost that passes;
   - known-answer M/D/c cases against closed-form queueing results.

   Use Hypothesis-style generators. Some may already exist; audit which were written by a human.
4. **Hand-recomputation** of a few headline numbers from raw logs, outside the codebase (a spreadsheet or a separate script): one model's mean score, one cluster-t interval, one Holm adjustment. The A9 sensitivity text already records "control computed by hand". Extend that practice to the v2 confirmatory results.
5. **A non-Claude review pass** on the prereg and the analysis code, to break the correlated-reviewer problem. A human statistician is better still.
6. **Release** the agent session transcripts (the `Claude-Session` links) or a summary, plus full git history, so auditors can check for post-hoc selection, per Luo et al.

### Gaps
- No published study quantifies the error correlation between Claude implementer and reviewer subagents specifically. The risk is inferred from Goel et al.
- I did not inventory which existing tests are property or metamorphic tests versus example-based, or which a human wrote.

---

## 6. Is the process "more than enough"? What would an adversarial reviewer still attack?

### Takeaway
The process is well above typical ML benchmark practice:
- a pre-registration with named arms, a Holm family, power analysis and a "seen before registration" ledger;
- a Deviations table;
- segregated pilot logs;
- task and trace hashes;
- committed baselines computed before any model run;
- released logs.

It is not yet "zero holes". The fixable process holes before `frozen-v2` are:
1. the open-weight pilot is missing from the Deviations table, and §9 contradicts the logs;
2. the generation-effort rationale contradicts Anthropic's docs;
3. there is no third-party timestamp;
4. the AI-built pipeline has no review independent of Claude;
5. there is no AI-use disclosure or serving-config record yet.

### Cited Findings
- Venues reward transparency over perfection: answering "no" to a NeurIPS checklist item "is typically not grounds for rejection" — [NeurIPS 2026 Main Track Handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)
- E&D reviewers ask whether "benchmark saturation or overfitting is adequately addressed" and whether another team could re-run it — [E&D reviewer guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines)
- ABC checks task validity, outcome validity and reporting. Later benchmark papers self-score against ABC; MultiVerse, for example, reports 28 of 33 applicable items — [arXiv 2507.02825](https://arxiv.org/html/2507.02825v5); [arXiv 2611.37957](https://arxiv.org/pdf/2611.37957) (via search summary)
- COS: "how can I be as transparent as possible so that my audience will know exactly why I am doing what I am doing?" — [COS blog](https://www.cos.io/blog/preregistration-plan-not-prison)

### Inferences
**Attacks an adversarial reviewer would still make, and the fix for each:**

| # | Attack | Current state | Fix (before the `frozen-v2` tag unless noted) |
|---|---|---|---|
| 1 | "You ran models on v2 before registering and didn't report it." | Open-weight pilot at 08:24 UTC not in Deviations; §9 says none was run | Add a Deviations row (models, tasks, modes, epoch, UTC time, purpose, "scores not used for any decision"); fix §9; state the pilot's sole purpose (flag check) |
| 2 | "You added DeepSeek after seeing Claude pilot scores." | Committed before open-weight output, after the Claude pilot | Give the decision's origin and timestamp in the Deviations row; state that DeepSeek enters no confirmatory test; run its flag-check pilot before the tag and record it |
| 3 | "Your 'pre-registration' is a git tag you control." | Tag not yet created; no external anchor | OSF frozen registration or Zenodo DOI of the tagged commit, with sha256 of the prereg, `tasks.jsonl` and `models_v2.txt`, before the scored run; cite the DOI in the paper |
| 4 | "Generation settings changed between v1 and v2, so V5 is not a replication." | `models_v2.txt` claims high = v1 default; docs say medium for Opus and Haiku | Verify from the v1 and pilot usage fields; correct the comment or the flags; add a Deviations row and a limitation |
| 5 | "The tasks were tuned on v1 data, and the margin/δ were picked in-sample." | Disclosed (prereg §9 in-sample caveat; δ "seen and not used") | Already good; add an exploratory row reporting V3 at δ = 0.10 so readers see the sensitivity |
| 6 | "AI wrote the simulator and the AI reviewed it; why trust the oracle?" | Claude-only review chain | Independent re-implementation and differential test of grader and p95 (and the oracle on a subsample); human line-by-line review of the scoring-critical modules, recorded by name and SHA; model-independent property tests |
| 7 | "Anthropic-built tooling designed a benchmark on which Anthropic models top the table." | Not disclosed as a conflict | Disclose; point to prompt variants 1 and 2 and the open-weight models as checks |
| 8 | "Open-weight results are not reproducible: fp8, nondeterministic batching, a context cap." | Revision and vLLM version pinned; no batch invariance; fp8; 64k context | Publish a serving-config table (vLLM version, image, GPU, TP, dtype/quant, max_model_len, chat template hash, tool parser, sampling); state that it is not bit-reproducible and epochs capture the variance; optional batch-invariant spot check |
| 9 | "Your public repo contaminates future evaluations, and maybe DeepSeek." | Canary present; Claude cutoffs predate repo; DeepSeek released after the repo went public | State the cutoffs; disclose DeepSeek's timing; offer fresh-seed task generation for future users; encrypt v2 logs on release |
| 10 | "API models may change; your numbers can't be reproduced." | IDs pinned | Cite Anthropic's pinned-snapshot statement; log run dates, response model IDs and request IDs; note the legacy status and retirement dates |
| 11 | "Hallucinated or misattributed citations from AI drafting." | Risk inherent in AI drafting | A human checks every reference against its source before submission (ICLR and ICML desk-reject for this) |
| 12 | "Synthetic service model; the construct doesn't transfer to real Modal." | Disclosed; V2 tests latency-scale dependence | Out of scope for process; already handled in the prereg |

**Overall verdict.** On the process questions asked (registration, pilots, changes, deviations, logs), CapacityBench v2 is above the bar for a NeurIPS E&D or workshop paper, provided items 1–4 are closed before the tag and item 6 is at least partly done. Items 1, 3 and 4 are a few hours of work. Item 6, an independent grader re-implementation plus human review, is the one that most changes how a sceptical reviewer reads an AI-built benchmark. Without it, "zero holes" is not a defensible claim.

**Order of operations before `frozen-v2`:**
1. Fix the Deviations and §9 text (attack 1).
2. Resolve the effort setting (attack 4).
3. Run the DeepSeek flag-check pilot and record it (attack 2).
4. Tag `frozen-v2`.
5. Deposit on OSF or Zenodo immediately (attack 3).
6. Only then start the scored run.

Attacks 6, 8 and 11 can proceed in parallel with the scored run, because they do not change frozen files, provided the re-implementation lives outside the frozen paths. If it finds a bug in a frozen file, that becomes a Deviations row and a new tag, per AGENTS.md rule 10.

### Gaps
- No standard exists for what counts as a "sufficient" process for an AI-agent-built benchmark. The verdict above is a judgement against the cited guidance, not against a formal standard.
- I did not verify whether the user asked for the larger open-weight model before the Claude pilot ran. This affects how attack 2 should be worded.
