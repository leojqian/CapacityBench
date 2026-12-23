# Venues, acceptance bars and reviewing standards for CapacityBench (2027 cycle)

Research date: 2026-12-22. "Verified" means read on an official page in this session. "Projected" means extrapolated from a prior year's dates and not yet announced.

## Q1. Main-track options: names, dates, acceptance rates, bars

### Takeaway
The best main-track fit is the NeurIPS 2027 Evaluations & Datasets (E&D) track, the renamed Datasets & Benchmarks track. Its expected full-paper deadline is early May 2027 (projected), it accepted 25.8% in 2026, and its scope now explicitly covers evaluation methodology, negative results, RL environments and data generators. ICLR 2027 is already closed. ICML 2027 (full paper due 22 Jan 2027) is too soon for a substantially expanded version. MLSys 2027 is closed; MLSys 2028 (about late October 2027, projected) is the systems-flavoured option, with AIOpsLab as precedent.

### Cited Findings
**NeurIPS E&D (formerly D&B)**
- In 2026 the Datasets & Benchmarks track was renamed the "Evaluations & Datasets (E&D) Track". The call says evaluation becomes "an object of scientific study in its own right". — [NeurIPS 2026 E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets); [NeurIPS blog: Introducing the E&D track](https://blog.neurips.cc/2026/03/23/introducing-the-evaluations-datasets-track-at-neurips-2026/)
- In scope: work that analyzes benchmarks, evaluation designs or failure modes, or proposes new protocols. Also new datasets, "data generators and reinforcement learning environments", benchmarks and dataset audits. "Submissions need not introduce a new model or outperform prior work." Negative results are explicitly welcome. The CFP does not mention simulators by name. — [NeurIPS 2026 E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- Review bar: "an equally stringent review as the main conference track". Submissions must "clearly articulate the evaluative role their contribution plays: what claims it supports, under what assumptions, and what limitations apply", and show how the work "meaningfully changes, strengthens, or enables the evaluation of AI/ML systems". — [NeurIPS 2026 E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- 2026 dates: abstract 4 May 2026, full paper (with supplementary material) 6 May 2026, notification 24 Sept 2026. These match the main track. — [NeurIPS 2026 E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- 2026 statistics:
  - 3,757 valid submissions, up about 80% from 2,064 in 2025.
  - 970 accepted (25.8%): 15 orals, 32 spotlights, 923 posters.
  - Acceptance rose with team size. Single-author papers were accepted at 7% in 2026 (5% in 2025).
  - The modal team size shifted from 6 authors to 3–4.

  — [NeurIPS blog: Reflections on the 2026 E&D track (4 Dec 2026)](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/)
- The reflections post does not describe rejection reasons or 2027 changes. It only mentions "detailed reviewing guidelines". — [same](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/)

**ICLR**
- ICLR 2027: abstract 18 Sept 2026, paper 25 Sept 2026, decisions 16 Dec 2026. It is closed. "Datasets and benchmarks" appears only as one item in the topic list, with no separate track. — [ICLR 2027 CFP](https://iclr.cc/Conferences/2027/CallForPapers)
- ICLR 2026 accepted DevOps-Gym, an agent benchmark for DevOps workflows. This is a precedent for systems- and ops-flavoured agent benchmarks at ICLR main track. — [ICLR 2026 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/15e35461247bbd05fa890d384060c847-Paper-Conference.pdf)

**ICML**
- ICML 2027: abstract 14 Jan 2027, full paper 22 Jan 2027 (AoE), via OpenReview. Position papers go to a separate site. Decisions 3 May 2027. — [ICML 2027 CFP](https://icml.cc/Conferences/2027/CallForPapers); [ICML 2027 dates](https://icml.cc/Conferences/2027/Dates)
- ICML 2026: about 23,918 submissions and 6,352 accepted (26.6%). ICML 2025: 12,107 submissions and 3,260 accepted (26.9%). — [ICML 2026 fact sheet](https://media.icml.cc/Conferences/ICML2026/ICML2026_Fact_Sheet.pdf); aggregated in [TechTimes](https://www.techtimes.com/articles/319243/20260628/icml-2026-opens-seoul-next-week-record-23918-submissions-signal-ai-agent-safety-era.htm)
- In 2026, 497 papers (about 2%) were desk-rejected because reciprocal reviewers violated review policies. Reciprocal reviewing is binding on authors. — [same sources](https://www.techtimes.com/articles/319243/20260628/icml-2026-opens-seoul-next-week-record-23918-submissions-signal-ai-agent-safety-era.htm)

**MLSys**
- MLSys 2027: paper deadline 30 Oct 2026 (official listing 2:00 PM PDT; some trackers say 20:00 UTC). It is closed. Notifications 28 Feb 2027. Conference in Bellevue, WA, 21–25 June 2027. Research and industry tracks; authors cannot switch track after the deadline. — [mlsys.org](https://mlsys.org); [mldeadlines MLSys 2027](https://mldeadlines.com/conference/mlsys-2027/)
- MLSys 2026 added an industry track, reviewed on "impact, technical quality, clarity, lessons and experiences from building real-world systems" rather than novelty. — [MLSys 2026 industrial-track CFP](https://mlsys.org/Conferences/2026/CallForIndustrialTrackPapers)
- AIOpsLab (Microsoft Research and UIUC) appeared at MLSys 2025. It is an agent benchmark for cloud operations: 48 problems, 4 agents, and live microservice deployments (from DeathStarBench) with fault injection and workload generation. — [Microsoft Research](https://www.microsoft.com/en-us/research/publication/aiopslab-a-holistic-framework-for-evaluating-ai-agents-for-enabling-autonomous-cloud); [arXiv 2501.06706](https://arxiv.org/abs/2501.06706)

**COLM**
- COLM 2027 has no official dates. One third-party tracker estimates a full-paper deadline of 31 March 2027, with the conference in October 2027. COLM 2026 had its abstract due 26 March 2026 and its paper due 31 March 2026, with notifications 8 July 2026. — [COLM 2026 announcement](https://groups.google.com/g/colm-announcements/c/2oPngEGMeMc); [mldeadlines COLM](https://mldeadlines.com/conference/colm/)

**Systems venues**
- SoCC 2027 has no call yet. SoCC 2026 had its abstract due about 7 July 2026, its paper due 14 July 2026, and was held in Singapore around 18 Nov 2026. These dates come from a third-party tracker. — [PaperPilot SoCC 2026](https://www.getpaperpilot.com/deadlines/socc-2026.html)
- I did not verify EuroSys, ATC or Middleware 2027 calls.

### Inferences
- **Recommended main-track target: NeurIPS 2027 E&D, deadline about early May 2027 (projected).** The 2026 reframing suits CapacityBench's actual strengths better than the old D&B framing did:
  - an exact oracle;
  - pre-registered hypotheses with honest negative results (4 of 6 not supported);
  - a sensitivity analysis showing that the model ranking is fragile.

  The "articulate claims, assumptions, limitations" requirement rewards the kind of disclosure the project already does. A paper framed as "what does a cost-optimal oracle reveal about agent capacity-planning evaluation, and how fragile are rankings to simulator assumptions" fits the new scope. "Yet another agent benchmark" fits it less well.
- **The bar is main-track level (about 26%) and submissions nearly doubled.** Acceptance also correlates with team size. A small student team with a one-day artifact is at a disadvantage unless it is substantially expanded.
- **ICML 2027 (22 Jan) is about 4 weeks away.** That is not enough time to fix the main weaknesses: synthetic latency profiles, one real calibration run, and 24 tasks. I don't recommend it.
- **MLSys 2028 (projected about late Oct 2027) is plausible only with real-hardware grounding.** That would need measured latency profiles and multiple real Modal runs validating simulator fidelity. AIOpsLab sets the precedent for live deployments rather than simulation-only work.
- **ICLR 2028 (projected about late Sept 2027) is a fallback** if NeurIPS E&D rejects.
- **Classic systems venues (SoCC, EuroSys, ATC, Middleware) are a poor fit for an "LLM benchmark" paper.** They typically expect a system contribution. I found no evidence that they accept pure LLM-evaluation papers, so treat that as unverified.

### Gaps
- NeurIPS 2027 E&D dates and whether the CFP will change are not announced. My projection is early-to-mid May 2027, based on 2025 and 2026.
- I did not retrieve the NeurIPS E&D reviewer-guidelines document itself.
- I did not find MLSys 2026 or 2027 acceptance rates. The MLSys 2027 CFP page returned no body text when fetched.
- COLM, SoCC, EuroSys, ATC and Middleware 2027 dates are unverified.

## Q2. Workshops (2027 cycle): fit, archival status, size

### Takeaway
Several workshops take 4-page, non-archival, hackathon-scale work. The strongest topical fit is the NeurIPS "ML for Systems" workshop: it is non-archival, takes 4-page abstracts, and explicitly invites LLM agents for systems, benchmarks and simulators. Its 2026 deadline was late August, so the 2027 deadline is about late August 2027 (projected). Agent-evaluation workshops recur at ICLR, ICML and NeurIPS. The ICLR 2027 workshop list is not yet public, but the suggested workshop-paper deadline is 1 Feb 2027.

### Cited Findings
- **ML for Systems (NeurIPS 2026, 10th edition, Sydney, 12 Dec 2026)**
  - Format: up to 4 pages (a "strict limit"), NeurIPS style, no anonymization required.
  - Non-archival: "there will be no formal proceedings".
  - Dates: submission 29 Aug 2026 (possibly extended to 31 Aug), notification 29 Sept 2026.
  - It "particularly encourages" three areas: LLMs and agentic workflows for systems problems; ML for AI infrastructure, including LLM serving and scheduling; and "benchmarks, datasets, simulators, and evaluation frameworks".

  — [mlforsystems.org CFP](https://mlforsystems.org/call_for_papers.html)
- **NeurIPS 2026 workshops overall:** 102 accepted out of 454 valid proposals. Relevant accepted workshops included:
  - "Workshop on Evaluation of Interactive Agents"
  - "Agentic AI Benchmark and Application for Enterprise Tasks"
  - "Who Verifies the Agents? Toward Reliable Agent Development"
  - "Workshop on Resource-Aware Agentic AI"
  - "AgenticOS: Co-designing Systems and ML Foundations of an OS Layer for Agentic AI"
  - "Trustworthy AI Evaluation (TAI-Eval)"
  - "Workshop on ML×OR … Uncertainty-Aware Decision-Making"
  - "Machine Learning for Systems"

  No 2026 workshop was explicitly about LLM inference serving or cloud ops. — [NeurIPS blog: Announcing the 2026 workshops](https://blog.neurips.cc/2026/08/10/announcing-the-neurips-2026-workshops/)
- **Scaling Environments for Agents (SEA, NeurIPS 2025)**
  - Non-archival by default, with an opt-in checkbox for indexing.
  - Up to 9 pages; deadline 1 Sept 2025 (extended).
  - Topics: environment infrastructure, benchmarks and evaluation, tool-use environments, sim2real.

  I found no 2026 or 2027 edition. — [SEA CFP](https://groups.google.com/g/ML-news/c/MPxgCVOzW6g); [sea-workshop.github.io](https://sea-workshop.github.io/)
- **ICLR 2027 workshops:** the suggested workshop-paper deadline is 1 Feb 2027 and the mandatory notification date is 26 Feb 2027. The accepted-workshop list is not yet posted. ICLR 2026 accepted 40 of 135 workshop proposals. Its agent workshops included "Agentic AI in the Wild: From Hallucinations to Reliable Autonomy", "Lifelong Agents" and "Agents in the Wild". — [ICLR 2027 call for workshops](https://iclr.cc/Conferences/2027/CallForWorkshops); [ICLR 2026 workshops blog](https://blog.iclr.cc/2026/01/13/iclr2026-workshops/)
- **ICML 2026 workshops (44):** relevant ones included:
  - "Failure Modes in Agentic AI: Reproducible Triggers, Trace Diagnostics, and Verified Fixes"
  - "Statistical Frameworks for Uncertainty in Agentic Systems"
  - "Combining Theory and Benchmarks"
  - "AdaptFM: Resource-Adaptive Foundation Model Inference"
  - "SCALE: Scalable Learning and Optimization for Efficient Multimodal AI Agents"

  The workshops ran 10–11 July 2026. The post gives no common paper deadline; ICML workshop deadlines are typically in late May (not verified for 2027). — [ICML blog: 2026 workshops](https://blog.icml.cc/?p=1253)
- **EuroMLSys (co-located with EuroSys)**
  - 2026 (6th edition, Edinburgh, 27 Apr 2026): paper deadline 24 Feb 2026, up to 6 pages two-column, single-blind.
  - Published in the ACM Digital Library unless authors opt out, so it is archival by default.
  - No 2027 call found. — [EuroMLSys 2026 CFP](https://groups.google.com/g/ML-news/c/bg0tmvdsliQ); [euromlsys.github.io](https://euromlsys.github.io)
- **EvalEval (Workshop on Evaluating Evaluations)**
  - The 2026 edition was at ACL 2026 (San Diego, July 2026), with proceedings in the ACL Anthology, so it is apparently archival.
  - I found no 2027 call. — [ACL Anthology EvalEval 2026](https://aclanthology.org/2026.evaleval-1/)

### Inferences
Ranked shortlist, by fit and realism for a 4–6 page expanded hackathon paper:

1. **ICLR 2027 agent- or evaluation-themed workshops** (deadline about 1 Feb 2027; list pending). This is the nearest-term chance.
2. **EuroMLSys 2027** (projected about late Feb 2027; archival by default, opt-out possible). This is the systems-audience option.
3. **ICML 2027 agent/eval workshops** (projected late May 2027).
4. **NeurIPS 2027 ML for Systems** (projected late Aug 2027). This is the best topical fit, and it is non-archival, so it can be paired with a NeurIPS E&D main-track submission in May.
5. **NeurIPS 2027 agent-evaluation workshops** (projected late Aug or Sept 2027), if "Evaluation of Interactive Agents" or a similar workshop recurs.

- Non-archival workshops (ML for Systems, SEA by default) avoid dual-submission conflicts with a later main-track version.
- At the 4-page scale, CapacityBench as it stands is plausibly acceptable at a non-archival workshop like ML for Systems. That is an inference from its stated topics and format, not from an acceptance rate.

### Gaps
- No workshop acceptance rates were found for ML for Systems, SEA or EuroMLSys.
- The ICLR 2027 and ICML 2027 workshop lists are not yet published, so which agent or evaluation workshops recur is unknown.
- I did not find AI-for-systems workshops at OSDI, SOSP or ASPLOS in this session (for example "Practical Adoption Challenges of ML for Systems"). Their existence and 2027 dates are unverified.

## Q3. Precedents: small benchmarks and hackathon-origin papers

### Takeaway
Agent benchmarks with 7 to 50 tasks have been accepted at top venues when each task is expensive, realistic or carefully validated: MLAgentBench (13 tasks, ICML 2024), AIOpsLab (48 problems, MLSys 2025) and RE-Bench (7 environments with human baselines). I found no documented hackathon-to-paper precedent. A 2026 replay study shows that how many tasks suffice depends on the benchmark, which gives a citable argument either way on the "only 24 tasks" criticism.

### Cited Findings
- **MLAgentBench:** 13 tasks, ranging from improving CIFAR-10 performance to BabyLM research problems. The best agent (Claude 3 Opus) averaged 37.5% success. It was published at ICML (2024, according to the arXiv header). — [arXiv 2310.03302](https://arxiv.org/abs/2310.03302)
- **RE-Bench (METR):** 7 open-ended ML research-engineering environments, plus 71 eight-hour attempts by 61 human experts. The authors present its strength as faithful human comparison rather than task count. — [METR blog](https://metr.org/blog/2024-11-22-evaluating-r-d-capabilities-of-llms); [arXiv 2411.15114](https://arxiv.org/html/2411.15114v1)
- **AIOpsLab:** 48 problems, 4 agents, accepted at MLSys 2025. It is cloud and ops-domain, built on live microservices rather than a simulator. — [Microsoft Research](https://www.microsoft.com/en-us/research/publication/aiopslab-a-holistic-framework-for-evaluating-ai-agents-for-enabling-autonomous-cloud)
- **DevOps-Gym:** accepted at ICLR 2026. — [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/file/15e35461247bbd05fa890d384060c847-Paper-Conference.pdf)
- **"How Many Tasks Are Enough for Agent Benchmark Decisions?"** (Huang, arXiv July 2026). It replays SWE-bench, AppWorld and tau-bench to find the fraction of tasks a partial run needs to reach the full benchmark's pairwise conclusions. At 0-point tolerance:
  - AppWorld needs 15% of its tasks;
  - tau-bench needs 25%;
  - SWE-bench Verified needs 90%;
  - SWE-bench Lite does not meet all targets even at 95%.

  — [arXiv 2607.12338](https://arxiv.org/abs/2607.12338)
- **Hackathon origins:** Berkeley RDI's LLM Agents Hackathon had a Benchmark track. I found no follow-on publication that traced its origin to a hackathon. — [Berkeley RDI](https://rdi.berkeley.edu/llm-agents-hackathon)
- **Related validity work (seen in search snippets only):**
  - A 2025 analysis of 17 agentic benchmarks (SWE-bench Verified, GAIA, τ-bench, WebArena) found validity flaws that can mis-estimate capability by up to 100% relative. — [arXiv 2507.02825](https://arxiv.org/html/2507.02825v4)
  - An October 2026 preprint, "When Agent Evaluation Becomes Unreliable: … Oracle Failures and Configuration-Dependent Measurement in an LLM Agent Benchmark", appears directly adjacent to CapacityBench's fragility finding. I saw the title only and did not read it. — [arXiv 2610.16067](https://arxiv.org/pdf/2610.16067)

### Inferences
- A small task count is not disqualifying when tasks are high-fidelity, as with AIOpsLab's live systems and RE-Bench's human baselines.
- CapacityBench's 24 tasks come from a procedural generator. Reviewers will likely ask why there are only 24 when generation is cheap, and why rankings are reliable at that size. The project's own finding that rankings flip under a +45 ms shift makes that question sharper.
- Expansion should therefore do three things:
  - scale tasks (generation is cheap);
  - report bootstrap CIs on rankings and a task-count stability analysis in the style of arXiv 2607.12338;
  - ground latency profiles in measured GPUs.
- Being hackathon-origin is not itself a liability in double-blind review. But the one-day provenance shows in the synthetic profiles and the single calibration run, and those are what reviewers will judge.
- Literature on oracle failures and configuration-dependent measurement (arXiv 2610.16067, 2507.02825) is growing. That is both an opportunity, because the exact oracle is a selling point, and a novelty risk. Other researchers should check 2610.16067 closely.

### Gaps
- I could not retrieve actual OpenReview review text for rejected small or simulator-only agent benchmarks, so specific reviewer criticisms ("too few tasks", "simulator not validated") are not cited here.
- I did not confirm RE-Bench's final venue.
- I found no documented hackathon-to-workshop or main-track precedent.

## Q4. What NeurIPS E&D demands: checklist, Croissant, hosting, simulated environments

### Takeaway
Since CapacityBench's main contribution is executable (environment, generator and grader), NeurIPS E&D requires public code and data at submission time. Data must be on an approved host with Croissant metadata, including the Responsible AI fields, and reviewers must be able to access everything without asking. RL environments and data generators are explicitly in scope. Simulators are not named, but they fall under "environments" and "data generators". Validity is judged through the required statement of claims, assumptions and limitations.

### Cited Findings
- **Hosting:** datasets must be hosted and accessible at submission on Dataverse, Kaggle, Hugging Face, OpenML or a bespoke site, and must stay available long-term. Datasets over 4 GB need a reviewer sample. — [NeurIPS 2026 E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- **Croissant:** required, including both core and Responsible AI (RAI) fields. Mandatory RAI metadata within Croissant was new in 2026. — [CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets); [Reflections blog](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/)
- **Code:** required when the main contribution is "a reusable executable artifact (benchmark suite, environment, generator, or tool)".
- **Accessibility and camera-ready:** reviewers must be able to access code and data without a personal request, and non-compliance can justify desk rejection. Code and data must be documented and public by camera-ready. — [CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- **Anonymity:** double-blind by default, with single-blind as an option if the data cannot be anonymized. Benchmarks built on existing codebases must make a best-effort anonymization. The default double-blind LaTeX template applies, and page limits follow the main-track CFP. — [CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- **Licensing:** not addressed on the E&D CFP page. Data Cards, Model Cards and evaluation cards are named as in-scope methodology. — [CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)

### Inferences
- **Concrete compliance tasks for CapacityBench:**
  - Host the task JSONL, profiles and trace generator (or pre-generated traces) on Hugging Face with a Croissant file that includes the RAI fields.
  - Anonymize the GitHub repo for review. It is currently public under a named account; use an anonymous mirror.
  - Add a license.
  - Ship the simulator, oracle and Inspect harness as code.
  - Write an evaluation card stating the claims, assumptions and limitations: synthetic latency, the Modal-specific pricing model, and the fragility of rankings.
- **Simulation-only is in scope.** The real exposure is external validity. With a single real-Modal calibration run and synthetic latency profiles, reviewers can fairly question whether scores reflect real capacity-planning skill. The post-hoc finding that the Opus > Haiku ranking does not survive a +45 ms shift will be read as evidence of this unless it is reframed as the paper's central methodological result.

### Gaps
- I could not read the separate NeurIPS E&D reviewer-guidelines document, so the exact scoring rubric (for example, weight on novelty versus utility) is unverified.
- The licensing rules for E&D 2026 were not found on the CFP page.
