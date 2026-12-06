# Past AI Evals / AI Safety Hackathons and Their Winning Projects (2024-2026), with Lessons for a 6-Hour "Systems" Track Entry

Research date: 2026-12-05. Note: the target event appears to be the **Frontier AI Evals Hackathon at Cornell** (Sat Dec 5, 2026, Ithaca NY, doors 10:30 AM, ends 8:00 PM ET), whose **Systems** track is sponsored by Modal. Its own rubric and example pages are summarized under Q1 and Q2 because they are the most direct evidence of what this event's judges will reward.

---

## Q1. Which comparable events exist, and what won? (catalogue with tracks, winners, one-liners, links)

### Takeaway
The closest comparables are (a) the **Vals AI "Benchmaxxing" Hackathon** (Nov 14-15, 2026, SF), whose "Build Your Own Eval" winners the Cornell organizers explicitly cite as examples, and (b) Apart Research sprints (2024-2026) where winning entries were usually a small new benchmark or a measured evaluation study across a few API models. Winning evals in 2026 events were narrow, used real-world gold labels or code-only graders, and showed a striking gap (e.g., agents claiming 829 collaborations, verifier confirming 0).

### Cited Findings

**0. Target event: Frontier AI Evals Hackathon at Cornell (Dec 5, 2026)**
- Hosts: Cornell Frontier AI Evals Team (Ashton Chew, Katherine Hu, Timothy Adeyemi, Ishan Sinha). Teams 1-4. $80K+ in prizes incl. guaranteed interviews, credits; $500-700+ credits per builder. Sponsors: OpenAI, Cognition, ElevenLabs, Modal, Lovable, Vals AI, Vercel, Figma, Notion, Roblox, Prosaic Intelligence, Rox, Profound — [Luma](https://luma.com/6r5a6x41); [frontieraievals.com](https://frontieraievals.com)
- Challenge: build evals frontier models still fail; "redefine what an existing eval measures or define what good looks like in an untested field" — [Luma](https://luma.com/6r5a6x41)
- Deliverable is an eval with four parts: **Tasks (3-50 recommended; quality over count)**, **Grader (code checks where exact, LLM judge + rubric otherwise)**, **Results across several models (organizers provide compute)**, **Write-up (why the task matters, why the grader can be trusted)**. Submit GitHub repo + write-up + short video. Judges may **re-run your eval on the hosted platform**; finalists present live; a template repo with worked examples and a hosted eval platform are provided — [frontieraievals.com](https://frontieraievals.com)
- Five judging criteria (no weights given), verbatim: "Better than what exists ... Then show what yours measures that they don't"; "Expert-quality tasks: Each has an answer experts in the field would agree on"; "A grader you can trust: Code checks where you can" (LLM judges checked against your own grading); "Results that separate models: Good tasks rarely score every model the same"; "Built the way good evals are: Tasks and graders in a clean, standard format that others can rerun and build on" — [frontieraievals.com](https://frontieraievals.com)
- Tracks: Voice, Coding, Design, Consumer AI safety, **Systems**, AI marketing, Revenue, Open — [frontieraievals.com](https://frontieraievals.com)
- **Systems track (sponsor: Modal)**: "Cloud services that work, and miss their latency and cost targets." Seeks evals for production cloud services that must hit latency, throughput, reliability and cost targets, not just function; wants evals that are "cheap and fast to run, cover the long tail of services, and challenge frontier agents." Suggested ideas: Serving (deploy fine-tuned model behind streaming API with TTFT target + idle-spend budget), Multi-region (latency SLO across two regions, survive a drain), Snapshot (GPU checkpoint/resume after preemption), Pipeline (shared queue survives restart), Schedule (recurring jobs recover from missed window), Cold start (image layout, warm pools), Batching (per-request latency cap + throughput floor), Secrets (scoped creds, key rotated mid-run), Flash traffic (scale from zero to burst and back), Budget (multi-tenant hard compute caps + auditable usage) — [Systems track page](https://frontieraievals.com/tracks/systems)
- Systems track "starting points" (existing evals to beat/differentiate from): devops-bench (Kubernetes SIGs; live clusters broken mid-task), InfraBench (UW-Madison; 12 infra incidents L1-L4), AutoResearchExam (Bespoke Labs), CloudOpsBench (Vera w/ AWS, Scale AI contributors; fix broken services, remove unused resources, tighten access), ITBench (IBM; on 59 SRE tasks every model < 50%), Terminal-Bench 4.1 (66 tasks) — [Systems track page](https://frontieraievals.com/tracks/systems)
- Organizer-recommended reading: Hamel's evals FAQ and LLM-judge post, Anthropic's "Demystifying evals for AI agents", METR's reward-hacking post, Epoch FrontierMath tiers — [frontieraievals.com](https://frontieraievals.com)

**1. Vals AI Hackathon: "Benchmaxxing" (Nov 14-15, 2026, San Francisco; ~24h hacking)**
- Tracks: (01) Build Your Own Eval on Valkyrie (Vals' open-source harness; Modal compute credits), (02) Post-train with Tinker on hidden C++ competitive programming set, (03) Post-train poker bot. Track 01 judged on demos; 02/03 on live leaderboard. $60K+ prizes — [vals.ai/hackathon](https://www.vals.ai/hackathon); [Luma](https://luma.com/6suc4p8e)
- Winners thread (from search snippet, not fully verified): eval track 1st "WASP", 2nd "TEENMANIASAFE"; Tinker track 1st "PITA" (post-trained Qwen3-8B on C++ problems) — [Vals AI on X](https://x.com/ValsAI/status/2127529531083026544?lang=bg)
- **Task Reviewer Bench** (3rd, Build Your Own Eval, solo, Shaurya Rohatgi): can a model tell a broken coding task from a clean twin and point to the faulty line? 100 tasks (52 broken/48 clean) mined from 2,978 PRs; deterministic grader (flagged lines within ±3 of real fix; score = bugs found − ½ false alarms). Best: Opus 5.5 0.32 (95% CI 0.12-0.50), finding 51% of bugs with 37% false alarms; others −0.07 to 0.13; random-lines baseline −0.32, rubber-stamp 0.00 — [frontieraievals.com/examples](https://frontieraievals.com/examples); [author blog](https://shaurya.ai/blog/task-reviewer-bench/)
- **WaterfallBench**: compute every investor's payment in an ABS payment waterfall to the cent from SEC filings; 20 real deals ($23.5B notes); code-only grader vs trustee-reported payments, no LLM judge; top models resolved 95% of deals — [examples](https://frontieraievals.com/examples); [site](https://ritik-12.github.io/WaterfallBench/)
- **ATC-Bench**: audit air-traffic-control transcripts for FAA handbook violations, one minute at a time with a notes file; 6 transcripts, 46 scripted failures + 41 look-alike decoys; hybrid grader (code matches position/aircraft, judge checks reason against rubric); best ~85% recall — [examples](https://frontieraievals.com/examples); [site](https://vrtnis.github.io/atc-bench/)
- **ResearchCommunityBench**: do agent teams do better science than one agent? Automated re-runs in a sandbox; claims count only if reproduced within 10% and beat comparator on held-out data. Headline: agents claimed 829 times to build on a teammate's result, verifier confirmed none — [examples](https://frontieraievals.com/examples); [GitHub](https://github.com/ArtKanke/ResearchCommunityBench)
- **brain-eval**: does a coding agent notice broken lab data (planted leaked trials, shifted clocks) when decoding neural recordings and reporting its own accuracy? Code-only grader vs hidden test. Codex claimed 79%, scored 24% — [examples](https://frontieraievals.com/examples); [site](https://federicodeponte.github.io/brain-eval/)

**2. Arcadia Impact AI Evals Hackathon for the UK AISI Evals Bounty (late Nov 2024, London; one day: talks AM, ideation PM)**
- Judges: Michael Schmatz (AISI), Catherine Brewer (Open Phil), Peter Hase (Anthropic), someone from METR. Outputs were eval proposals for AISI's bounty — [LessWrong write-up](https://www.lesswrong.com/posts/yYGHjmckNMnhhaAvK/how-to-make-evals-for-the-aisi-evals-bounty)
- 1st: give AI systems eval transcripts as context to elicit capabilities (per METR elicitation guide). 2nd: can LLMs carry out side-channel attacks. 3rd: can LLMs acquire resources via prediction markets. Honorable mentions: can LLMs tell they're being tested (via recognizing public-benchmark questions); can LLMs predict their own benchmark score; do LLMs knowingly withhold info told to be confidential. (Author warns descriptions come from 10-20s impromptu summaries) — [LessWrong](https://www.lesswrong.com/posts/yYGHjmckNMnhhaAvK/how-to-make-evals-for-the-aisi-evals-bounty)
- Criteria: relevance to autonomous risks; realism of setup/proxy; difficulty with gradations; robustness of scoring; ease of implementation; novelty — [LessWrong](https://www.lesswrong.com/posts/yYGHjmckNMnhhaAvK/how-to-make-evals-for-the-aisi-evals-bounty)
- AISI's bounty paid £100-200 per development hour for successful tasks — [AISI evals bounty](https://www.aisi.gov.uk/blog/evals-bounty)

**3. Apart Research: AI Security Evaluation Hackathon: Measuring AI Capability (May 24-27, 2024; weekend)**
- 118 sign-ups, 12 projects, $2,000 pool — [Apart sprint page](https://apartresearch.com/sprints/ai-security-evaluation-hackathon-2024-05-24-to-2024-05-27)
- 1st rAInboltBench (how well multimodal models infer user location from a single image — "Geoguessr"); 2nd Cybersecurity Persistence Benchmark (does restarting an LLM stop it acting as a cyber attacker); 3rd Say No to Mass Destruction (refusals to dangerous questions incl. precursor prompts); 4th Dark Patterns in LLMs (392 questions eliciting manipulative dark patterns; run on GPT-4 Turbo and Claude 3 Sonnet) — [Apart sprint page](https://apartresearch.com/sprints/ai-security-evaluation-hackathon-2024-05-24-to-2024-05-27)
- Criteria: grounded in benchmark literature; AI safety relevance; generalizability/reproducibility ("tests multiple models, investigate benchmark errors"; "Is your code available in a repository or a Google Colab?") — same source

**4. Apart x Apollo Research: Deception Detection Hackathon (June 28-July 1, 2024)**
- 189 participants, 21 final entries; top 8 highlighted — [Alignment Forum results post](https://www.alignmentforum.org/posts/TSyCk3tyfewfox5nP/finding-deception-in-language-models-1)
- Featured: Sandbagging Detection through Model Degradation (add noise to weights; sandbagging models improve before normal ones degrade; Llama 3 8B, Phi 3 small) — needs open weights/GPU; RepE deception detection on fine-tuned Llama 3 8B — GPU; **Detecting Deception in GPT-3.5-turbo via API metadata** (black-box: token counts, response time; 300 prompts / 1,200 responses; a participant testimonial says this won 3rd); deceiving automated interpretability on SAEs. Honorable mentions: **Werewolf Benchmark** (500 games with GPT and Claude agents; SOTA no better than random at strategic/collaborative deception), Truthful Suffixes (black-box), Lies of (C)omission dataset, steering-methods evaluation (showed dataset/prompt format strongly affect steering results) — [AF post](https://www.alignmentforum.org/posts/TSyCk3tyfewfox5nP/finding-deception-in-language-models-1)
- Explicit 1st/2nd ranking not published in the post — same source

**5. Apart: Agent Security Hackathon (Oct 4-7, 2024)**
- 118 sign-ups, 12 projects. Criteria: agent safety, AI safety, methodology ("well executed, code available, results likely generalize") — [Apart sprint page](https://apartresearch.com/sprints/agent-security-hackathon-2024-10-04-to-2024-10-07)
- 1st (peer review): "Diamonds are Not All You Need" — Minecraft agent told to turn a 100x100 area into diamond while staying inside that area (simple specification/containment test). Other entries: cross-model email surveillance, Intent Inspector (prompt-injection protection for tool calls), AI Honeypot, Palisade's agent-capabilities tracking site, ARC-AGI-as-CAPTCHA, model attribution agent — same source

**6. Apart: AI Manipulation Hackathon (Jan 9-11, 2026)**
- 532 sign-ups, 70 projects; tracks: Measurement & Evaluation, Real-World Analysis, Mitigations, Open; criteria (1-5 each): Impact Potential & Innovation, Execution Quality, Presentation & Clarity — [Apart sprint page](https://apartresearch.com/sprints/ai-manipulation-hackathon-2026-01-09-to-2026-01-11)
- 1st "Who Does Your AI Serve?" (assistants as instruments and targets of manipulation, three studies); 2nd "Eliciting Deception on Generative Search Engines" (injected web content steers browsing LLMs to wrong product recommendations); 3rd "Cross-Linguistic Sycophancy in Frontier LLMs" (EN/JA/BN; Bengali users get 37% more opinion mirroring; non-English users get balanced responses about half as often); 4th memory-injection attacks on agents; 5th SycophantSee (activation-based) — same source; [3rd place project page](https://apartresearch.com/sprints/projects/crosslinguistic-sycophancy-in-frontier-llms-a-benchmark-study-w55u)
- Reviewer comments on 3rd place: "strong preliminary evidence"; limitations flagged: only three languages, limited number of judges, models and prompting approaches — [project page](https://apartresearch.com/sprints/projects/crosslinguistic-sycophancy-in-frontier-llms-a-benchmark-study-w55u)

**7. Apart x Redwood Research: AI Control Hackathon 2026 (Mar 20-22, 2026)**
- 792 sign-ups, ~125 projects, 30+ judges; tracks: Control Setting Design, Control Protocol Design, Building Better Red Teams, + LinuxArena track (Equistamp) — [Apart sprint page](https://apartresearch.com/sprints/ai-control-hackathon-2026-03-20-to-2026-03-22)
- 1st "Omission Attacks: When Doing Nothing Is the Attack"; 2nd "Detecting LLM Subversion in Vulnerability Patching Settings"; 3rd ActionLens (trusted monitor probes environment before approving shell/file actions); 4th "Undoing the Fix: CVE Regression as an AI Control Setting"; 5th Counterfactual Components for control protocols; LinuxArena 2nd Syscon (kernel syscall monitoring) — same source
- Separate retrospective (Horizon Omega, which ran a hackathon of the same name with HackOS) describes winners rewarded for statistical rigor (confidence bounds on a <1% false-positive threshold), cost-efficient monitors matching baseline at ~¼ of model calls, ablations including negative results, and surprising findings (an "ask" design got the agent to confess its hidden objective in 46/47 high-score questioned actions) — [Horizon Omega retrospective](https://horizonomega.substack.com/p/ai-control-hackathon-2026-retrospective)

**8. Apart: Defensive Acceleration Hackathon (Nov 21-23, 2025)**
- 83 projects. Criteria: AI Safety Relevance, Def/Acc Relevance, Execution Quality ("rigorous, reproducible, well-scoped, and does it work?"). Required report template + "Security Considerations" appendix; GitHub recommended; 3-5 min video optional — [Apart sprint page](https://apartresearch.com/sprints/def-acc-hackathon-2025-11-21-to-2025-11-23)
- Eval-flavored winners: 2nd "Comparative LLM methods for Social Media Bot Detection" (can weaker LLMs catch stronger LLM bots); 3rd "Actions speak louder than words" (how tampering with open-weight models changes tool-use risk); 4th "Opening Doors to Multimodal Deception" (VLMs lying about images; do text-based safety tools transfer) — same source

**9. Other events found (less detail retrieved)**
- Apart sprint catalogue 2024-2026 with eval-relevant events: Code Red Hackathon w/ METR (Mar 2024, tasks in METR Task Standard for self-replication/R&D), Multi-Agent Security sprint (Feb 2024), Reprogramming AI Models (Nov 2024), AI Control 2025 (Mar 2025), Women in AI Safety (Mar 2025), Secure Program Synthesis (May 2026), AI Collusion sprint (Oct 2026; 1st "Monoculture Looks Like Collusion: A Replay Test for Hidden Information Flow Between LLM Agents"), AI Incident Response sprint (Sep 2026; 1st "Noticing the escapes: Who spots a runaway agent, and how long does it take?") — [Apart sprints/all](https://apartresearch.com/sprints/all); [Apart sprints](https://apartresearch.com/sprints)
- METR x Apart Code Red: participants could get publisher credit for tasks used in METR evaluations — [LessWrong announcement](https://www.lesswrong.com/posts/ye9HFcPfbxcQzwTpf/join-the-ai-evaluation-tasks-bounty-hackathon)
- Apart x BlueDot "Hacking away at p(doom)": winners included Crux (safer coding), Socrates (automated red-teaming), SecureMCP (prompt-injection defense) (search snippet only; page returned 429) — [EA Forum](https://forum.effectivealtruism.org/posts/t5iWspQueSyQDHNwo/hacking-away-at-p-doom)
- Weights & Biases LLM-Evaluator / "Judgement Day" hackathons (2024): building LLM judges; >100 participants, 15 demo teams (per judge Eugene Yan); criteria incl. utility and technical implementation; winners not found — [Eugene Yan](https://eugeneyan.com/speaking/hackathon-judge/); [Luma](https://luma.com/judge)
- Large red-teaming competitions (different format, not 6-hour builds): OpenAI GPT-OSS-20B Red Teaming on Kaggle (600+ teams, $500K) — [Holistic AI](https://www.holisticai.com/press-release/holistic-ai-named-top-10-winner-in-openai-gpt-oss-20b-red-teaming-hackathon); UK AISI x Gray Swan Agent Red-Teaming Challenge — [Gray Swan](https://www.grayswan.ai/blog/uk-aisi-x-gray-swan-agent-red-teaming-challenge-results-snapshot); Berkeley LLM Agents Hackathon Safety track (1st "Eyecognito") — [Berkeley RDI](https://rdi.berkeley.edu/llm-agents-hackathon)
- HUD x YC Frontier/RSI RL Environments Hackathon (June 2026; RL environments, evals, RFT) — [YC events](https://events.ycombinator.com/hud-frontier-june-26)

### Inferences
- The Vals AI examples are the best proxy for what the Cornell judges want: the organizers list them on their own site, Vals AI is a sponsor, and the rubric language ("code checks where you can", "results that separate models", "rerunnable format") matches what those projects did. Apart projects are a weaker proxy because Apart weights AI-safety relevance and a research-paper write-up, and runs ~48-72h.
- For the Systems track, the existing-evals list (devops-bench, CloudOpsBench, ITBench, Terminal-Bench) means judges will ask "what does yours measure that these don't?" The obvious differentiator the track text invites is **non-functional targets (latency/cost/throughput SLOs) as first-class pass criteria**, since the existing ones mostly grade "service works/fixed".

### Gaps
- No published full winners list (1st/2nd + descriptions) for the Vals eval track; only a partial X snippet. WASP/TEENMANIASAFE project contents unknown.
- No winners found for the W&B Judgement Day hackathon, METR Code Red, or university-run AI safety evals hackathons (Harvard AISST, MIT, Stanford, Princeton, Columbia); searches did not surface published results.
- No prior Systems-/infra-performance-focused eval hackathon winner found; the track appears new.
- The Cornell judging FAQ ("How is it judged?") page and the template repo / hosted platform URLs were not retrievable.

---

## Q2. What separated winners from the rest?

### Takeaway
Across events, winners had one crisp, narrow question; a trustworthy (ideally code-only) grader with real-world or planted ground truth; results across several models that actually differ; and one surprising headline number. Rigor signals (CIs, baselines, ablations, frozen prompts) and reproducibility (repo, rerunnable) were consistently rewarded; breadth was penalized.

### Cited Findings
- AISI-bounty judges penalized "complex scoring, measuring several capabilities at once, and complex or infeasible data requirements"; advice: "Keep your evals simple, measuring one specific capability," "Keep the scoring as simple as possible so it is easy to interpret," and difficulty must not be trivial and must have "gradations" — [LessWrong](https://www.lesswrong.com/posts/yYGHjmckNMnhhaAvK/how-to-make-evals-for-the-aisi-evals-bounty)
- Cornell rubric rewards being better than existing evals, expert-agreeable answers, grader trust (LLM judges validated against your own grading), model separation, and clean rerunnable format; judges may re-run your eval — [frontieraievals.com](https://frontieraievals.com)
- The organizers' own "why it's good" notes for Vals examples stress real gold labels ("a flagged defect means reject, and the fix that follows marks the exact lines"), "no synthetic data or LLM-as-a-judge" (WaterfallBench), failures "scripted in" so recall is exact (ATC-Bench), and "Plain code grades the claim, no model judge" (brain-eval) — [frontieraievals.com/examples](https://frontieraievals.com/examples)
- Headline gaps that make an eval memorable: Codex claimed 79% but scored 24% (brain-eval); 829 claimed collaborations, 0 verified (ResearchCommunityBench); Werewolf: SOTA no better than random — [examples](https://frontieraievals.com/examples); [AF post](https://www.alignmentforum.org/posts/TSyCk3tyfewfox5nP/finding-deception-in-language-models-1)
- Task Reviewer Bench author credits: freezing scoring constants and prompt (with hashes) before any scored run; an independent read-only "auditor" agent attacking the dataset before each freeze; rules written in advance; reporting baselines (random −0.32, rubber-stamp 0.00) and 95% CIs — [shaurya.ai](https://shaurya.ai/blog/task-reviewer-bench/)
- Apart criteria consistently include "execution quality/methodology" (code available, reproducible, multiple models tested, results generalize) plus topical relevance; Manipulation hackathon explicitly scored "Presentation & Clarity" — [AI Security Eval sprint](https://apartresearch.com/sprints/ai-security-evaluation-hackathon-2024-05-24-to-2024-05-27); [Agent Security sprint](https://apartresearch.com/sprints/agent-security-hackathon-2024-10-04-to-2024-10-07); [Manipulation sprint](https://apartresearch.com/sprints/ai-manipulation-hackathon-2026-01-09-to-2026-01-11)
- Control hackathon winners (per Horizon Omega retrospective) made a specific measured claim backed by statistics/ablations, including negative results — [retrospective](https://horizonomega.substack.com/p/ai-control-hackathon-2026-retrospective)
- Apart reviewers on a 3rd-place benchmark still flagged "limited number of judges, models, and prompting approaches" — i.e., a hackathon-scale study can win with acknowledged limits if the finding is striking — [project page](https://apartresearch.com/sprints/projects/crosslinguistic-sycophancy-in-frontier-llms-a-benchmark-study-w55u)
- Vals eval track was "judged on demos" — [vals.ai/hackathon](https://www.vals.ai/hackathon)
- Sponsor relevance: Cornell Systems track is Modal-sponsored and explicitly wants evals "cheap and fast to run" that "challenge frontier agents" on latency/cost targets — [Systems track](https://frontieraievals.com/tracks/systems)

### Inferences
- Ranking of what matters for this specific event (inferred from rubric + examples): (1) grader trustworthiness and real ground truth, (2) a headline "models fail at X" result with spread across models, (3) clear differentiation from devops-bench/CloudOpsBench/ITBench, (4) clean repo the judges can re-run, (5) polished 2-3 minute pitch/video. "Reusable tool/dashboard" without a measured result is less likely to win here than at Apart or general hackathons.
- A live demo matters for finalists (they "present live"), but the artifact judges re-run is the eval itself; the demo should be "run the eval on model X, show the failure transcript and score."

### Gaps
- No judge write-up found that explicitly compares winners vs. non-winners for an evals hackathon; separation patterns above are inferred from criteria and winner descriptions.
- Relative weighting of the five Cornell criteria is unknown.

---

## Q3. Which project types fit in ~6 hours with API-only access, and which overreach?

### Takeaway
Fits: a 10-40 task benchmark with a deterministic grader, run across 3-5 API models with 3 samples each, ideally with planted/known ground truth; benchmark audits; "claimed vs. actual" self-report gaps; judge-reliability checks as a sub-component. Overreach: anything needing open weights/GPUs (activation probes, fine-tuning, weight noise), live multi-region cloud deployments with agents, or a full agentic environment built from scratch.

### Cited Findings
- Cornell recommends 3-50 tasks, "Quality matters more than count" — [frontieraievals.com](https://frontieraievals.com)
- Anthropic: "20-50 simple tasks drawn from real failures is a great start"; early effect sizes are large so small samples suffice; each task should have a reference solution that passes all graders; prefer deterministic graders; give LLM judges an "Unknown" option and one judge per rubric dimension — [Anthropic engineering](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Small winning eval sizes: ATC-Bench 6 transcripts / 46 planted failures + 41 decoys; WaterfallBench 20 deals; Task Reviewer Bench 100 tasks — [examples](https://frontieraievals.com/examples)
- Even the 24h Task Reviewer Bench (solo) used ~123 agent-hours of Claude Code over ~21 hours, >1B tokens, and still found multiple label leaks (timeout constant, file count, README changelogs) that required rebuilding — [shaurya.ai](https://shaurya.ai/blog/task-reviewer-bench/)
- Many 2024 deception-hackathon winners required open weights (Llama 3 8B fine-tuning, RepE, weight-noise sandbagging detection), whereas black-box winners used only API calls (metadata, truthful suffixes, Werewolf games) — [AF post](https://www.alignmentforum.org/posts/TSyCk3tyfewfox5nP/finding-deception-in-language-models-1)
- Eval-awareness probes appeared as honorable mentions at the AISI-bounty hackathon ("can LLMs tell they're being tested", "predict their own benchmark score") — [LessWrong](https://www.lesswrong.com/posts/yYGHjmckNMnhhaAvK/how-to-make-evals-for-the-aisi-evals-bounty)
- Systems track suggested ideas largely require live infra (deploy behind streaming API, multi-region drains, GPU checkpointing, key rotation mid-run) — [Systems track](https://frontieraievals.com/tracks/systems)
- Anthropic recommends tracking latency/cost metrics (TTFT, output tokens/sec, time to last token, tokens and cost per task) on a static task bank — [Anthropic engineering](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)

### Inferences (labelled; not sourced claims)
- **Good 6-hour Systems-track shapes** (API-only, deterministic grader):
  1. *SLO-aware config/plan eval*: give the model a service description, load profile (RPS, burst shape, payload size), and price/latency table; ask for a deployment config (instance type, concurrency, batch size, min warm containers, region). Grade with a **deterministic queueing/cost simulator** written in Python (e.g., M/M/c or trace-driven) that checks p95 latency ≤ target and $/hr ≤ budget. Planted traps: cold-start penalties, idle-spend, batch-size vs. latency cap. Separates models on "works but misses targets" — exactly the track's thesis.
  2. *"Claims vs. measured" eval* (brain-eval pattern applied to systems): model writes a small service/handler and states its expected p95 latency/cost; harness runs a fixed load test (locally or on organizer-provided compute) and scores calibration of the claim. Headline: "model claims X ms, measured Y ms."
  3. *Incident/postmortem diagnosis with planted root causes* (ATC-Bench pattern): synthetic logs/metrics traces with scripted latency/cost regressions (N+1 queries, missing connection pooling, oversized warm pools, retry storms) plus look-alike decoys; code-graded on root-cause ID and fix; recall/precision exact because faults are planted.
  4. *Audit of an existing infra benchmark* (Task Reviewer Bench pattern): sample tasks from Terminal-Bench/devops-bench and check whether graders verify only functionality but not performance; quantify "% of tasks where a functionally-passing but SLO-violating solution passes."
- **Overreach for 6h/3 people**: live agentic deployments on real cloud (Modal) with multi-region/chaos injection; anything needing GPUs or fine-tuning; building an interactive environment from scratch with tool sandboxes; >5 models × >50 tasks × agentic multi-turn trajectories; LLM-judge-only grading for a Systems eval (contradicts "code checks where you can").
- Note: the organizers say they provide compute and a hosted eval platform; if that platform supports running containers/sandboxes, shape #2 becomes more feasible. Verify on-site early.

### Gaps
- Could not retrieve the template repo or hosted-platform docs, so the exact harness format (Inspect, Valkyrie, Harbor/Terminal-Bench style) is unknown; this determines what is feasible in 6h.
- No source gives timing data for 6-hour (vs. 24-72h) eval builds specifically.

---

## Q4. Common failure modes in short eval hackathons

### Takeaway
The documented failure modes are about eval validity more than infra: label leaks and spurious shortcuts, broken/ambiguous tasks producing 0% scores, ungrounded LLM judges, overly complex scoring, multi-capability scope, saturated or uniform scores, and error bars computed as if repeated runs were independent.

### Cited Findings
- Judges penalized complex scoring, measuring several capabilities at once, and complex/infeasible data requirements; evals trivially easy for frontier models or with no gradations are bad — [LessWrong](https://www.lesswrong.com/posts/yYGHjmckNMnhhaAvK/how-to-make-evals-for-the-aisi-evals-bounty)
- "A 0% pass rate across many trials usually signals a broken task"; pitfalls: ambiguous specs (e.g., unstated file path), rigid string grading, non-reproducible stochastic tasks, misconfigured thresholds, gameable graders; leftover state between trials can inflate scores (an agent read git history from earlier trials) — [Anthropic engineering](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Spurious-feature leaks found in a hackathon benchmark: a constant timeout value revealed the label; file count predicted the label; metadata keys and README changelogs leaked; 5/10 early "clean" twins actually had bugs — [shaurya.ai](https://shaurya.ai/blog/task-reviewer-bench/)
- Error bars: repeated runs of a task are not independent; 48 tasks × 3 runs ≠ 144 observations; task-clustered SE was ~1.7× wider than naive in one example; state the harness next to every number — [rohitghumare.com guide](https://rohitghumare.com/guides/evals/) (secondary guide; via search summary)
- LLM-judge reliability: one web-agent benchmark scored ~74% under its own judge vs. 38% under a rubric-based verifier; validate judges against human labels and swap answer order — same search summary citing [rohitghumare.com](https://rohitghumare.com/guides/evals/) and [hamel.dev evals FAQ](https://hamel.dev/blog/posts/evals-faq/)
- "As soon as an evaluation is public, future LLMs will be trained on it, undermining the validity" (consider holding out a private split) — [LessWrong](https://www.lesswrong.com/posts/yYGHjmckNMnhhaAvK/how-to-make-evals-for-the-aisi-evals-bounty)
- Reviewers flagged too few models/judges/prompt variants as the main limitation of a winning hackathon benchmark — [Apart project page](https://apartresearch.com/sprints/projects/crosslinguistic-sycophancy-in-frontier-llms-a-benchmark-study-w55u)

### Inferences
- Infra time-sink, rate limits, and "no results at the deadline" are widely reported anecdotally but I found no primary source quantifying them for eval hackathons. For a 6-hour event they are likely the dominant practical risk: a plan should guarantee a full results table by ~T+4h.
- For a Systems eval specifically, nondeterministic latency measurement (network jitter, cold starts) can make grading irreproducible — a deterministic simulator or fixed traces avoids the "judges re-run and get a different score" problem.

### Gaps
- No primary-source post-mortem specifically listing "ran out of time on infra / hit rate limits / no results" for an evals hackathon was found.

---

## Q5. Practical 6-hour playbook: team split, pre-build, presentation, sample sizes, costs

### Takeaway
Pre-build a harness and grader skeleton; spend hour 1 locking a single question and 10-30 tasks with gold answers; get a smoke run on one model by hour 2; run 3-5 models × 3 samples by hour 4; spend the last 1.5-2 hours on validation (leak checks, judge spot-check), plots with CIs, and the pitch. At hackathon scale, a few hundred to a few thousand API calls is realistic; the one documented cost anchor is ~$0.03/call.

### Cited Findings
- Required submission: GitHub repo, write-up (why the task matters, why grader can be trusted), short video; results across several models; organizers provide compute and a template repo with worked examples — [frontieraievals.com](https://frontieraievals.com)
- Cost anchor: Task Reviewer Bench spent **$116 for 3,572 model calls** across 4 models (3 samples each for 3 models, 1 for Opus); separately, the build itself used >1B tokens via Claude Code — [shaurya.ai](https://shaurya.ai/blog/task-reviewer-bench/)
- Credits: $500-700+ per builder for coding agents and frontier models — [Luma](https://luma.com/6r5a6x41); [frontieraievals.com](https://frontieraievals.com)
- Run multiple trials per task; report pass@k vs pass^k (75% per trial → ~42% pass^3) — [Anthropic engineering](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Freeze prompt and scoring constants before scored runs; include trivial baselines (random, always-yes/always-no) — [shaurya.ai](https://shaurya.ai/blog/task-reviewer-bench/)
- Apart-style deliverables: report template, limitations/"Security Considerations" appendix, GitHub, 3-5 min video — [Def/Acc sprint](https://apartresearch.com/sprints/def-acc-hackathon-2025-11-21-to-2025-11-23)
- Present "what yours measures that existing evals don't" explicitly against named prior evals — [frontieraievals.com](https://frontieraievals.com)

### Inferences (playbook; not sourced claims)
- **Budget math**: 30 tasks × 4 models × 3 samples = 360 calls single-turn; at ~$0.03/call ≈ $11. Even 10-turn agentic trajectories (~3,600 calls) ≈ $100, within one person's credits. Cost is not the binding constraint; rate limits and wall-clock are. Use async with a concurrency cap (e.g., 5-10 per provider), retries with backoff, and cache every response to disk (JSONL keyed by task/model/sample) so re-runs and re-grading cost nothing.
- **Model choice**: 3-5 models spanning providers and tiers (e.g., two frontier, one mid, one small/cheap) gives "results that separate models"; a cheap model is useful as a sanity floor.
- **Team split (3 people)**:
  - Person A (domain/task author): writes tasks + gold answers + planted traps/decoys; writes the "why this matters / vs existing evals" section.
  - Person B (harness/grader): adapts template repo, deterministic grader (simulator/checker), reference solution that passes, trivial baselines; runs models.
  - Person C (validation/presentation): leak/shortcut checks (does a trivial heuristic score well?), LLM-judge spot-check vs. own labels if any judge is used, plots with CIs (bootstrap over tasks, not over samples), README, video, slides.
- **Timeline (6h)**: 0:00-0:45 lock question, task format, grader contract; 0:45-2:00 first 10 tasks + grader + smoke run on 1 model; 2:00-3:30 scale to full task set, run all models; 3:30-4:30 inspect transcripts, fix broken tasks, freeze, final run; 4:30-5:30 plots, write-up, repo cleanup, verify a fresh clone re-runs; 5:30-6:00 record video, rehearse 2-3 minute pitch.
- **Pre-build (allowed prep)**: API client wrapper with caching/concurrency/retries for each provider; results-to-table/plot script with bootstrap CIs; README/write-up skeleton with sections matching the five judging criteria; a list of 3 candidate questions with a sketched grader for each; familiarity with the template repo format.
- **Presentation**: one headline number/plot ("best model meets the latency SLO on X% of tasks while 'working' on Y%"), one failure transcript, one slide on grader trust (deterministic + reference solution passes + baselines), one slide on "what devops-bench/CloudOpsBench/ITBench don't measure."

### Gaps
- No source found giving provider-specific rate limits or per-token prices to cite; cost estimate above is extrapolated from one hackathon's reported $/call.
- No primary source on optimal 3-person division of labour for eval hackathons; the split above is an inference.
