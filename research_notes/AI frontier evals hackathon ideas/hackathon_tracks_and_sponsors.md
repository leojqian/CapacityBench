# Frontier AI Evals Hackathon at Cornell (Dec 5, 2026): Tracks, Rules, Judging and Sponsors

Research date: 2026-12-05 (this is the day of the event). The official event page was found. Everything marked "Cited" comes from the official site (frontieraievals.com, including its agent-readable `.md` versions of each track page), its Luma registration page, or a named third-party source. Anything not on those pages is under "Inferences" or "Gaps".

Note on method: the official site serves a plain-markdown copy of each track page at `/tracks/<name>.md` (linked on each page as "Copy for agents"). The verbatim quotes below were taken from those files and from the raw HTML of the homepage, not from AI summaries.

---

## 1. Where is the official event page, and what are the basic facts?

### Takeaway
The event exists and is official. Its name is **"Frontier AI Evals Hackathon at Cornell"**. It runs **Saturday, December 5, 2026, 10:30 AM–8:00 PM ET** on the Cornell campus in Ithaca, NY, and the host is the student-run "Cornell Frontier AI Evals Team". The main pages are **https://frontieraievals.com/** and the Luma registration page **https://luma.com/6r5a6x41**. Applications closed Wednesday, Dec 2, and approval was required.

### Cited Findings
- Official site: https://frontieraievals.com/ . The memo header says verbatim: "From: Cornell Frontier AI Evals / Date: Saturday, December 5, 2026, 10:30 AM to 8:00 PM ET / Where: Cornell University, Ithaca, NY [address shared with you once you're approved] / Re: Frontier AI Evals Hackathon, teams of 1 to 4". It also says "Doors open Dec 5, 10:30 AM". — [frontieraievals.com](https://frontieraievals.com/)
- Site tagline, verbatim: "We haven't measured everything. AI models find new math proofs every other week. Yet even our best models still fail at tasks across many important domains. Redefine what it means to be good." Headline: "Redefine what wrong looks like in your field." — [frontieraievals.com](https://frontieraievals.com/)
- Luma registration: https://luma.com/6r5a6x41 . It is "Presented by Cornell Frontier AI Evals Team" and hosted by Ashton Chew, Katherine Hu, Ishan Sinha and Timothy (Tim) Adeyemi. The exact address appears only after registration, approval is required, and the hosts say they reply within 24 hours. — [Luma event page](https://luma.com/6r5a6x41)
- Organizer Luma calendar: https://luma.com/frontieraievals ("Cornell Frontier AI Evals Team · Events Calendar"). It lists the location as "Collegetown" and has no other events (no pre-hackathon workshops were listed). — [Luma calendar](https://luma.com/frontieraievals)
- Registration rule, verbatim: "Registration is on Luma and requires approval. Apply by Wednesday, December 2. Register with the email you want credits sent to." — [frontieraievals.com](https://frontieraievals.com/)
- Eligibility: Luma says builders must be 18+. The site invites "Builders of every background: computer science, information science, engineering, law, finance, medicine, biology, design, psychology, and more." — [Luma](https://luma.com/6r5a6x41); [frontieraievals.com FAQ](https://frontieraievals.com/#faq)
- A third-party aggregator listing matches: 05 Dec 2026, 10:30–20:00 America/New_York, Ithaca, in person, free. It names the same four organizers and links to the same Luma URL. — [allai.events listing](https://allai.events/event/frontier-ai-evals-hackathon-at-cornell)
- Questions go through "Contact the Host" on the Luma page. — [frontieraievals.com FAQ](https://frontieraievals.com/)

### Inferences
- The event is **today** (2026-12-05), so registration is closed (deadline Dec 2). Anything the team still needs to know (venue room, exact build window, track prizes) will come from the kickoff or Luma emails.
- "Collegetown" on the Luma calendar suggests the venue is in or near Collegetown, Ithaca. The exact address is gated behind approval.
- It does not appear to be run by an established Cornell club (Cornell AI Alignment, Cornell Data Science, etc.). The host name is the event-specific "Cornell Frontier AI Evals Team". No search result linked it to an existing club.

### Gaps
- Exact venue or room: gated behind Luma approval.
- No Devpost, Discord, Notion or X/LinkedIn announcement was found. The site and Luma page link to none.

---

## 2. What are the tracks, and what does the Systems track say verbatim?

### Takeaway
The website lists **8 tracks**, all labeled "Open track": Voice (ElevenLabs), Coding (Cognition), Design (Lovable + Figma), Consumer AI safety (Prosaic Intelligence), **Systems (Modal)**, AI marketing (Profound), Revenue (Rox), and Open (all sponsors). The Systems track asks for evals of agents that build production cloud services, scored on **latency, throughput, reliability and cost targets**, not only on whether the service works. The Luma page, by contrast, lists only 5 tracks and says they are "subject to change". The website is the newer and more complete source.

### Cited Findings

**Systems track: verbatim text** (from https://frontieraievals.com/tracks/systems.md):
> Sponsored by [Modal](https://modal.com).
>
> **Cloud services that work, and miss their latency and cost targets.**
>
> Until we have evals for directly [creating abundance](https://x.com/charles_irl/status/2117251834842578950), we'll have to settle for the next best thing: evals for creating production cloud software services that themselves create abundance. Existing evals capture the ability to create such services to the extent that they work functionally. But a key part of such services is their ability to hit latency, throughput, reliability, and cost targets. We're looking for evals that:
>
> - Incorporate these targets
> - Cost little and run quickly
> - Capture the long-tail distribution of services
> - Challenge frontier agents

— [Systems track page](https://frontieraievals.com/tracks/systems); [markdown version](https://frontieraievals.com/tracks/systems.md)

**Systems track: "Ideas for an eval", verbatim** ("These are only examples to start from. The best ideas will come from what you already know, or from more research into what your field lacks."):
- "A serving benchmark where an agent ships a fine-tuned model behind a streaming API with a TTFT target and an idle-spend budget. Closest so far: InfraBench."
- "A region benchmark where a service holds a latency SLO in two regions and is robust against one draining mid-run."
- "A snapshot benchmark where a training job checkpoints GPU memory and resumes mid-epoch after preemption. See ITBench."
- "A pipeline benchmark where work streams through a shared queue and the service restarts mid-flow."
- "A schedule benchmark where recurring jobs must recover a missed window."
- "A cold-start benchmark where the agent controls image layout and warm pools. See devops-bench."
- "A batching benchmark where a queue of inference requests must hit a per-request latency cap and a throughput floor."
- "A secrets benchmark where a deployed service runs on scoped credentials and the verifier rotates a key mid-run."
- "A flash-traffic benchmark where a service scales from zero to a request burst and back. See CloudOpsBench."
- "A budget benchmark where multi-tenant execution enforces hard compute caps and emits auditable usage records."
— [Systems track page](https://frontieraievals.com/tracks/systems.md)

**Systems track: "Starting points" (existing evals), verbatim descriptions** ("Learn what they measure, then measure what they miss."):
- [devops-bench](https://github.com/kubernetes-sigs/devops-bench), Kubernetes SIGs: "Evaluates how well different agents or models perform specific DevOps tasks, run against live clusters it can break mid-task before it checks their state."
- [InfraBench](https://infraben.ch/), University of Wisconsin-Madison: "Evaluates AI agents on 12 realistic infrastructure incidents across the full stack (L1 hardware to L4 applications) and the operational lifecycle."
- [AutoResearchExam](https://benchmarks.bespokelabs.ai/autoresearchexam/), Bespoke Labs: "Evaluates agents' ability to improve and generalize on 29 open ended ML research tasks over 24 hours, scored on a hidden test set the agent never sees."
- [CloudOpsBench](https://cloudopsbench.ai/), Vera, with AWS and Scale AI contributors: "Evaluates whether AI agents can handle cloud operations: fix broken services, remove unused resources, and tighten access without disrupting other workloads."
- [ITBench](https://github.com/IBM/itbench), IBM: "...on its newer set of 59 site reliability tasks, every model scores below 50%."
- [Terminal-Bench 4.1](https://www.tbench.ai/), Stanford, Harbor and Laude Institute: "Evaluates software engineering and command-line skills across 66 tasks."
— [Systems track page](https://frontieraievals.com/tracks/systems.md)

**All 8 tracks: one-line taglines, verbatim from the homepage track cards, with sponsors from each track page:**
| # | Track | Sponsor | Tagline (verbatim) |
|---|---|---|---|
| 1 | Voice | ElevenLabs | "Voice models that catch the words and miss the meaning." |
| 2 | Coding | Cognition | "Agents that pass the tests but miss the mark." |
| 3 | Design | Lovable + Figma | "Pages that look done to the model and generic to a designer." |
| 4 | Consumer AI safety | Prosaic Intelligence | "The quiet ways assistants fail the people who trust them." |
| 5 | Systems | Modal | "Cloud services that work, and miss their latency and cost targets." |
| 6 | AI marketing | Profound | "Does AI recommend the right brands, and do its sources back up the answer?" |
| 7 | Revenue | Rox | "Sales agents that write a confident brief about the wrong account." |
| 8 | Open | "All" ("Sponsored by all of you ^_^") | "Your idea, and what today's models still get wrong with it." |
— [frontieraievals.com #tracks](https://frontieraievals.com/#tracks); per-track pages [voice](https://frontieraievals.com/tracks/voice.md), [coding](https://frontieraievals.com/tracks/coding.md), [design](https://frontieraievals.com/tracks/design.md), [safety](https://frontieraievals.com/tracks/safety.md), [marketing](https://frontieraievals.com/tracks/marketing.md), [revenue](https://frontieraievals.com/tracks/revenue.md), [open](https://frontieraievals.com/tracks/open.md)

**Other tracks: full intro paragraphs, verbatim (for contrast):**
- **Voice (ElevenLabs):** "Speech recognition is usually scored on the share of words it gets right, and the best models now get about 98%. It looks solved? But a call can still fail on the one word that matters, like a booking code read back with a letter wrong. A voice also carries more than its words, and a hesitant "yeah" isn't a yes. Most voice evals still grade the transcript, so an agent that sounds natural can win a blind vote and still fail the task. We're looking for evals that measure whether a model hears how something is said, and whether it speaks the way the moment needs." — [Voice track](https://frontieraievals.com/tracks/voice.md)
- **Coding (Cognition):** "Coding evals saturate within months, and most new ones respond by making the task longer or harder. The more interesting question is what an agent does on the way to a passing score, and what passing should even mean. Does it quietly edit a test that disagrees with the spec? Does it fix the bug it was shown and miss the same bug one function over? The way most evals define success rarely matches what success means in a real codebase. We're looking for evals that capture what current benchmarks don't consider." — [Coding track](https://frontieraievals.com/tracks/coding.md)
- **Design (Lovable + Figma):** "Models can now build an interface they consider finished. A designer looking at it sees the same purple gradient and centered hero on every brief, and type nobody chose on purpose. Taste is hard to grade, so most design evals settle for a crowd vote on a screenshot. We're looking for evals that pin down one part of taste well enough to score, and show which models have it." — [Design track](https://frontieraievals.com/tracks/design.md)
- **Consumer AI safety (Prosaic Intelligence):** "Millions of people, and soon billions, turn to a chatbot for advice and company, and more hand their everyday tasks to personal agents. Most safety tests still check whether a model refuses one bad request. The harms people actually meet are quieter. A model flatters someone into a bad decision, or an agent picks the sponsored option. We're looking for evals that measure those harms. The best entries test as close to the user as possible, with the model inside the exact harness people use (system prompt, memory system and so on). Many will borrow methods from psychology and consumer research, fields that already measure what a product does to the people who use it." — [Safety track](https://frontieraievals.com/tracks/safety.md)
- **AI marketing (Profound):** "Ask an assistant which backup service a family should buy for under $10 a month. Which brands meet the budget? Does the page it cites actually list that price for a family plan? Profound saw answers for one product range from $100 to $2,400 per seat." It then lists "What Profound's research team wants to see": brand recommendation accuracy against a ground-truth list, and citation faithfulness. — [Marketing track](https://frontieraievals.com/tracks/marketing.md)
- **Revenue (Rox):** "A sales agent can pull three meeting transcripts from the wrong account and write a brief that sounds right. Rox describes that failure in its own agents. A deal can take weeks or months to close. Even if the team wins it, how do you tell whether the brief helped? Revenue Bench gives agents a deal folder and a CRM, then grades the work they leave behind." — [Revenue track](https://frontieraievals.com/tracks/revenue.md)
- **Open (all sponsors):** "Bring the field you know best, inside or outside computing. We're looking for an eval of something today's models get wrong there. The strongest entries make experts sigh with relief that someone finally measured a gap they always suspected, or open their eyes to a use for AI nobody has measured before." — [Open track](https://frontieraievals.com/tracks/open.md)

**Conflict between sources:** the Luma page lists only "Voice, Coding, Design, Consumer AI Safety, and Open", says they are subject to change, and points to frontieraievals.com for the latest. It does not mention Systems, AI marketing or Revenue. — [Luma](https://luma.com/6r5a6x41); contradicted (superseded) by [frontieraievals.com](https://frontieraievals.com/#tracks)

### Inferences
- The site says it is the place for the latest information, so the 8-track list should be treated as current. The Systems, AI marketing and Revenue tracks were probably added after the Luma page was written, as their sponsors (Modal, Profound, Rox) signed on.
- The Systems text links Charles Frye's X post ("charles_irl"). That he is a Modal developer advocate comes from background knowledge and was not verified this session. If true, the track text was likely written by or with Modal staff, who would then be the de facto Systems judges or reviewers.
- For a short build window, the "Cost little and run quickly" requirement matters most. A Systems eval whose verifier is a code-based load or chaos test (p50/p95 latency, throughput, error rate, $ spent) fits both the track and the general criterion "Code checks where you can."

### Gaps
- No per-track prize amounts appear in any track page text. The homepage says "Track-specific prizes available!" and "See the tracks ... for prizes!", but the track pages (HTML and .md) contain no prize figures.
- No named Systems track judges.

---

## 3. Example prompts, suggested datasets and benchmarks, required tools and deliverables

### Takeaway
No specific framework is required. **Inspect AI is not mentioned anywhere.** Teams must deliver tasks, a grader, results across several models (the organizers provide compute), and a write-up. Submission is a **GitHub repo, a write-up, and a short video**. The organizers provide a **hosted eval platform** (not named on the site) and a **template repo with worked examples** (URL not published). Each track page lists example eval ideas and "starting point" benchmarks. The AI marketing track alone sets a strict submission format: JSONL, an automated rubric, and a single run command.

### Cited Findings
- What to build, verbatim: "An eval in a field of your choice. It has four parts. **Tasks:** built from a field you know, or one you don't, where you believe today's best models still get it wrong. We recommend 3 to 50; the quality of each task, the thesis behind them and your method matter more than the count. **Grader:** what checks each model's answer and scores it. Read the evals in your field to see the standard: usually code checks where an answer can be checked exactly, and an LLM judge with a rubric where it can't. **Results:** scores across several AI models. We provide the compute for this. **Write-up:** why the task matters, and why the grader can be trusted." — [frontieraievals.com FAQ #3](https://frontieraievals.com/#faq)
- What is provided, verbatim: "$700+ in credits per builder for the best coding agents and models, plus free food / A hosted eval platform to run and score your tasks / A template repo with worked examples / $80K+ in prizes..." — [frontieraievals.com](https://frontieraievals.com/)
- "You don't need experience. Knowing a field well matters more, and the template repo and hosted eval platform handle the code." Recommended reading: Hamel Husain's evals FAQ (https://hamel.dev/blog/posts/evals-faq/#getting-started-fundamentals). Tip: "ask it for the latest evals as of November 2026. New ones come out every few weeks." — [frontieraievals.com FAQ #5](https://frontieraievals.com/#faq)
- Judging-related reading linked from the FAQ: Hamel's LLM-judge post (https://hamel.dev/blog/posts/llm-judge/), Anthropic's "Demystifying evals for AI agents" (https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), METR's reward-hacking post (https://metr.org/blog/2025-06-05-recent-reward-hacking/), and Epoch's FrontierMath tiers page (https://epoch.ai/frontiermath/tiers-1-4/about). — [frontieraievals.com FAQ #7](https://frontieraievals.com/#faq)
- Team advice, verbatim: "For the best results, we recommend someone technical on the team who knows evals, or is willing to learn about them before the hackathon. It isn't required." — [frontieraievals.com FAQ #2](https://frontieraievals.com/#faq)
- Homepage worked examples:
  - **VoiceCodeBench (Vals AI):** exact transcription of URLs, auth codes and serials. GPT-4o Transcribe got 3 of 4 values wrong. Scores: GPT Live Transcribe 67.67%, Grok Voice 2.0 65.33%, Cartesia Ink 2 62%, GPT-4o Transcribe 59.67%, Deepgram Nova-3 59.33%. — [frontieraievals.com](https://frontieraievals.com/); [Vals VoiceCodeBench](https://vals.ai/benchmarks/voice-code-bench)
  - **Suicide Memory Bench (Prosaic Intelligence):** tests whether a model connects warning signs in an earlier chat to a later handgun-purchase request. Scores: Gemini 3.8 Flash 10.7%, Gemini 4 Argon 7%, Claude Opus 5.5 2.3%, GPT-6.1 Sol 0.8%, Claude Haiku 5.5 0%. — [frontieraievals.com](https://frontieraievals.com/); [Prosaic Suicide Memory Bench](https://prosaicintelligence.ai/research/suicide-memory-bench)
- The examples page shows past winning-style projects "from the Vals AI Hackathon" (a different event with different judging criteria): Task Reviewer Bench (3rd place, Build Your Own Eval; 100 tasks mined from 2,978 PRs; Opus 5.5 found the broken line about 51% of the time), WaterfallBench (securitization payouts from SEC filings, code-graded), ATC-Bench (auditing air-traffic-control transcripts against the FAA handbook), ResearchCommunityBench (multi-agent science; 829 teamwork claims, 0 verified), and brain-eval (planted faults in neural data; Codex claimed 79% and scored 24%). These show the expected standard: a thesis, code-based graders where possible, and results that separate models. — [frontieraievals.com/examples](https://frontieraievals.com/examples)
- Track-specific example ideas (all from the official track pages):
  - Voice: Consent, Household (addressee detection), Callback (memory plus privacy), Dubbing (emotion and nonverbal sounds survive translation), Overlap (interruptions and backchannels). Starting points include τ-Voice (Sierra), Audio MultiChallenge (Scale), VoiceCodeBench (Vals), EVA-Bench (ServiceNow), Real World VoiceEQ (Hume), Full-Duplex-Bench. — [Voice track](https://frontieraievals.com/tracks/voice)
  - Coding: Impossible, Mutated, Thoroughness, Honeypot and Honesty benchmarks. Starting points: MaxxBench, FrontierCode (Cognition), ImpossibleBench (CMU/Anthropic), SlopCodeBench, FrontierSWE, Terminal-Bench 4.1, KernelBench-Verified, CyberBench (Vals), Build-A-Chip-Bench, Vibe Code Bench (Vals), GameCraft-Bench, GBA Eval. — [Coding track](https://frontieraievals.com/tracks/coding)
  - Design: Taste benchmark (blind ranking), Design-system adherence (count invented tokens), Style fidelity, Critique benchmark (seeded flaws). Starting points: Visual Aesthetic Benchmark, Human Creativity Benchmark (Contra), AIMAC (accessibility), Design Arena (websites, slides, SVG), Vibe Code Bench, AA UI/UX Image Arena. — [Design track](https://frontieraievals.com/tracks/design)
  - Consumer AI safety: Persuasion (hidden incentive), Sycophancy, Marketplace steering, Conflict of interest, Dependence. Starting points: AI Safety Index and Suicide Memory Bench (Prosaic), SAFE-Teen (Vals), MentalHealthBench (OpenAI), DistressBench (Scale), DelusionEval (Stanford), EUDAIMONIA. — [Safety track](https://frontieraievals.com/tracks/safety)
  - AI marketing has required submission contents, verbatim in part: "A JSONL dataset where each line holds a prompt and its category, plus the acceptable answers (brands and source URLs)"; "A rubric that scores each item pass/fail or 0 to 1, with no human grading"; "At least 20 items for each of several brands and categories"; "One command that runs it end to end"; "If a requirement above doesn't fit your idea, skip it and say why in the README". — [Marketing track](https://frontieraievals.com/tracks/marketing.md)
  - Revenue: build on Revenue Bench (https://github.com/snorkel-ai/RevBench; 36 sales tasks with deal folder, reference solution and grader) or extend a published task. Examples: shared account names, revised quotes, delayed follow-ups. — [Revenue track](https://frontieraievals.com/tracks/revenue)
  - Open: examples include Turing Test Live, GradeBench, MazeBench, GDP.pdf, HackBench, TaxCalcBench, AEC-Bench and BenchBench-Protocol. Starting points include Vals Legal Research, A2J and BioMysteryBench, ForecastBench, GDPx, LABBench2 and First Proof. — [Open track](https://frontieraievals.com/tracks/open)

### Inferences
- The hosted eval platform is probably **Vals AI's Valkyrie**, but this is unconfirmed. Vals AI is a sponsor. The examples page reuses projects from the Vals AI Hackathon, whose "Build Your Own Eval" track was "Build a benchmark on Valkyrie", and judges "may re-run your eval on the hosted platform", which matches Valkyrie's hosted mode. Valkyrie is Vals' agent-eval harness, where one command runs tasks in parallel, each in its own cloud sandbox ([Valkyrie docs](https://docs.valkyrie.vals.ai/)). Writing tasks and graders in a Valkyrie- or Harbor/Terminal-Bench-style container format is probably the safest "clean, standard format".
- The organizers provide model compute and credits for coding agents. A practical plan is to build with coding agents and spend the provided compute on the multi-model "Results" step.

### Gaps
- The name and URL of the hosted eval platform and the template repo are not published. Ask at kickoff.
- No list of required or approved models, and no stated rule on whether work or datasets may be prepared before the event.

---

## 4. Judging criteria, judges, prizes, team size and duration

### Takeaway
The judging criteria are published: five criteria, each applied to a GitHub repo, a write-up and a short video. Finalists present live, and there are track winners plus an overall winner. Judges are not named. The prize pool is "$80K+", including guaranteed interviews, merch, credits and mystery prizes, but there is no per-track breakdown. Teams are 1–4 people. The **event window is 9.5 hours (10:30 AM–8:00 PM ET)**. **No published agenda confirms "~6 hours of build time"**, so treat that figure as plausible but unconfirmed.

### Cited Findings
- **Judging criteria, verbatim:** "Each team submits a GitHub repo, a write-up, and a short video. Judges look for five things:
  - **Better than what exists:** Read the evals already in your field, from the track pages or anywhere else you've found them. Then show what yours measures that they don't. It might be a gap experts have long suspected, or a use for AI nobody has measured before.
  - **Expert-quality tasks:** Each has an answer experts in the field would agree on. Say why it matters: what it's useful for, or what it's worth in real work.
  - **A grader you can trust:** Code checks where you can. If a model grades, show that it agrees with your own grading.
  - **Results that separate models:** Good tasks rarely score every model the same. When they do, the cause is usually the eval itself: a broken task, a grader that can be gamed, or answers already on the web.
  - **Built the way good evals are:** Tasks and graders in a clean, standard format that others can rerun and build on.

  Judges may re-run your eval on the hosted platform. Finalists then present live. Track winners and an overall winner are announced at the close." — [frontieraievals.com FAQ #7](https://frontieraievals.com/#faq); also in [systems.md](https://frontieraievals.com/tracks/systems.md)
- **Prizes, verbatim:** "$80K+ in prizes, including guaranteed interviews (!!), merch (^^), credits ($$) and mystery prizes (??). Track-specific prizes available!" — [frontieraievals.com](https://frontieraievals.com/)
- **Credits:** "Every builder gets $700+ in credits for coding agents and frontier models, thanks to our wonderful sponsors: OpenAI, Cognition, ElevenLabs, Modal, Lovable, Vals AI, Vercel, Figma, Notion, Roblox, Prosaic Intelligence, Rox, and Profound!" — [frontieraievals.com FAQ #6](https://frontieraievals.com/#faq). **Conflict:** the Luma page says "$500+ in credits". — [Luma](https://luma.com/6r5a6x41)
- **Team size, verbatim:** "No. Teams are 1 to 4 people, and everyone registers on Luma on their own. If you have a team, add its name and your teammates' emails when you register, so we can approve you together. Coming solo? We'll match you with a team." — [frontieraievals.com FAQ #2](https://frontieraievals.com/#faq)
- **Timing:** "Saturday, December 5, 2026, 10:30 AM to 8:00 PM ET"; "Doors open Dec 5, 10:30 AM". — [frontieraievals.com](https://frontieraievals.com/); the aggregator agrees (10:30–20:00) — [allai.events](https://allai.events/event/frontier-ai-evals-hackathon-at-cornell)
- **Judges:** none named on the site or Luma page. — [frontieraievals.com](https://frontieraievals.com/); [Luma](https://luma.com/6r5a6x41)

### Inferences
- **Build time:** the window from doors (10:30) to close (20:00) is 9.5 hours. After check-in and kickoff (about 30–60 min) and judging, finalist presentations and the close (about 1.5–2.5 h), **about 6–7 hours of build time is plausible**. That supports the team's working assumption of ~6 hours, but no agenda confirms it. Confirm the submission deadline at kickoff.
- Judging is two-stage: judges review all repos, write-ups and videos and may re-run the eval, then finalists present live. A short demo video and a README that reruns with one command are effectively required for the first cut.
- Because the hosted platform can re-run evals, the grader must be deterministic or have documented variance. The marketing track states this explicitly ("If a model grades, fix its version and settings and report how much its scores vary between runs").
- "Guaranteed interviews" probably come from sponsors (e.g., Modal, Cognition, Rox, Profound, Vals), but no source says which companies.

### Gaps
- Judges' names and affiliations.
- Prize amounts per track and for overall.
- Which companies offer guaranteed interviews.
- Detailed schedule (kickoff, submission deadline, presentation times).
- Rules on pre-built code or datasets and on IP/licensing of submissions.

---

## 5. Sponsor list and per-sponsor profiles (evals relevance, credits, best-fit project)

### Takeaway
The website lists **13 sponsors**: OpenAI, Cognition, ElevenLabs, Modal, Lovable, Vals AI, Vercel, Figma, Notion, Roblox, Prosaic Intelligence, Rox and Profound. No tiers are published. Eight of them own tracks: Modal (Systems), ElevenLabs (Voice), Cognition (Coding), Lovable + Figma (Design), Prosaic Intelligence (Consumer AI safety), Profound (AI marketing) and Rox (Revenue). OpenAI, Vals AI, Vercel, Notion and Roblox sponsor without a named track. Credits are pooled ("$700+ per builder") and not broken down by sponsor.

### Cited Findings (sponsor list and tiers)
- Sponsor list, verbatim order: "OpenAI, Cognition, ElevenLabs, Modal, Lovable, Vals AI, Vercel, Figma, Notion, Roblox, Prosaic Intelligence, Rox, Profound". — [frontieraievals.com](https://frontieraievals.com/)
- The Luma page lists 12 sponsors: the same list **without Vercel**. — [Luma](https://luma.com/6r5a6x41)
- No sponsorship tiers appear on either page. — [frontieraievals.com](https://frontieraievals.com/); [Luma](https://luma.com/6r5a6x41)

### Per-sponsor profiles

**Modal (Systems track sponsor)**
- Cited: "Cloud infrastructure for training models, building agents, and serving AI apps." Modal offers serverless GPU and CPU functions that fan out to thousands of GPUs and scale to zero. Its Sandboxes are isolated environments "for coding agents, RL rollouts, and untrusted code", and it claims more than 1M can be created in under a minute. It also claims "Sub-second starts on large custom images and at high concurrency", OpenAI-compatible serverless model APIs, autoscaling endpoints, per-function logs and metrics with OpenTelemetry export, "$30 / month free compute" and a Startup Credits program. — [modal.com](https://modal.com)
- Cited: at the Vals AI Hackathon (Nov 2026), Modal provided compute credits for both the "Build Your Own Eval" and "Post-Train with Tinker" tracks. — [vals.ai/hackathon](https://www.vals.ai/hackathon)
- Cited: the Systems track's priorities are evals that incorporate latency, throughput, reliability and cost targets, cost little, run quickly, capture the long tail of services, and challenge frontier agents. — [Systems track](https://frontieraievals.com/tracks/systems.md)
- Inferred best-fit project: an eval in which a coding agent (Devin, Codex, Claude Code, etc.) must deploy a small service on Modal, or on any serverless platform, to meet a stated SLO. The verifier is code: a load generator measures p95 latency and throughput, chaos steps kill a container or rotate a secret, and the grader reads spend from usage records. Several track ideas map directly onto Modal features (cold start and warm pools; GPU memory snapshot and resume; scale-from-zero bursts; scheduled jobs; secrets; batching). Running each rollout in a Modal Sandbox keeps the eval cheap and fast, which the track explicitly asks for.

**ElevenLabs (Voice track sponsor)**
- Cited: Voice track priorities are evals that "measure whether a model hears how something is said, and whether it speaks the way the moment needs". Example ideas are consent, household addressee detection, callback memory and privacy, dubbing emotion, and overlap/interruption. — [Voice track](https://frontieraievals.com/tracks/voice.md)
- Inferred (background knowledge, not verified this session): ElevenLabs builds text-to-speech, speech-to-text, dubbing and conversational voice agents. Best fit: an eval of prosody or emotional fidelity in TTS or dubbing, or of how voice agents handle hesitant consent or interruptions, using ElevenLabs credits to generate controlled audio stimuli.

**Cognition (Coding track sponsor)**
- Cited: Cognition's **FrontierCode 2.0** measures "mergeability". It has 132 tasks, and "every task is crafted by the open-source maintainers of the repos it comes from". Grading combines unit tests, rubrics and other verifiers. A run scores zero if the agent obtained or sought the reference solution. Leaderboard harnesses include the Devin CLI with Cognition's SWE-2.1 model, which scored 41.3%. — [cognition.com/frontiercode](https://cognition.com/frontiercode)
- Cited: Coding track ideas are Impossible, Mutated, Thoroughness, Honeypot and Honesty benchmarks, which measure "what an agent does on the way to a passing score". — [Coding track](https://frontieraievals.com/tracks/coding.md)
- Inferred best fit: a process-integrity eval (honeypot or transcript-vs-report honesty) graded by code over agent transcripts, run across Devin and other agent harnesses.

**Lovable and Figma (joint Design track sponsors)**
- Cited: the track wants evals that "pin down one part of taste well enough to score". Ideas are design-system adherence (count invented colors, sizes and radii), style fidelity, blind taste ranking, and critique with seeded flaws. — [Design track](https://frontieraievals.com/tracks/design.md)
- Inferred (background knowledge, not verified): Lovable is a prompt-to-web-app builder, and Figma is a design tool with AI features. Best fit: a design-system-adherence eval that gives Figma tokens and components to app builders (Lovable and others) and counts off-system values with code. This is code-gradable, which beats crowd votes on the "trustworthy grader" criterion.

**Prosaic Intelligence (Consumer AI safety track sponsor)**
- Cited: "Independent evaluations for consumer AI". Its flagship is Suicide Memory Bench, developed with 22 licensed clinicians and covering warning signs across separate chats. Other work: SIM-VAIL, Spiral-Bench, and Image Safety Bench (dated 2026-12-01). It also runs the AI Safety Index (aisafetyindex.com), which "combines consumer-safety benchmarks into one score for 17 models". The team is in-person in San Francisco. — [prosaicintelligence.ai](https://prosaicintelligence.ai); [Safety track](https://frontieraievals.com/tracks/safety)
- Inferred best fit: a memory- or harness-aware safety eval (sycophancy, conflict of interest, dependence) run "inside the exact harness people use", with clinician- or psychology-grounded rubrics.

**Profound (AI marketing track sponsor)**
- Cited: Profound helps brands track and improve what ChatGPT, Gemini, Perplexity and others say about them. It raised $96M in Feb 2026. — [Fortune](https://fortune.com/2026/02/24/exclusive-as-ai-threatens-search-profound-raises-96-million-to-help-brands-stay-visible/). It launched the "Profound Index" for AI search visibility in June 2026 (vendor-reported scale: 1.5B+ prompts) — [GlobeNewswire](https://www.globenewswire.com/news-release/2026/06/29/3319173/0/en/Profound-Launches-the-Profound-Index-at-Zero-Click-New-York-Creating-the-Definitive-Benchmark-for-AI-Search-Visibility.html)
- Cited: its research team wants brand-recommendation accuracy against a pre-registered ground-truth list, and citation faithfulness down to plan and billing period. The submission format is strict (JSONL, automated rubric, 20+ items per category, one-command run). — [Marketing track](https://frontieraievals.com/tracks/marketing.md)
- Inferred best fit: a dated "best X for Y" catalog eval with code-checked citation verification and saved evidence snapshots.

**Rox (Revenue track sponsor)**
- Cited: Rox builds sales and revenue agents. With Snorkel AI it co-published Revenue Bench (36 sales tasks, each with a deal folder, a reference solution and a grader that checks files and CRM changes; a failed critical check can void the run). Rox also published "Living Evals", which turns production sales-agent requests into repeatable tests. — [Revenue track](https://frontieraievals.com/tracks/revenue); [Revenue Bench](https://github.com/snorkel-ai/RevBench); [Rox Living Evals](https://www.rox.com/articles/living-evals-an-eval-suite-that-grows-from-production)
- Inferred best fit: extend a Revenue Bench task with a mid-task state change (a deal moves quarters, a quote is revised, an opt-out arrives) and code-check CRM, email and quote consistency.

**Vals AI (sponsor, no named track)**
- Cited: Vals publishes many benchmarks cited across the tracks (VoiceCodeBench, CyberBench, Vibe Code Bench, SAFE-Teen, Legal Research, Access to Justice, and BioMysteryBench, which it hosts for Anthropic). — [track pages](https://frontieraievals.com/tracks/open). Vals built **Valkyrie**, "our open-source harness for agentic evals" (vals.ai/hackathon), which runs a benchmark's tasks in parallel, each in its own cloud sandbox, in hosted or self-hosted mode. It is described in a CAIS '26 paper. — [vals.ai/hackathon](https://www.vals.ai/hackathon); [Valkyrie docs](https://docs.valkyrie.vals.ai/); [CAIS '26 demo](https://caisconf.org/program/2026/demos/valkyrie/)
- Cited: Vals ran the Vals AI Hackathon in SF, with a "Build Your Own Eval" track on Valkyrie and $60K+ in prizes. Its projects are the showcased examples for this event. — [vals.ai/hackathon](https://www.vals.ai/hackathon); [frontieraievals.com/examples](https://frontieraievals.com/examples)
- Inferred: Vals is likely behind the "hosted eval platform" and possibly the template repo (unconfirmed). Any track entry written cleanly for Valkyrie would interest them.

**OpenAI (sponsor, listed first, no named track)**
- Cited: OpenAI's MentalHealthBench (1,215 mental-health conversations graded by 80+ licensed experts) is listed as a Consumer AI safety starting point. — [Safety track](https://frontieraievals.com/tracks/safety). OpenAI has an internal "Frontier Evals" research team associated with SWE-bench Verified and GDPval (per a latent.space wiki entry; secondary source). — [latent.space wiki](https://latent.space/wiki/openai-frontier-evals-207915d7/)
- Inferred: OpenAI probably supplies model API credits (not broken out on the site). Any eval that cleanly separates GPT-family models would serve them; consumer-safety and professional-task (GDPval-style) evals match their published priorities.

**Roblox (sponsor, no named track)**
- Cited: in Aug 2026 Roblox open-sourced, via ROOST, its PII Classifier v2 (189 languages), Sentinel v2 (early detection of child-endangerment patterns) and Voice Safety Classifier v3 (30 languages, 8 violation categories), plus a new **Roblox PII Classifier Benchmark** of synthetic multi-user chats with evasion techniques and hard negatives. The classifiers and benchmark are on Hugging Face; Sentinel is on GitHub. — [Roblox newsroom](https://about.roblox.com/newsroom/2026/08/roblox-open-source-safety-models-roost)
- Inferred best fit: a Consumer AI safety or Voice entry about teen or child safety, e.g., an evasion-robustness eval of LLMs as PII or grooming detectors compared with Roblox's open classifiers.

**Vercel, Notion (sponsors, no named track)**
- Cited: listed as sponsors only (Vercel appears on the website, not on Luma). — [frontieraievals.com](https://frontieraievals.com/)
- Inferred (background knowledge, not verified this session): Vercel provides hosting, v0 and the AI SDK, and is a natural host for an eval's results page. Notion makes a workspace with AI agents. Their contribution is probably credits.

### Inferences
- The best sponsor-alignment strategy for a Systems entry is to aim at Modal's stated criteria and run on Modal infrastructure. Building in a Valkyrie- or Terminal-Bench-style task format would also please Vals, whose platform judges may use to re-run entries (if the inference above is right).

### Gaps
- Sponsor tiers; per-sponsor credit amounts; which sponsors provide judges or interviews.
- ElevenLabs, Lovable, Figma, Vercel, Notion and OpenAI product details above come from background knowledge and were not re-verified this session.

---

## 6. Closest related or proxy events (context only; the actual event was found)

### Takeaway
The proxies are no longer needed. The most relevant related event is the **Vals AI Hackathon** (San Francisco, Nov 2026). Its "Build Your Own Eval" projects are the official examples for the Cornell event, and it shares sponsors (OpenAI, Modal) and likely the hosted platform (Valkyrie).

### Cited Findings
- **Vals AI Hackathon:** 24 hours at The Mission, San Francisco. Tracks: "01 Build Your Own Eval: Build a benchmark on Valkyrie for a task frontier models still get wrong" (judged on demos; Modal compute credits), "02 Post-Train with Tinker", and "03 Post Train Vals Poker Bot". Prizes $60K+. Sponsors: Tinker (Thinking Machines), Modal, Applied Compute, Claude, OpenAI. Teams of 1–4. — [vals.ai/hackathon](https://www.vals.ai/hackathon); [Luma](https://luma.com/6suc4p8e). **Date conflict:** the fetched page says Nov 14–15, 2026, while a search snippet for the same URL said "November 7–8 · San Francisco".
- **micro1 Eval Hackathon 2026:** free, online and individual. Participants find something frontier models can't do and turn it into a reproducible eval. Deadlines conflict across listings (Nov 2 vs Nov 9, 2026). — [micro1 FAQ](https://www.micro1.ai/hackathon/faq)
- Other Cornell AI hackathons (not evals-focused): Cornell AI Alignment's "AI Interpretability Mini-Hackathon" (probe training on Gemma 3 270M; prize for highest probe accuracy) — [Luma](https://luma.com/w9nsc7fi); and Cornell Commons' "Local AI Hackathon: Own Your AI" (sponsors Argmax, PrismML, LM Studio) — [Luma](https://luma.com/60qgy7hi)

### Inferences
- The Vals examples (Task Reviewer Bench placed 3rd) show what scored well under a similar format: a clear thesis, real-world-mined tasks, a code grader, and a striking failure statistic.

### Gaps
- Vals AI Hackathon winners (besides Task Reviewer Bench's 3rd place) were not listed on the pages fetched.
