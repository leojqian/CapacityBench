# 06: a venue for the paper, and first drafts of its related-work, introduction and method sections, with two figures

**Who:** a teammate. **Cost:** $0, no Modal. **Size:** three to five days. **Can start now.**

The paper's results depend on the tier (c) test and the model run, which aren't done. Everything else can be drafted now. This task writes the parts that don't depend on those results.

## What to write

On branch `task-06-paper-drafts`, under `docs/paper/`:

1. **`related-work.md`.** LLM and agent benchmarks for systems work; GPU serving simulators (for example Vidur, LLMServingSim, DistServe, Splitwise); serverless autoscaling and cold starts; simulation validation (equivalence tests, pre-registration). Use the 15 research rounds in `docs/research/` as the starting reading list (its README lists them). Every claim about a paper cites it, with a link to a page you opened yourself.
2. **`introduction.md`.** The problem (agents asked to choose GPU deployments), why a simulator-graded benchmark, what CapacityBench is, the contributions. Source: `docs/thesis.md` and `docs/v2/redesign-spec.md`.
3. **`method.md`.** Tasks, traffic, GPU speed figures, the simulator, the oracle and scoring, baselines, and how the simulator is validated on real GPUs (describe the procedure; leave its results as `[TBD: tier (c) results]`). Source: `docs/thesis.md` A5–A6, `docs/v2/preregistration.md`.
4. **Two figures**, made by one script, `analysis/paper_figures.py`, that reads only committed data:
   - traffic realism: our generated traffic against the real-trace reference (`data/v2/realism_reference.json` and the generator), on the measures the realism check uses;
   - the earlier B1.8a GPU test: per GPU and load, the ratio of simulated to measured p95 with its interval and the ±10% band. Its results and verdicts are in the B1.8a rows of `docs/v2/preregistration.md` and its measured file under `data/measured/`.
   Output goes to `docs/paper/figures/` as SVG.
5. **`venues.md`: where to submit.** Do this first; the venue's page limit, template and rules shape the drafts. List 5 to 8 candidate venues (conferences, their datasets-and-benchmarks tracks, and workshops) where an LLM-agent benchmark for ML systems work fits, for example NeurIPS Datasets and Benchmarks, MLSys, ICLR, and systems or agent-evaluation workshops. One table, a row per venue, with:
   - the venue and track, and a link to its official call for papers, which you opened yourself;
   - the submission deadline (with time zone) and, if any, the abstract deadline;
   - the page limit, the template, and whether review is double-blind;
   - artifact, code or reproducibility requirements, and whether a benchmark or negative result is welcome;
   - fit: one line on why it suits CapacityBench or not.
   Put the as-of date at the top. Then a short recommendation (first choice and backup) with the reason. Timing to plan around: the GPU-test results are expected around 1 January 2027; rebuilding the task set and the model run come after, and the model run needs its own go-ahead.

## Rules

- **Don't state or guess any tier (c) result**, and don't read tier (c) data (it isn't in the repo until it is analysed). Write `[TBD: tier (c) results]` where it would go.
- Numbers come from committed files or `docs/thesis.md`; say which beside each number in a comment or footnote.
- Plain, short sentences. Define every term the first time you use it.
- Use matplotlib only (already a dependency); don't add packages. The script is deterministic: running it twice gives identical files.
- No absolute local paths, usernames or emails.

## Acceptance criteria

`P=.venv/bin/python`

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-1 | The venue list and the three drafts exist | `ls docs/paper/{venues,related-work,introduction,method}.md` | four files |
| AC-2 | Every paper named in related work is linked | `grep -c '](http' docs/paper/related-work.md` | at least 15 |
| AC-3 | No tier (c) result is stated | `grep -n -i 'tier (c)' docs/paper/*.md` | each hit is a `[TBD: tier (c) results]` placeholder or a description of the procedure, not a number |
| AC-4 | The figures are made from committed data | `PYTHONPATH=$PWD $P analysis/paper_figures.py && git status --porcelain docs/paper/figures` | exit 0; after committing the figures once, a rerun leaves no changes |
| AC-5 | No local paths | `grep -rnE '/Users/\|/home/\|@gmail' docs/paper analysis/paper_figures.py \| wc -l` | `0` |
| AC-6 | The venue shortlist exists, with a linked call for papers per row and a recommendation | `grep -c '](http' docs/paper/venues.md` and `grep -ci '^## recommendation' docs/paper/venues.md` | at least 5, and `1` |
| AC-7 | The suite still passes | `PYTHONPATH=$PWD $P -m pytest -q -o addopts=""` | 0 failed |

## Hand-back

Open a PR into `v2-integrate`. Leo reviews and merges. Expect a round of edits: these are first drafts.
