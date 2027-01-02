# Datasheet: CapacityBench task sets

Follows the sections of Gebru et al., "Datasheets for Datasets" (arXiv:1803.09010). It covers the v2 scored set
`data/v2/tasks.jsonl` (the main subject) and the v1 set `data/tasks.jsonl`. Machine-readable metadata for the v2
set is in [`croissant.json`](croissant.json). Sources: [`docs/thesis.md`](docs/thesis.md) (A5, A6, A9),
[`docs/v2/preregistration.md`](docs/v2/preregistration.md) (sections 1, 9, 10 and Deviations) and
[`data/v2/README.md`](data/v2/README.md).

## Motivation

- **Purpose.** To evaluate whether an AI agent can pick a Modal deployment configuration (GPU, batching and
  autoscaling settings) that meets a p95 latency limit, a served-fraction floor and an idle-spend budget on traffic it
  never saw, at low cost.
- **Creators.** Leo Qian (copyright holder). The repository's `website/` was written by Gavin Nguyen and its `probe/`
  by William Chen. The project began as a team entry to the Systems track (sponsored by Modal) of the Frontier AI Evals
  Hackathon at Cornell, 2026-12-05.
- **Funding.** GPU work used Modal credits. No other funding statement has been made.

## Composition

- **Instances.** One instance is one capacity-planning task: a batched inference endpoint (GPU options, prices,
  latency tables, cold starts), a traffic specification, targets, the configuration grid, trace seeds and trace
  hashes, the oracle configuration and costs, and non-LLM baseline results.
- **Counts.** v2: 129 tasks in 48 cells (3 traffic shapes, 4 profiles, 4 tightness levels; 1 to 3 tasks per cell).
  sha256 `24717be88c70c57c813c52175313d6ed12b26dd95c660fce641b1d23d83b1ac7`. v1: 24 tasks, sha256
  `ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5`.
- **Profiles (v2).** `rerank-std` and `rerank-deep` (BAAI/bge-reranker-v2-m3), `rerank-qwen3-std`
  (Qwen/Qwen3-Reranker-0.6B, no T4) and `embed-bge-m3-k8` (BAAI/bge-m3).
- **Sample or population.** A single draw from a generator. The set was drawn once and accepted as it fell.
- **Labels.** The oracle is the cheapest grid configuration that meets every target on at least 4 of 5 oracle traces.
  It is computed, not annotated. No human or LLM labelling.
- **What is not stored.** Request traces are not stored. Each is regenerated from its seed and checked against a
  stored hash.
- **Splits.** No train split; the data is for evaluation only. Seeds are split by role: development (load tests),
  oracle, validation (acceptance) and held-out (grading).
- **Errors and noise.** 27 of the 129 oracles pass fewer than 4 of 5 held-out traces (reported, never used to
  reject). See "Uses" for the simulator's limitations.
- **Confidential or personal data.** No personal or sensitive data about any person, and no offensive content.
  Traffic is synthetic. One provenance record (`data/v2/scored_seed.json`) names the maintainer's GitHub handle, and
  measurement files contain cloud container IDs.
- **Public answers.** Seeds and oracle answers are in the public files, so models trained after publication may have
  seen them. Every v2 record carries a canary string in its `canary` field; it is a request to keep the data out of
  training corpora, not a guarantee.

## Collection process

- **Latency tables.** Batch latency, overheads and cold starts were measured on real Modal GPUs in December 2026
  (`modal_profiling/`; raw files in `data/measured/`) and turned into profile tables by a rule fixed before the final
  sweep. GPU prices are Modal list prices taken at a point in time. The v1 tables are synthetic; only the v1
  `embed-small` cold starts were measured (BAAI/bge-small-en-v1.5).
- **Traffic.** Synthetic, drawn by `capacitybench/generate_v2.py` (v1: `capacitybench/generate.py`).
- **Public traces.** Azure Functions 2021, Azure LLM inference 2023 and 2024, BurstGPT (all CC BY 4.0) and the
  Mooncake FAST25 traces (Apache-2.0) were used only for derived numbers: the realism reference that labels tasks and,
  for Azure LLM 2024, the fit of the sub-second traffic parameters. No trace is redistributed.
- **Seeding.** The v2 generator seed came from a public randomness beacon round named in a pushed commit before the
  round was published (preregistration section 9).
- **People.** No human subjects, so no consent or ethical review was sought.

## Preprocessing, cleaning and labelling

- Generation applies acceptance filters and substitutes slots that cannot be filled (2 substitutions in v2).
- The measured latencies are pooled, made monotone and completed by the registered build rules
  (`data/v2/profiles_v2b.json` records the rule and source hashes).
- Raw measurement files are kept in `data/measured/`. The third-party traces are not.

## Uses

- **Used for.** The v1 hackathon evaluation (results in `results/`). The v2 study is pre-registered; no scored v2
  model run existed when this datasheet was written.
- **Suitable for.** Evaluating agents' planning against the stated service model.
- **Not suitable for.** Training or fine-tuning; choosing real deployments; predicting real Modal latency or cost;
  ranking GPUs.
- **Limitations that affect use.**
  - The latency scale and the p95 targets come from the simulator's service model. A score does not say that a
    configuration would meet its targets on real Modal.
  - Only `rerank-std`, 1 of the 4 v2 profiles, has end-to-end validation evidence, and that evidence established T4,
    L4 and A10 only. 75 of the 129 oracles use L40S or A100-40GB.
  - Behaviour and prices are Modal-specific; the autoscaler is a documented simplification.
  - Some knobs are weakly tested: `wait_ms` is 0 in every v2 oracle, `max_containers` is 4 in 116 of 129, and no
    oracle uses the T4.
  - A no-LLM shortcut (`template_probe`) reaches a mean score of 0.517 on the v2 set.
- **Reference platform: arm64.** The stored trace hashes are reproduced on arm64. On x86_64 with the same NumPy
  version, trace values differ at about 1e-10 ms (in our check, 1,600 of 1,935 v2 trace hashes and all 496 gap-table
  hashes differed), so the grader refuses to score there. It fails loudly and never scores silently on different
  traces.

## Distribution

- Public on GitHub: <https://github.com/leojqian/CapacityBench>. The v2 set is at the `frozen-v2.1` tag.
- No DOI and no dataset-hub mirror yet.
- **Licence.** Code: MIT ([`LICENSE`](LICENSE)). The files under `data/`: CC BY 4.0 ([`data/LICENSE`](data/LICENSE),
  which also lists the third-party sources). Copyright Leo Qian. [`NOTICE`](NOTICE) lists what neither licence covers,
  including `website/`, `probe/` and the evaluation logs (`logs*/`; the model providers' terms on outputs apply).
- No export control or regulatory restriction is known to the maintainer.

## Maintenance

- **Maintainer.** Leo Qian, through GitHub issues on the repository.
- **Versioning.** Task sets and graders are frozen at git tags (`frozen-v1`, `frozen-v2`, `frozen-v2.1`). A change
  to a frozen file needs a new tag and a disclosure (AGENTS.md rule 10).
- **Errata.** Thesis A9 and the Deviations table of the preregistration.
- **Older versions.** Superseded v2 sets stay in `data/v2/superseded/`.
- **Contributions.** Pull requests; frozen files change only as above.
