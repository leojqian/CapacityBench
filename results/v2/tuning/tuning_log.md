# v2b generator tuning log

Plan: `docs/superpowers/plans/2026-12-23-capacitybench-v2-redesign.md`, Task 6. Spec: `docs/v2/redesign-spec.md`, R5.

Each round draws all 96 slots (48 cells × 2 replicates) in its own development namespace `dev<N>`, with rng seed 1000 + N, through `python -m capacitybench.tune_v2`. It then computes every R5 metric with non-LLM code (`capacitybench.set_diagnostics`). Rows are appended to `rounds.jsonl`, and each round's files are in `dev<N>/`.

The following rules hold in every round:
- Only distribution parameters change (`V2Params`, the reference family, the synthetic profiles, the price multipliers).
- `accept`, the screen bounds, sim, oracle and grade never change.
- No task is kept or dropped because of a score.
- No scored namespace is drawn.

Probes (`probes/probe_cells.py`, namespaces `devx<K>`) are throwaway development draws. They check a mechanism or the compute cost before a round. They never replace a round.

R5 thresholds (fixed): template_probe mean ≤ 0.60; fixed template mean ≤ 0.30; off-template share ≥ 0.25 for each of wait_ms ≠ 0, buffer_containers ≠ 0, max_containers ≠ 4 and scaledown_window_s ≠ 10; each GPU's oracle share ≥ 0.15; distinct oracle configs ≥ 40; `generate --check` 0 problems.

## Before round 1: measurements on the Task 3 starting values

These measurements were made on throwaway development IDs (`devT-…`, `devx-wait-…`, `devx-w2-…`). The scripts were not committed; this section records only what they showed.

- **Compute.** A burst task at the 1200 rps cap (embed-small) took 15 s to screen and 294.8 s for the oracle solve (1,836 configs). A full simulation of ~116k requests takes ~0.21 s. At these rates a 96-slot round would take many hours on 14 workers.
- **Review findings on the Task 3 sampler.**
  - Diurnal base clamped to 0 on 87–95% of high-branch draws, because the trough level θ was the batch-1 rate, far below the peak.
  - The 1200 rps cap clipped embed-small on every draw, embed-large on 58% and rerank-large on 29%.
  - Both are fixed in commit `fix(v2b): review findings …`:
    - θ is now one scaled container's throughput, and the trough width is drawn up to the widest trough that keeps base ≥ 0.
    - Where the cap binds, the multiple range is scaled, not clipped.
- **When `wait_ms > 0` wins.** This simulator bills container time, so waiting pays only when it lets the cheapest container count meet p95. That happens when the rate is near a container's batch-1 throughput and the p95 target is about 1.5–4× its batch-1 latency.
  - Steady traffic with explicit targets (rerank-large, embed-large; rate 0.5–8× the L4 batch-1 rate; p95 1.5/2.5/4× the L4 batch-1 latency): wait > 0 was the oracle in 6 of 15 rerank-large cases (rates 0.5–2× batch-1) and 1 of 15 embed-large cases.
  - Steady traffic at 0.3–1.5× the cheapest GPU's batch-1 rate, targets from the waiting reference: 0 of 16 oracles waited.
  - The plan's absolute low-rate range (0.5–5 rps) is below this band for embed-small and rerank-large, so the plan's low-rate mechanism cannot work as written.

## Round 1

**Deviation from plan step 5.1.** The plan says round 1 uses the Task 3 starting values unchanged. Round 1 instead uses the reviewed code plus the controller's levers (a)–(c). The reason: the starting values are compute-infeasible (above) and their low-rate band misses the wait mechanism. Every other Task 3 value is unchanged.

**Hypothesis.**
- With a lower cap and slower synthetic profiles, max_containers pressure comes from embed-large and rerank-xl at true 3–12× multiples, at bounded compute.
- Sizing each reference member's max_containers to the peak makes tightness-1.0 targets reflect service rather than queueing.
- A low-rate branch near the batch-1 rate gives some wait ≠ 0 oracles.

**Changes, old → new.**

| Mechanism | Old | New |
|---|---|---|
| `rate_cap_rps` | 1200 (clips) | 400, scaling the multiple range where it binds (`peak_scale`) |
| `embed-large` latency factors | T4 3.0, L4 2.5, A100 1.8 | T4 21.0, L4 17.5, A100 12.6 (one L4 container 32.5 rps; 12× = 390 rps) |
| `rerank-xl` latency factors | T4 1.4, L4 1.6, A100 1.3 | T4 4.06, L4 4.64, A100 3.77 (one L4 container 32.4 rps) |
| reference family `max_containers` | fixed 8 / 16 / 16 / 8 | smallest grid value ≥ max(min, peak / (0.7 μ)), as `heuristic_config` |
| low-rate branch | top log-uniform 0.5–5 rps | top = log-uniform 0.5–2 × batch1_rps (`low_rate_mult`) |

The cold-start factors are unchanged (embed-large 1.5, rerank-xl 1.25). `low_rate_frac` 0.25, `peak_mult` 3–12, gaps, troughs, spot prices and idle multipliers keep their Task 3 values.

**Pre-round probe `devx1`** (`probes/probe_cells.py --ns devx1 --seed 901 --tightness 0.8 1.0`, output in `probes/devx1.jsonl`). One attempt per (scenario, profile) cell at tightness 0.8 and 1.0, 24 attempts, real acceptance path.
- **Accepted: 18 of 24.** The rejects were 5 at the screen (3 of them rerank-xl, with grid pass fraction 0) and 1 at baselines.
- **Oracles off the template.** `max_containers` ≠ 4 on 3/18, `wait_ms` ≠ 0 on 4/18 (all bursts), `buffer_containers` ≠ 0 on 5/18, `scaledown_window_s` ≠ 10 on 3/18.
- **Oracle GPUs.** A100 4, L4 10, T4 4.
- **Compute.** Attempts that reached the oracle took 20–635 s of wall time each, ~280 s on average. The longest oracle solves were steady tasks at 200–380 rps (~530 s). Projected round time is about 1 h on 14 workers, under the 3 h rule.
- **Observation.** Burst p95 targets are 7–13 s on the slow profiles. With burst peaks of 3–12 container units, every reference config waits out a cold start, so the target reflects cold-start time. Round 1 will show (in `by_stratum`) whether this makes bursts easy for the template.

**Result.** `dev1` (seed 1001, fingerprint `ce3b76052e5a`, head `af93f7b`). Wall 1177 s on 14 workers, 156 attempts: 42 rejected at the screen, 5 at validation and 2 at the reference step. 96/96 slots were filled, with 0 substitutions and 0 empty slots.

| R5 metric | value | threshold | verdict |
|---|---|---|---|
| template_probe mean | 0.869 (pass 0.948) | ≤ 0.60 | FAIL |
| fixed template mean | 0.454 | ≤ 0.30 | FAIL |
| wait_ms ≠ 0 | 0.250 | ≥ 0.25 | PASS |
| buffer_containers ≠ 0 | 0.125 | ≥ 0.25 | FAIL |
| max_containers ≠ 4 | 0.146 | ≥ 0.25 | FAIL |
| scaledown_window_s ≠ 10 | 0.0625 | ≥ 0.25 | FAIL |
| GPU T4 / L4 / A100 | 0.146 / 0.531 / 0.323 | ≥ 0.15 each | FAIL (T4) |
| distinct oracle configs | 46 | ≥ 40 | PASS |
| generate --check | 0 | 0 | PASS |

template_probe mean by stratum:
- scenario: burst 0.763, diurnal 0.932, steady 0.912;
- profile: embed-large 0.832, embed-small 0.892, rerank-large 0.950, rerank-xl 0.804;
- tightness: 0.6 0.920, 0.8 0.876, 1.0 0.856, 1.5 0.825.

Low-rate-branch tasks (19) score 0.942; high-branch tasks (77) score 0.851.

**Reading.**
1. Most oracles are template configs (A100 or L4, batch 32, wait 0, buffer 0, max 4, scaledown 10), so the template finds them.
2. Many slow-profile targets are loose: steady rerank-xl has p95 targets of 7.8–24.6 s, and bursts have 4–47 s. The cause is reference members that cannot serve the peak even at 16 containers. The b4 "fastest" member and the T4 waiting member at 300+ rps saturate, because max sizing stops at the grid maximum. A saturated reference gives a loose target, and then four A100 containers at batch 32 (about 350 rps on the slow profiles) pass. That keeps `max_containers` at 4.
3. Burst targets are dominated by the first burst's cold start (the trace starts with only min_containers warm). Scaledown and buffer therefore rarely decide a burst.

**Decision.** Not frozen; continue. Round 2 changes the two mechanisms behind max_containers and the loose targets.

## Round 2

**Hypothesis.** With references that never saturate, high-load targets reflect service at about 0.7 utilisation. Four template containers then fail on peaks above about 4 × 0.7 of a container. Raising the top multiple puts a real share of slow-profile peaks above four A100 containers. Both effects should raise max_containers ≠ 4 and lower template_probe.

**Changes, old → new (2 mechanisms).**

| Mechanism | Old | New |
|---|---|---|
| M1 reference family (completes lever b) | a member keeps its GPU and batch even when 16 containers cannot serve the peak | if `peak / (0.7 μ) > 16` at the member's batch, the member moves to batch 32; if still > 16, to the fastest GPU at batch 32 |
| M2 max_containers (plan table: raise the upper `peak_mult`; slow the synthetic profiles instead of raising the cap) | `peak_mult` (3, 12); embed-large latency T4 21.0, L4 17.5, A100 12.6; rerank-xl T4 4.06, L4 4.64, A100 3.77 | `peak_mult` (3, 15); synthetic latency factors × 1.25 (embed-large T4 26.25, L4 21.875, A100 15.75; rerank-xl T4 5.075, L4 5.8, A100 4.7125). One L4 container is then ~26 rps, and 15× stays under the 400 rps cap. |
