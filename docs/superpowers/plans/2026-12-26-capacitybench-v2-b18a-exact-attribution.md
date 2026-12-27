# B1.8a exact attribution, pilot and restart: design

Status: reviewed (2026-12-26, two independent reviews, changes folded in). The owner approved the direction ("pilot and restart") the same day.
Literature: research round `docs/research/2026-12-26-batch-attribution-restart/` (added with this change).

## 1. Why

The first 13 B1.8a containers (sessions 1-2, 2026-12-26, $11.66) exposed two measurement defects.
- **FIFO inference.** The analysis inferred which request ran in which batch by assigning arrivals to batches in
  arrival order. Modal sometimes serves requests out of order. The FIFO rule, sized to exclude about 1% of phases
  wrongly, excluded 3 of the 6 containers on T4 and L4.
- **Duplicate executions.** Above about 10 req/s, the batch records hold 1-4 more requests than the client sent
  (about 1 in 5,000-15,000), so the FIFO assignment cannot even be formed (`count_mismatch`). That excluded every
  A10, L40S and A100 container.

Under these rules no GPU can reach its planned count, and the exclusions favour the simulator: they drop exactly the
runs where Modal departs from the simulator's FIFO queue (ICH E9: a per-protocol set "may be severely biased";
the literature round, section 2). The fix is to measure attribution instead of inferring it, keep departures in the
data, and restart the count on new data.

## 2. What changes in the measurement (profile_modal.py)

Revised after two independent design reviews (2026-12-26, both "go with changes"); their findings are folded in.

1. **Request identity.** The input is a request id: `phase × 1,000,000 + i` (phase 1 or 2, `i` the arrival rank),
   and -1 for the probe calls, so a late duplicate of the probe or of the other phase can never be credited to this
   phase. `Fixed.score` echoes it as `x` and returns, per item, `batch_id` (a per-container sequence number,
   `self.seq`, replacing `perf_counter_ns`) and `prev`, the previous batch's `[start, end, n]`. A batch that no
   reply cites (all its members duplicates) is then still recorded through the next batch's replies, and any id still
   missing is counted as an unseen batch. (Modal forbids a second method on a class with a batched method, so the
   container cannot be asked for its log at the end.)
2. **One client clock.** The phase schedules, sends and times on `time.perf_counter()` from one origin. Each request
   row stores `t_send`, read just before the call. Latency stays measured from that point.
3. **Record shape.** `requests` rows become `[t_sched_s, latency_ms, batch_id, t_send_s, request_id]`; `batches` rows
   become `[start, end, n, batch_id]` (numeric, sorted by `batch_id`), built from the replies and their `prev`. The
   record gains `"attribution": "exact"`, `container_ids` (this phase's serving containers) and `reply_mismatch`
   (replies whose `x` differs from the id sent).
4. **Cosmetic fix.** The child's summary print no longer raises KeyError on `ok_point` for B1.8a records.

## 3. What changes in the analysis (validate.py, runner.py)

Only records with `attribution == "exact"` change. Pilot records keep the registered rules, so their analysis stays
reproducible. Every caller of the FIFO helpers (`_fifo`, `fifo_slack_ms`, `busy_gaps_ms`, `_inrun`) reads exact
records through the same `line` object, so a duplicate never reaches the FIFO size check.

1. **Attribution check: an analysis error if it fails.** `reply_mismatch` is 0. Every row's `batch_id` names a
   stored batch. No batch is cited more often than its `n`. Batch ids increase strictly with start time. Any failure
   raises and is stored as `b18_error`; it would be a code or platform defect.
2. **Container change: exclusion `container_change`.** A phase served by more than one container is excluded with
   its sibling phase: a restart resets the batch ids, and two hosts' clocks cannot share one line. This is a
   measurement fault, independent of the outcome.
3. **Duplicates: kept and reported.** `duplicates = sum_k (n_k - cited_k)` over the stored batches is a lower bound:
   a batch of only duplicates at the phase's start or end is cited by no `prev` in the phase and is not stored (final review). The record also gets `unseen_batches`, the missing ids, and the GPU-ms the duplicates used. No
   exclusion. The runner's `count_mismatch` pre-pass keeps only its row check (`len(requests) == n`) for exact records.
4. **Arrival mapping: the send-side envelope.** Per batch k, `hi_k = min (S_k - t_send)` over the rows citing it.
   This is the container-clock time minus the client send time, an upper bound on offset plus the forward delay.
   This is the same reference the FIFO offset had: when a request reached the container. A line
   `theta0 + delta·t` is fitted under every hi_k, minimising the summed gap. This is the linear-programming estimator
   of Moon, Skelly and Towsley (1999), on the lower convex hull. A request reaches the container at
   `t_send + line(t)`. Batch k+1 is back-to-back when its ids are consecutive and its earliest cited send, so
   mapped, precedes batch k's end. A batch with no cited row is never back-to-back, and the pair across an unseen
   batch is never back-to-back. Everything downstream is unchanged: the in-run table, gap, jitter, PIT cross-fit and
   mechanism check.
5. **Clock check: exclusion `clock`.** The receive side gives `lo_k = max (E_k - c_r)` with `c_r = t_send + latency`,
   a valid lower bound on the offset. It never exceeds the send-side line unless a clock faulted. A batch with
   `lo_k > line(t_k) + 2 ms` (FIFO_TOL_MS) excludes the phase as a measurement fault. A step smaller than the round
   trip is not detected. `max_window_residual_ms`, the largest per-60 s minimum of `hi - line`, is a review diagnostic.
6. **FIFO rule off.** Exact records get no FIFO exclusion and no FIFO slack. Reordering stays in the measured latency.
7. **Reported, never deciding:**
   - `reorder`: the share of requests overtaken (a later-sent request's batch started before theirs).
   - `lateness`: t_send - t_sched quantiles (p50, p99, max). The simulator replays the scheduled trace, as registered.
     A p99 over 10 ms is a review flag; the threshold is the project's own choice, since none is published.
   - The duplicates sensitivity re-run is cut: the reviews judged it negligible at this rate and not worth the code.
8. **Guard.** `analyse_b18a` refuses a pending B1.8a record without `attribution == "exact"` in the primary file.

## 4. The pilot and the restart

1. **Pilot.** The 13 containers' records move, unchanged, from `data/measured/bge-reranker-v2-m3.json` to
   `data/measured/b18a_pilot.json`, with the same document shape. They are analysed there under the registered rules
   and reported descriptively in the addendum, with the file's sha256. They never enter a verdict, the replacement
   logic or the top-up decision. `b18a_stored_usd` adds the pilot file's booked cost, so the crash-safety spend floor
   still counts it.
2. **Counts.** The registered planned counts stay: T4 13, L4 6, A10 5, L40S 4, A100-40GB 4. These are
   `validation_power.json` L10_potvinB at α = 0.0294, which supersedes round 10's earlier 11/5/5/3/3. The
   replace-once rule and Potvin Method B stay. The counts were fixed before any data; re-planning from a pilot
   measured with the defective attribution would add a data-dependent choice.
3. **Seeds.** New arrival seeds and PIT seed bases, from a rule fixed before the restart: `b18a_seeds` keys gain the
   round tag, `f"validate:r2:{gpu}:{load}"`, for both. The pilot's seeds are stored in its records.
4. **Budget.** The pilot's $11.66 stays booked in the `b18a` ledger and counts against the $60 validation cap.
   - The restart's planned $37.40 brings B1.8a to about $49.06.
   - That leaves about $10.94 for replacements and any top-up, against $22.60 before.
   - This lowers power (more "stopped short" FAILs) but not α. `two_stage_sim.json` assumed the full $60.
   - Restoring the simulated operating characteristics needs the cap raised to $71.66. That is the owner's call,
     asked before the run.
5. **Stops.** Unchanged, counted on restart records only:
   - analysis errors in 2 containers;
   - runtime failures in 2 containers in one session;
   - budget;
   - NONEQUIV on 2 or more GPUs.

## 4b. $0 method check on the pilot

Before any spend, the new arrival mapping runs on the pilot phases the FIFO rule kept. Their FIFO attribution is
trustworthy there, and t_send is taken as t_sched, which pilot rows lack. The check compares the busy-pair sets, the
in-run gap and r with the registered analysis. Agreement shows the new reference reproduces the old one where both
apply. The result is disclosed whichever way it falls, and it changes nothing about the rules.

## 5. Preregistration addendum (docs/v2/preregistration.md)

A dated addendum (B1.8a addendum 3) and a Deviations row, written before any restart data exist, stating:
- what was seen: the pilot's 13 containers, their exclusions and their usable ratios (0.963-1.030), in a table;
- each changed rule, old and new, and why (measurement validity: inferred attribution versus measured attribution);
- that the busy-pair rule changes the calibration, and so r itself, not only the exclusions; the new reference is
  justified by measurement validity (section 3.4) and checked against the old one on the pilot (section 4b);
- the pilot file's sha256, the commit, the full 13-container table (stub exclusion records included), the r2 seed
  rule, the cap and its effect on power;
- that the change was made after seeing pilot outcomes, so it cannot claim blindness to them, and that the
  justification is the measurement defect, not the ratios;
- what stays confirmatory (restart records only, the registered counts, α, margin and Potvin Method B) and what is
  reported only (section 3.6);
- the caveat that Method B's type I error control was shown by simulation for a 2x2 crossover, not for this
  estimator (already a disclosed limitation; restated).

## 6. Out of scope

Modal's duplicate-execution mechanism is unconfirmed (the docs describe re-execution only after a container
failure). The design reports duplicates and needs no mechanism. No change to the grader, the simulator or the profiles.

## 7. Checks

- New unit tests, written first:
  - an exact record with duplicates and reordering runs through `apply_b18`, `busy_gaps_ms` and `new_uswest_gaps`
    without raising;
  - each attribution failure raises;
  - duplicates (a lower bound) and interior unseen batches are counted;
  - on a synthetic run with a known offset, skew and asymmetric delays, the envelope recovers the arrival mapping
    and classifies busy pairs as the truth does;
  - an injected clock step gives `clock`, and a clean run gives none;
  - two containers give `container_change`;
  - the runner skips the size check for exact records but still excludes a row-count mismatch;
  - pilot records are analysed exactly as before.
- Full suite: `pytest -q -o addopts=""` green.
- A $0 dry run of `run_plan --b18a` lists the 32 planned items with the new seeds and the budget above.
- No Modal spend until the owner approves the restart and its cost.
