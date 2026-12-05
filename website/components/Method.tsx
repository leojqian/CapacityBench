export default function Method() {
  return (
<section id="method" className="method wrap">
<div className="eyebrow">A GRADER YOU CAN INSPECT</div>
<div className="method-layout">
<div>
<h2>Pass first.<br />Spend less.</h2>
<p>Too little capacity misses latency. Too much burns the idle budget. A passing answer meets all three targets on at least four of five unseen traces.</p>
<div className="formula">score = pass × min(1, <span>oracle cost / agent cost</span>)</div>
<p className="small muted">Both costs are means over the same five held-out traces. The oracle is selected on separate oracle traces, using the full published configuration grid.</p>
</div>
<div className="method-list">
<article>
<span>DETERMINISTIC</span>
<h3>Same inputs. Same verdict.</h3>
<p>No model grades another model. Event order is fixed, and the grader checks stored trace hashes.</p>
</article>
<article>
<span>CHECKED AGAINST THEORY</span>
<h3>Queueing models as a cross-check.</h3>
<p>Reported M/D/1 mean latency: 302 ms versus 300 ms expected. Pruned oracle search matches exhaustive search on the test grid.</p>
</article>
<article>
<span>HONEST ABOUT THE BOUNDARY</span>
<h3>A service model, not a cloud prediction.</h3>
<p>Batch latency tables are synthetic; embedding cold starts are measured. The autoscaler is Modal-inspired. In one calibration trace/run on CPU sleep containers, simulated p95 was 10–36% below real p95.</p>
</article>
</div>
</div>
<details className="disclosures">
<summary>Read the demo scope and benchmark disclosures</summary>
<p>The playground uses the six tightness-0.8 pilot tasks, one per scenario and profile. It is a subset of the 24-task benchmark, with 144 selectable configurations per task. It replays precomputed results from the frozen Python grader; no live model or GPU call runs in your browser. Results can be inspected in the downloaded data, so this is a learning tool, not an assessment.</p>
<p>The main benchmark offers all seven settings independently. The oracle is cheapest on its oracle traces, not necessarily on held-out traffic; efficiency is capped at 1.0. Pilot tasks were seen before the freeze. Opus’s pilot efficiency triggered a pre-registered swap of six other tasks, with replacements chosen by baseline difficulty. The 24-task dataset and synthetic service model limit generalization.</p>
<p>Leaderboard values are imported from the repository’s frozen four-model report. Post-freeze models and the free-form probe are not mixed into this table.</p>
</details>
</section>
  );
}
