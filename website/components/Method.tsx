export default function Method() {
  return (
<section id="method" className="method wrap">
<div className="eyebrow">SCORING METHOD</div>
<div className="method-layout">
<div>
<h2>How the score<br />is calculated</h2>
<p>A configuration passes when it meets the latency, served-fraction, and idle-spend targets on at least four of five held-out traces. Passing configurations are then scored by their cost relative to the oracle.</p>
<div className="formula">score = pass × min(1, <span>oracle cost / agent cost</span>)</div>
<p className="small muted">Both costs are means over the same five held-out traces. The oracle is selected on separate oracle traces, using the full published configuration grid.</p>
</div>
<div className="method-list">
<article>
<span>SIMULATION</span>
<h3>Deterministic grading</h3>
<p>No model grades another model. Event order is fixed, and the grader checks stored trace hashes.</p>
</article>
<article>
<span>VERIFICATION</span>
<h3>Queueing-theory checks</h3>
<p>Reported M/D/1 mean latency: 302 ms versus 300 ms expected. Pruned oracle search matches exhaustive search on the test grid.</p>
</article>
<article>
<span>LIMITATIONS</span>
<h3>Simulator assumptions</h3>
<p>Batch latency tables are synthetic; embedding cold starts are measured. The autoscaler is Modal-inspired. In one calibration trace/run on CPU sleep containers, simulated p95 was 10–36% below real p95.</p>
</article>
</div>
</div>
<details className="disclosures">
<summary>Read the demo scope and benchmark disclosures</summary>
<p>The demo uses the six tightness-0.8 pilot tasks, one per scenario and profile. It is a subset of the 24-task benchmark, with 144 selectable configurations per task. It replays precomputed results from the frozen Python grader; no live model or GPU call runs in your browser. Results can be inspected in the downloaded data, so this is a learning tool, not an assessment.</p>
<p>The main benchmark offers all seven settings independently. The oracle is cheapest on its oracle traces, not necessarily on held-out traffic; efficiency is capped at 1.0. Pilot tasks were seen before the freeze. Opus’s pilot efficiency triggered a pre-registered swap of six other tasks, with replacements chosen by baseline difficulty. The 24-task dataset and synthetic service model limit generalization.</p>
<p>Leaderboard values are imported from the repository’s frozen four-model report. Post-freeze models and the free-form probe are not mixed into this table.</p>
</details>
</section>
  );
}
