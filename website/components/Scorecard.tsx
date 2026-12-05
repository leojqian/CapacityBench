import type { Experiment } from '@/lib/types';
import { money } from '@/lib/format';

export default function Scorecard({ result, referenceCost }: { result: Experiment; referenceCost: number }) {
  const g = result.grade;
  const labels = {p95: 'Latency', served: 'Served fraction', idle: 'Idle spend'};
  const violations = Object.entries(g.violations).filter(([,n]) => n > 0).map(([k,n]) => `${labels[k as keyof typeof labels]} missed on ${n}/5 traces`).join(' · ');
  return <>
    <div className="scorecard-top"><div className={`score-number ${g.passed ? '' : 'bad'}`}>{g.score.toFixed(3)}</div><div><div className="eyebrow">FINAL HELD-OUT SCORE</div><h3>{g.passed ? 'Targets met. Capacity delivered.' : 'This deployment missed the target.'}</h3></div></div>
    <p>{g.passes}/5 traces passed · Mean cost {money(g.mean_cost_usd)} · Oracle reference {money(referenceCost)}</p>
    <p>{g.passed ? `Cost efficiency: ${(g.efficiency*100).toFixed(1)}%. Score is capped at 1.0.` : 'Fewer than four passing traces means a score of zero, regardless of cost.'}</p>
    <div className="trace-grid">{result.heldout.map((trace, i) => {
      const ok = Object.values(trace.targets_met).every(Boolean);
      return <div key={i} className={`trace ${ok ? 'ok' : 'bad'}`}>TRACE {i+1}<strong>{ok ? 'PASS' : 'FAIL'}</strong></div>;
    })}</div>
    {violations ? <p>{violations}</p> : null}
    <p>Restart to explore another configuration. This is a demonstration score, not a model benchmark result.</p>
  </>;
}
