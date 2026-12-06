import type { Metrics } from '@/lib/types';
import { money, latency, percent } from '@/lib/format';

export default function DevelopmentResult({ result, hasHistory }: { result: Metrics | null; hasHistory: boolean }) {
  if (!result) return <div className="experiment-output" aria-live="polite"><span className="empty-icon" aria-hidden="true">⌁</span><span>{hasHistory ? 'Settings changed. Run a load test for this configuration.' : 'Run a load test to see latency, served fraction, idle spend, and total cost.'}</span></div>;
  const ok = Object.values(result.targets_met).every(Boolean);
  const labels = {p95: 'latency', served: 'served fraction', idle: 'idle spend'};
  const failed = Object.entries(result.targets_met).filter(([,v]) => !v).map(([k]) => labels[k as keyof typeof labels]);
  const metrics = [
    {label:'p95 LATENCY',value:`${latency(result.p95_ms)} ms`,pass:result.targets_met.p95},
    {label:'SERVED',value:percent(result.served_frac),pass:result.targets_met.served},
    {label:'IDLE SPEND',value:money(result.idle_usd),pass:result.targets_met.idle},
    {label:'TOTAL COST',value:money(result.cost_usd),pass:null},
  ];
  return <div className="experiment-output has-result" aria-live="polite"><div className="dev-metrics">{metrics.map(m => <div key={m.label}><span>{m.label}</span><strong className={m.pass === null ? '' : m.pass ? 'ok' : 'bad'}>{m.value}</strong></div>)}</div><div className={`dev-verdict ${ok ? 'ok' : 'bad'}`}>{ok ? 'All targets met on the development trace. Held-out performance can differ.' : `Missed ${failed.join(' and ')} on the development trace.`}</div></div>;
}
