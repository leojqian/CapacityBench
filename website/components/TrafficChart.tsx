import type { Task } from '@/lib/types';

export default function TrafficChart({ traffic }: { traffic: Task['traffic'] }) {
  const rate = (time: number) => {
    if (traffic.kind === 'steady') return traffic.base_rps;
    if (traffic.kind === 'diurnal') return traffic.base_rps + (traffic.peak_rps - traffic.base_rps) * (1 - Math.cos(2 * Math.PI * time / traffic.horizon_s)) / 2;
    return traffic.bursts.some(([start, duration]) => time >= start && time < start + duration) ? traffic.peak_rps : traffic.base_rps;
  };
  const max = Math.max(traffic.base_rps, traffic.peak_rps) * 1.15;
  const points = Array.from({ length: 601 }, (_, i) => `${(40 + i * 1.16).toFixed(2)},${(143 - rate(i / 2) / max * 120).toFixed(2)}`);
  const path = `M${points.join(' L')}`;

  return <svg id="traffic-chart" viewBox="0 0 760 180" role="img" aria-label="Expected request rate over the 300-second workload">
    <defs><linearGradient id="area" x1="0" x2="0" y1="0" y2="1"><stop stopColor="#c5f57b" stopOpacity=".2" /><stop offset="1" stopColor="#c5f57b" stopOpacity=".01" /></linearGradient></defs>
    {[0, 0.5, 1].map(r => <g key={r}><line x1="40" x2="736" y1={143-r*120} y2={143-r*120} stroke="#27352b" strokeDasharray="3 5" /><text x="30" y={147-r*120} textAnchor="end" fill="#8d9f8e" fontSize="11" fontFamily="monospace">{Math.round(max*r)}</text></g>)}
    <path d={`${path} L736,143 L40,143 Z`} fill="url(#area)" /><path d={path} fill="none" stroke="#c5f57b" strokeWidth="2" />
    {[0, 60, 120, 180, 240, 300].map(x => <text key={x} x={40+x*2.32} y="170" textAnchor="middle" fill="#8d9f8e" fontSize="11" fontFamily="monospace">{x}s</text>)}
  </svg>;
}
