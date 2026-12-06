'use client';

import { useState } from 'react';
import type { Mode, ModelResult } from '@/lib/types';

const names: Record<string, [string, string]> = {
  'anthropic/claude-opus-5-5': ['Claude Opus 5.5', 'Anthropic · API'],
  'anthropic/claude-haiku-5-5': ['Claude Haiku 5.5', 'Anthropic · API'],
  'openai-api/cbgptoss/gpt-oss-20b': ['gpt-oss-20b', 'Open weights · served on Modal'],
  'openai-api/cbqwen/qwen3-30b-a3b': ['Qwen3-30B-A3B', 'Open weights · served on Modal'],
};

export default function Leaderboard({ results }: { results: ModelResult[] }) {
  const [mode, setMode] = useState<Mode>('loadtest');
  const rows = results.filter(r => r.mode === mode && names[r.model]).sort((a,b) => b.mean_score-a.mean_score);

  return <section id="results" className="results wrap">
    <div className="section-head"><div><div className="eyebrow">MODEL RESULTS</div><h2>How load testing changes model scores</h2></div><div className="segmented" role="group" aria-label="Evaluation mode">{(['oneshot','loadtest'] as const).map(m => <button key={m} aria-pressed={mode === m} onClick={() => setMode(m)}>{m === 'oneshot' ? 'One shot' : '8 load tests'}</button>)}</div></div>
    <p className="results-intro">Compare four models on the same 24 tasks, with three runs per task and mode. One-shot answers use the task description alone; load-test answers can use up to eight development tests. Scores combine target compliance and cost efficiency under the stated service model.</p>
    <div className="leaderboard-head"><span>MODEL</span><span>MEAN SCORE · 95% CI</span><span>PASS RATE</span></div>
    <div aria-live="polite">{rows.map(r => <div className="leaderboard-row" key={r.model}>
      <div className="model-name">{names[r.model][0]}<small>{names[r.model][1]}</small></div>
      <div><div className="score-bar-area"><div className="bar-track" aria-hidden="true"><div className="bar-fill" style={{width: `${r.mean_score*100}%`}} /><div className="interval" style={{left: `${r.score_ci_lo*100}%`, width: `${(r.score_ci_hi-r.score_ci_lo)*100}%`}} /></div><span className="score-value">{r.mean_score.toFixed(3)}</span></div><div className="ci-text">95% CI {r.score_ci_lo.toFixed(3)}–{r.score_ci_hi.toFixed(3)}</div></div>
      <div className="pass-value">{Math.round(r.pass_rate*100)}%</div>
    </div>)}</div>
    <div className="results-foot"><p>Intervals use task-clustered bootstrap resampling. Failed and invalid answers score zero.</p><a href="https://github.com/leojqian/CapacityBench/blob/impl/capacitybench/results/summary.csv">View source data</a></div>
    <aside className="my-8 rounded border border-outline bg-[#141e16] p-5 text-sm leading-7 text-muted">
      <strong className="text-accent">Post-hoc sensitivity. </strong>
      With every batch 45 or 90 ms slower and latency targets raised by the same amount, Opus’s lead over Haiku was no longer detectable. This is inconclusive, not a reversal; the feasible task subsets were small and the answers were chosen for the original model.{' '}
      <a className="text-accent underline underline-offset-4" href="https://github.com/leojqian/CapacityBench/blob/main/results/sensitivity/sensitivity.md">Read the sensitivity analysis</a>.
    </aside>
    <div className="finding"><p><strong>The effect varies by model.</strong> With load tests, gpt-oss-20b’s mean score increased from 0.120 to 0.474. Opus scored 0.909 in one-shot mode and 0.891 with load tests.</p></div>
  </section>;
}
