'use client';

import { useEffect, useReducer, useRef, useState } from 'react';
import { challengeReducer, hasTested, initialChallenge } from '@/lib/challenge';
import type { DemoData, PolicyName, Profile, Scenario, Task } from '@/lib/types';
import { latency, money } from '@/lib/format';
import TrafficChart from './TrafficChart';
import Scorecard from './Scorecard';
import DevelopmentResult from './DevelopmentResult';

const names: Record<Scenario, string> = {burst: 'Burst traffic', steady: 'Steady traffic', diurnal: 'Diurnal traffic'};

export default function Playground({ data }: { data: DemoData }) {
  const [scenario, setScenario] = useState<Scenario>('burst');
  const [profile, setProfile] = useState<Profile>('embed-small');
  const task = data.tasks.find(t => t.scenario === scenario && t.profile === profile);

  return <section id="challenge" className="play-section"><div className="wrap">
    <div className="section-head"><div><div className="eyebrow">DEPLOYMENT SETTINGS</div><h2>What changes when you adjust a setting?</h2></div><p>Load tests show one development trace.<br />Evaluation uses five held-out traces.</p></div>
    {task ? <ExperimentConsole key={task.id} task={task} policies={data.policies} onScenario={setScenario} onProfile={setProfile} /> : <p role="alert">This workload is unavailable.</p>}
  </div></section>;
}

function ExperimentConsole({ task, policies, onScenario, onProfile }: {
  task: Task;
  policies: DemoData['policies'];
  onScenario: (value: Scenario) => void;
  onProfile: (value: Profile) => void;
}) {
  const [gpu, setGpu] = useState('L4');
  const [batch, setBatch] = useState('16');
  const [warm, setWarm] = useState('1');
  const [policy, setPolicy] = useState<PolicyName>('lean');
  const [state, dispatch] = useReducer(challengeReducer, undefined, initialChallenge);
  const scoreRef = useRef<HTMLElement>(null);
  const key = `${gpu}|${batch}|${warm}|${policy}`;
  const record = task.records[key];
  const locked = state.submission !== null;
  const remaining = 8-state.tests.length;
  const dev = hasTested(state, key) ? record.dev : null;
  const p = policies[policy];
  const gpuInfo = task.gpus[gpu];

  useEffect(() => {
    if (state.submission === null) return;
    scoreRef.current?.focus({preventScroll: true});
    scoreRef.current?.scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth', block: 'nearest'});
  }, [state.submission]);

  return <>
    <div className="console-top"><div className="console-title"><span className="live-dot" /> SIMULATOR OUTPUT <span className="badge">PRECOMPUTED</span></div><button className="text-button" onClick={() => dispatch({type: 'reset'})}>Reset experiment</button></div>
    <div className="console">
      <aside className="controls">
        <div className="control-section"><div className="control-title">Workload <span>01</span></div>
          <label htmlFor="scenario">Traffic pattern</label><select id="scenario" value={task.scenario} onChange={e => onScenario(e.target.value as Scenario)}><option value="burst">Burst</option><option value="steady">Steady</option><option value="diurnal">Diurnal</option></select>
          <label htmlFor="profile">Endpoint profile</label><select id="profile" value={task.profile} onChange={e => onProfile(e.target.value as Profile)}><option value="embed-small">Embedding · small</option><option value="rerank-large">Reranker · large</option></select>
        </div>
        <fieldset disabled={locked}><legend>Deployment <span>02</span></legend>
          <label htmlFor="gpu">GPU</label><select id="gpu" value={gpu} onChange={e => setGpu(e.target.value)}>{Object.keys(task.gpus).map(g => <option key={g}>{g}</option>)}</select>
          <div className="gpu-detail">${(gpuInfo.price_per_s*3600).toFixed(3)}/hour · {(gpuInfo.cold_start_ms/1000).toFixed(1)}s cold start</div>
          <div className="control-pair"><div><label htmlFor="batch">Batch size</label><select id="batch" value={batch} onChange={e => setBatch(e.target.value)}>{[1,4,16,32].map(b => <option key={b}>{b}</option>)}</select></div><div><label htmlFor="warm">Warm containers</label><select id="warm" value={warm} onChange={e => setWarm(e.target.value)}>{[0,1,2,4].map(w => <option key={w}>{w}</option>)}</select></div></div>
          <label htmlFor="policy">Scaling preset</label><select id="policy" value={policy} onChange={e => setPolicy(e.target.value as PolicyName)}><option value="lean">Lean · fast scale-down</option><option value="buffered">Buffered · extra capacity</option><option value="patient">Patient · longer batching</option></select>
          <dl className="policy-detail"><dt>Batch wait</dt><dd>{p.wait_ms} ms</dd><dt>Buffer containers</dt><dd>{p.buffer_containers}</dd><dt>Max containers</dt><dd>{p.max_containers}</dd><dt>Scale-down window</dt><dd>{p.scaledown_window_s} s</dd></dl>
        </fieldset>
        <p className="subset">Demo menu: 144 configurations per task. Four settings are grouped into presets; the benchmark searches the full grid.</p>
      </aside>
      <div className="workspace">
        <div className="chart-heading"><div><h3>{names[task.scenario]}</h3><span className="mono muted">{task.id}</span></div><span className="chart-label">ARRIVAL RATE / RPS</span></div>
        <TrafficChart traffic={task.traffic} />
        <div className="chart-footer"><span>Expected rate from task parameters · not a sampled trace</span><span>300s measured + 60s warm-up</span></div>
        <div className="targets"><div className="target"><span>p95 latency</span><strong>≤ {task.targets.p95_ms.toFixed(1)}</strong> <small>ms</small></div><div className="target"><span>Served fraction</span><strong>≥ {(task.targets.served_frac*100).toFixed(1)}</strong><small>%</small></div><div className="target"><span>Idle budget</span><strong>{money(task.targets.idle_budget_usd)}</strong></div></div>
        <div className="test-bar"><div><strong>{locked ? 'Deployment submitted' : `${remaining} test${remaining === 1 ? '' : 's'} remaining`}</strong><span>Experiment on one development trace.</span></div><button disabled={locked || remaining === 0} className="button primary" onClick={() => dispatch({type: 'test', key})}>Run load test <span aria-hidden="true">▶</span></button></div>
        <DevelopmentResult result={dev} hasHistory={state.tests.length > 0} />
        <div className="submit-bar"><p>Evaluation uses <strong>five held-out traces</strong> and locks the settings until reset.</p><button disabled={locked} className="button secondary" onClick={() => dispatch({type: 'submit', key})}>Evaluate configuration</button></div>
        {state.submission !== null ? <section className="scorecard" aria-live="polite" tabIndex={-1} ref={scoreRef}><Scorecard result={task.records[state.submission]} referenceCost={task.reference_cost} /></section> : null}
        <details className="history"><summary>Experiment history <span>{state.tests.length} / 8</span></summary><div>{state.tests.length ? [...state.tests].reverse().map((k,i) => {
          const result = task.records[k].dev;
          const [gpu,batch,warm,policy] = k.split('|');
          return <div className="history-row" key={`${state.tests.length-i}-${k}`}><span>{state.tests.length-i}. {gpu} · batch {batch} · warm {warm} · {policy}</span><span className={Object.values(result.targets_met).every(Boolean) ? 'ok' : 'bad'}>{money(result.cost_usd)} · {latency(result.p95_ms)} ms</span></div>;
        }) : <p>No experiments yet.</p>}</div></details>
      </div>
    </div>
    <div className="console-foot"><span>Actual simulator outputs · precomputed for instant playback</span><span>Interactive demonstration, not a secure evaluation environment</span></div>
  </>;
}
