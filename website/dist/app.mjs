import {Challenge} from './state.mjs';

const $ = id => document.getElementById(id);
const challenge = new Challenge();
let data, task, mode = 'loadtest';
const money = n => `$${n.toFixed(4)}`;
const latency = n => n === null ? '∞' : n.toFixed(1);
const percent = n => `${(n * 100).toFixed(1)}%`;
const choice = () => `${$('gpu').value}|${$('batch').value}|${$('warm').value}|${$('policy').value}`;
const record = () => task.records[choice()];
const names = {'burst': 'Burst traffic', 'steady': 'Steady traffic', 'diurnal': 'Diurnal traffic'};

function drawTraffic() {
  const t = task.traffic;
  const rate = x => t.kind === 'steady' ? t.base_rps : t.kind === 'diurnal'
    ? t.base_rps + (t.peak_rps - t.base_rps) * (1 - Math.cos(2 * Math.PI * x / t.horizon_s)) / 2
    : t.bursts.some(([start, duration]) => x >= start && x < start + duration) ? t.peak_rps : t.base_rps;
  const max = Math.max(t.base_rps, t.peak_rps) * 1.15;
  const points = Array.from({length: 601}, (_, i) => `${40 + i * 1.16},${143 - rate(i / 2) / max * 120}`);
  const path = `M${points.join(' L')}`;
  const grid = [0, 0.5, 1].map(r => `<line x1="40" x2="736" y1="${143-r*120}" y2="${143-r*120}" stroke="#27352b" stroke-dasharray="3 5"/><text x="30" y="${147-r*120}" text-anchor="end" fill="#8d9f8e" font-size="11" font-family="monospace">${Math.round(max*r)}</text>`).join('');
  const labels = [0, 60, 120, 180, 240, 300].map(x => `<text x="${40 + x * 2.32}" y="170" text-anchor="middle" fill="#8d9f8e" font-size="11" font-family="monospace">${x}s</text>`).join('');
  $('traffic-chart').innerHTML = `<defs><linearGradient id="area" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#c5f57b" stop-opacity=".2"/><stop offset="1" stop-color="#c5f57b" stop-opacity=".01"/></linearGradient></defs>${grid}<path d="${path} L736,143 L40,143 Z" fill="url(#area)"/><path d="${path}" fill="none" stroke="#c5f57b" stroke-width="2"/>${labels}`;
}

function selectTask() {
  task = data.tasks.find(t => t.scenario === $('scenario').value && t.profile === $('profile').value);
  challenge.reset();
  $('task-title').textContent = names[task.scenario];
  $('task-id').textContent = task.id;
  $('targets').innerHTML = `<div class="target"><span>p95 latency</span><strong>≤ ${task.targets.p95_ms.toFixed(1)}</strong> <small>ms</small></div><div class="target"><span>Served fraction</span><strong>≥ ${(task.targets.served_frac*100).toFixed(1)}</strong><small>%</small></div><div class="target"><span>Idle budget</span><strong>${money(task.targets.idle_budget_usd)}</strong></div>`;
  drawTraffic(); render();
}

function render() {
  const locked = !!challenge.submission;
  $('deployment').disabled = locked;
  $('test').disabled = locked || challenge.remaining === 0;
  $('submit').disabled = locked;
  $('budget').textContent = locked ? 'Deployment submitted' : `${challenge.remaining} test${challenge.remaining === 1 ? '' : 's'} remaining`;
  const gpu = task.gpus[$('gpu').value];
  $('gpu-detail').textContent = `$${(gpu.price_per_s*3600).toFixed(3)}/hour · ${(gpu.cold_start_ms/1000).toFixed(1)}s cold start`;
  const p = data.policies[$('policy').value];
  $('policy-detail').innerHTML = `<dt>Batch wait</dt><dd>${p.wait_ms} ms</dd><dt>Buffer containers</dt><dd>${p.buffer_containers}</dd><dt>Max containers</dt><dd>${p.max_containers}</dd><dt>Scale-down window</dt><dd>${p.scaledown_window_s} s</dd>`;
  const dev = challenge.latest(choice());
  $('experiment-output').classList.toggle('has-result', !!dev);
  if (dev) {
    const ok = Object.values(dev.targets_met).every(Boolean);
    const failed = Object.entries(dev.targets_met).filter(([,v]) => !v).map(([k]) => ({p95:'latency',served:'served fraction',idle:'idle spend'})[k]);
    $('experiment-output').innerHTML = `<div class="dev-metrics"><div><span>p95 LATENCY</span><strong class="${dev.targets_met.p95?'ok':'bad'}">${latency(dev.p95_ms)} ms</strong></div><div><span>SERVED</span><strong class="${dev.targets_met.served?'ok':'bad'}">${percent(dev.served_frac)}</strong></div><div><span>IDLE SPEND</span><strong class="${dev.targets_met.idle?'ok':'bad'}">${money(dev.idle_usd)}</strong></div><div><span>TOTAL COST</span><strong>${money(dev.cost_usd)}</strong></div></div><div class="dev-verdict ${ok?'ok':'bad'}">${ok?'All targets met on the development trace. Held-out performance can differ.':`Missed ${failed.join(' and ')} on the development trace.`}</div>`;
  } else {
    $('experiment-output').innerHTML = `<span class="empty-icon" aria-hidden="true">⌁</span><span>${challenge.history.length ? 'Settings changed. Run a load test for this configuration.' : 'Your first experiment starts here. Configure, then run a load test.'}</span>`;
  }
  $('history-count').textContent = `${challenge.history.length} / 8`;
  $('history-list').innerHTML = challenge.history.length ? [...challenge.history].reverse().map((h, i) => {
    const [gpu,batch,warm,policy] = h.key.split('|');
    return `<div class="history-row"><span>${challenge.history.length-i}. ${gpu} · batch ${batch} · warm ${warm} · ${policy}</span><span class="${Object.values(h.result.targets_met).every(Boolean)?'ok':'bad'}">${money(h.result.cost_usd)} · ${latency(h.result.p95_ms)} ms</span></div>`;
  }).join('') : '<p>No experiments yet.</p>';
  $('scorecard').hidden = !locked;
  if (locked) showScore();
}

function showScore() {
  const r = challenge.submission.result;
  const g = r.grade;
  const violations = Object.entries(g.violations).filter(([,n])=>n>0).map(([k,n])=>`${{p95:'Latency', served:'Served fraction', idle:'Idle spend'}[k]} missed on ${n}/5 traces`).join(' · ');
  $('scorecard').innerHTML = `<div class="scorecard-top"><div class="score-number ${g.passed?'':'bad'}">${g.score.toFixed(3)}</div><div><div class="eyebrow">FINAL HELD-OUT SCORE</div><h3>${g.passed?'Targets met. Capacity delivered.':'This deployment missed the target.'}</h3></div></div><p>${g.passes}/5 traces passed · Mean cost ${money(g.mean_cost_usd)} · Oracle reference ${money(task.reference_cost)}</p><p>${g.passed?`Cost efficiency: ${(g.efficiency*100).toFixed(1)}%. Score is capped at 1.0.`:'Fewer than four passing traces means a score of zero, regardless of cost.'}</p><div class="trace-grid">${r.heldout.map((trace, i)=>{const ok=Object.values(trace.targets_met).every(Boolean);return `<div class="trace ${ok?'ok':'bad'}">TRACE ${i+1}<strong>${ok?'PASS':'FAIL'}</strong></div>`;}).join('')}</div>${violations?`<p>${violations}</p>`:''}<p>Restart to explore another configuration. This is a demonstration score, not a model benchmark result.</p>`;
}

function renderLeaderboard() {
  const names = {'anthropic/claude-opus-5-5':['Claude Opus 5.5','Anthropic · API'], 'anthropic/claude-haiku-5-5':['Claude Haiku 5.5','Anthropic · API'], 'openai-api/cbgptoss/gpt-oss-20b':['gpt-oss-20b','Open weights · served on Modal'], 'openai-api/cbqwen/qwen3-30b-a3b':['Qwen3-30B-A3B','Open weights · served on Modal']};
  const rows = data.results.filter(r=>r.mode===mode && names[r.model]).sort((a,b)=>b.mean_score-a.mean_score);
  $('leaderboard').innerHTML = rows.map(r=>`<div class="leaderboard-row"><div class="model-name">${names[r.model][0]}<small>${names[r.model][1]}</small></div><div><div class="score-bar-area"><div class="bar-track" aria-hidden="true"><div class="bar-fill" style="width:${r.mean_score*100}%"></div><div class="interval" style="left:${r.score_ci_lo*100}%;width:${(r.score_ci_hi-r.score_ci_lo)*100}%"></div></div><span class="score-value">${r.mean_score.toFixed(3)}</span></div><div class="ci-text">95% CI ${r.score_ci_lo.toFixed(3)}–${r.score_ci_hi.toFixed(3)}</div></div><div class="pass-value">${Math.round(r.pass_rate*100)}%</div></div>`).join('');
  document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)));
}

async function init() {
  try {
    const response = await fetch('demo-data.json');
    if (!response.ok) throw new Error('Dataset unavailable');
    data = await response.json();
    $('loading').hidden = true; $('app').hidden = false;
    selectTask(); renderLeaderboard();
    for (const id of ['scenario','profile']) $(id).addEventListener('change',selectTask);
    for (const id of ['gpu','batch','warm','policy']) $(id).addEventListener('change',render);
    $('reset').addEventListener('click',()=>{challenge.reset();render();});
    $('test').addEventListener('click',()=>{challenge.test(choice(),record().dev);render();});
    $('submit').addEventListener('click',()=>{challenge.submit(choice(),record());render();$('scorecard').focus({preventScroll:true});$('scorecard').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth',block:'nearest'});});
    document.querySelectorAll('[data-mode]').forEach(b=>b.addEventListener('click',()=>{mode=b.dataset.mode;renderLeaderboard();}));
  } catch (error) {
    $('app').hidden = true;
    $('loading').hidden = false;
    $('loading').textContent = 'The experiment data could not load. Please refresh the page to retry.';
    console.error(error);
  }
}
init();
