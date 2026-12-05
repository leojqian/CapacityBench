import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import Scorecard from '../components/Scorecard';
import DevelopmentResult from '../components/DevelopmentResult';
import Leaderboard from '../components/Leaderboard';
import type { DemoData } from '../lib/types';

const data: DemoData = JSON.parse(readFileSync(new URL('../public/demo-data.json', import.meta.url), 'utf8'));

test('scorecard renders real grade and five trace verdicts', () => {
  const task = data.tasks[0];
  const record = Object.values(task.records).find(r => r.grade.passed)!;
  const html = renderToStaticMarkup(createElement(Scorecard, {result: record, referenceCost: task.reference_cost}));
  assert.ok(html.includes(record.grade.score.toFixed(3)));
  assert.equal((html.match(/TRACE /g) ?? []).length, 5);
  assert.ok(html.includes(`${record.grade.passes}/5 traces passed`));
});

test('infinite latency is visible and a missed target is named', () => {
  const result = {...Object.values(data.tasks[0].records)[0].dev, p95_ms: null, targets_met: {p95: false, served: true, idle: true}};
  const html = renderToStaticMarkup(createElement(DevelopmentResult, {result, hasHistory: true}));
  assert.ok(html.includes('∞ ms'));
  assert.ok(html.includes('Missed latency on the development trace.'));
});

test('leaderboard preserves frozen model results and sensitivity caveat', () => {
  const html = renderToStaticMarkup(createElement(Leaderboard, {results: data.results}));
  for (const row of data.results.filter(r => r.mode === 'loadtest')) assert.ok(html.includes(row.mean_score.toFixed(3)));
  assert.ok(html.includes('no longer detectable'));
  assert.ok(!html.includes('Sonnet'));
});
