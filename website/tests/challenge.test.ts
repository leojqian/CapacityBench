import test from 'node:test';
import assert from 'node:assert/strict';
import { initialChallenge, challengeReducer, hasTested } from '../lib/challenge.ts';

test('eight development calls consume budget; ninth is ignored', () => {
  let state = initialChallenge();
  const original = state;
  for (let i = 0; i < 8; i++) state = challengeReducer(state, {type: 'test', key: 'L4|16|1|lean'});
  assert.equal(state.tests.length, 8);
  assert.equal(original.tests.length, 0);
  assert.equal(challengeReducer(state, {type: 'test', key: 'other'}), state);
});

test('submission locks testing and resubmission until restart', () => {
  let state = challengeReducer(initialChallenge(), {type: 'submit', key: 'selected'});
  assert.equal(state.submission, 'selected');
  assert.equal(challengeReducer(state, {type: 'test', key: 'other'}), state);
  assert.equal(challengeReducer(state, {type: 'submit', key: 'other'}), state);
  state = challengeReducer(state, {type: 'reset'});
  assert.deepEqual(state, {tests: [], submission: null});
});

test('development results are only shown for a tested configuration', () => {
  const state = challengeReducer(initialChallenge(), {type: 'test', key: 'old'});
  assert.equal(hasTested(state, 'old'), true);
  assert.equal(hasTested(state, 'new'), false);
  assert.equal(hasTested(challengeReducer(state, {type: 'reset'}), 'old'), false);
});
