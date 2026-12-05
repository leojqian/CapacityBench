import test from 'node:test';
import assert from 'node:assert/strict';
import {Challenge} from '../dist/state.mjs';

test('eight tests, then submit and lock until restart', () => {
  const c = new Challenge();
  for (let i = 0; i < 8; i++) assert.equal(c.test('config', {cost: i}), true);
  assert.equal(c.test('config', {}), false);
  assert.equal(c.remaining, 0);
  assert.equal(c.submit('config', {score: 0.8}), true);
  assert.equal(c.submit('different', {}), false);
  assert.equal(c.test('config', {}), false);
  c.reset();
  assert.equal(c.remaining, 8);
  assert.equal(c.submission, null);
});

test('results only belong to the tested configuration', () => {
  const c = new Challenge();
  c.test('old', {cost: 3});
  assert.deepEqual(c.latest('old'), {cost: 3});
  assert.equal(c.latest('new'), null);
  c.reset();
  assert.equal(c.latest('old'), null);
});
