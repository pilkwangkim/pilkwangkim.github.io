'use strict';

const assert = require('node:assert/strict');
const { trace, matrix, board, scores, trackCosts, proof } = require('../assets/js/article-labs-assignment.js');

for (let b = 10; b <= 20; b++) {
  const [projectA, projectB] = scores(b);
  assert.equal(projectA, 18);
  assert.equal(projectB, b + 2);
  assert.equal(Math.sign(projectA - projectB), Math.sign(16 - b));
  for (const beta of ['A', 'B']) {
    const { points, current, swapped, advantage, gain } = board(b, beta);
    assert.deepEqual(points, [[2, 8], [10, b]]);
    assert.deepEqual(advantage, [6, b - 10]);
    assert.equal(current.beta, beta);
    assert.equal(current.alpha, beta === 'A' ? 'B' : 'A');
    assert.deepEqual(swapped, board(b, current.alpha).current);
    assert.equal(current.total, beta === 'A' ? 18 : 2 + b);
    assert.equal(gain, beta === 'A' ? b - 16 : 16 - b);
    assert.equal(gain === 0, b === 16);
  }
}

for (let tick = 0; tick <= 60; tick++) {
  const m = trackCosts(tick);
  const [a, b] = m.predicted;
  assert(Math.abs(m.straight - (Math.abs(a - 4) + Math.abs(b - 6))) < 1e-12);
  assert(Math.abs(m.cross - (Math.abs(a - 6) + Math.abs(b - 4))) < 1e-12);
  assert.equal(m.best, tick === 50 ? 'tie' : tick < 50 ? 'straight' : 'cross');
}
assert.deepEqual(trackCosts(50), { predicted: [5, 5], straight: 2, cross: 2, best: 'tie' });

const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
for (let d = 0; d <= 3; d += .5) {
  const f = proof(d);
  assert.equal(f.D, 3 + d);
  assert.equal(f.slack, 2 - d);
  assert.equal(f.total, 5);
  assert.equal(f.total, f.D + f.slack);
  assert.equal(f.valid, d <= 2);
  assert.equal(f.certified, d === 2);
  assert.deepEqual(f.reduced, [[3 - d, 0, 2 - d], [2 - d, 0, 5 - d], [1, d, 0]]);
  for (const permutation of perms) {
    const cost = permutation.reduce((sum, j, i) => sum + matrix(false)[i][j], 0);
    const gap = permutation.reduce((sum, j, i) => sum + f.reduced[i][j], 0);
    assert.equal(cost, f.D + gap);
    if (f.valid) assert(f.D <= cost);
  }
}
function checkTrace(cost) {
  const frames = trace(cost);
  const minimum = Math.min(...perms.map(p => p.reduce((sum, j, i) => sum + cost[i][j], 0)));
  let bound = frames[0].bound, size = 0;
  for (const f of frames) {
    assert.equal(f.S.length, f.T.length + (f.event === 'augment' ? 0 : 1));
    assert.equal(f.bound, f.u.concat(f.v).reduce((a, b) => a + b));
    assert(f.bound <= minimum);
    if (f.event === 'price') {
      assert(f.delta > 0 && f.fresh.length);
      bound += f.delta;
      for (const [i, j] of f.fresh) {
        assert(f.S.includes(i) && !f.T.includes(j));
        assert.equal(f.reduced[i][j], 0);
      }
    }
    assert.equal(f.bound, bound);
    if (f.event === 'augment') size++;
    const used = f.match.filter(j => j >= 0);
    assert.equal(used.length, size);
    assert.equal(new Set(used).size, size);
    f.reduced.forEach((row, i) => row.forEach((r, j) => {
      assert.equal(r, cost[i][j] - f.u[i] - f.v[j]);
      assert(r >= 0);
      if (j === f.match[i]) assert.equal(r, 0);
    }));
    if (f.event === 'path') {
      assert.equal(f.path[0][0], f.root);
      assert(!used.includes(f.col));
      f.path.forEach(([i, j], k) => {
        assert.equal(f.reduced[i][j], 0);
        assert.equal(f.match[i], k ? f.path[k - 1][1] : -1);
      });
    }
  }
  assert.equal(frames.at(-1).total, minimum);
  assert.equal(bound, minimum);
  assert.equal(size, 3);
  return frames;
}

for (const changed of [false, true]) {
  const frames = checkTrace(matrix(changed));
  assert.equal(frames.length, changed ? 13 : 11);
  const price = frames.find(f => f.event === 'price');
  assert.equal(price.delta, 2);
  assert.deepEqual(price.fresh, [[1, 0], [0, 2]]);
  assert.deepEqual(frames.at(-1).match, changed ? [2, 1, 0] : [1, 0, 2]);
  assert.equal(frames.at(-1).total, changed ? 4 : 5);
  assert.deepEqual(frames.at(-2).path, changed ? [[2, 0], [1, 1], [0, 2]] : [[2, 2]]);
}
// Check all ties, negative costs and reroutes across every 3 × 3 ternary matrix.
for (let code = 0; code < 3 ** 9; code++) {
  const cost = matrix(false).map((row, i) => row.map((_, j) => Math.floor(code / 3 ** (3 * i + j)) % 3 - 1));
  checkTrace(cost);
}
console.log('Assignment: 11 scores × 2 task assignments, 61 motion settings, 7 potential shifts × 6 plans, both traces and all 19,683 ternary matrices passed.');
