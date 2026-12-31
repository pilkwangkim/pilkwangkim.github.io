// Run with node tools/test_astar_workshop.js. No browser or external packages.
'use strict';
const assert = require('node:assert/strict');
const { race, challenge } = require('../assets/js/article-labs-astar-workshop.js');
const { judgeCodeCases } = require('../assets/js/article-labs-pathfinding.js');
const { coding } = require('../assets/data/astar-exercises.json');

// Independent open-grid oracle. All optimal prefixes have f=28. FIFO visits
// successive diagonals east first; smaller h keeps moving east, then south.
const cells = Array.from({ length: 225 }, (_, i) => i);
const depth = i => i % 15 + Math.floor(i / 15);
const diagonals = cells.slice().sort((a, b) => depth(a) - depth(b) || a - b);
const perimeter = cells.filter(i => i < 15 || i % 15 === 14);
for (const [smallerH, order, count] of [[false, diagonals, 224], [true, perimeter, 28]]) {
  const run = race(smallerH);
  assert.deepEqual(run.selectedOrder, order);
  assert.deepEqual(run.expandedOrder, order.slice(0, -1));
  assert.equal(run.expanded, count);
  assert.equal(run.cost, 28);
  assert.deepEqual(run.path, perimeter);
  for (const i of order) {
    assert.equal(run.g[i], depth(i));
    assert.equal(run.h(i), 28 - depth(i));
  }
}

const weighted = 'g + 1.1*h';
const rows = judgeCodeCases(coding.cases, {
  priority: weighted, relaxation: 'candidate < old_g', goalCheck: 'pop'
});
assert.equal(rows.length, 8);
assert.ok(rows.every(row => row.passed), 'The original eight cases miss the counterexample');
assert.equal(challenge(weighted, 24, 20, 20).result.cost, 21); // Initial controls.
const trap = challenge(weighted, 22, 20, 20);
assert.deepEqual([trap.a, trap.g, trap.result.cost, trap.optimum], [23, 22, 22, 21]);
assert.equal(challenge('g + h', 22, 20, 20).result.cost, 21);
assert.equal(challenge(weighted, 23, 20, 20).result.cost, 23); // Tie favors G.

// S→G, S→A, A→G. The unweighted estimate is always admissible but a low
// h(A) can break consistency on S→A. Exact h(A) restores all three inequalities.
for (const direct of [15, 22, 35]) {
  for (const last of [10, 20, 30]) {
    for (const estimate of [0, 20, last, 30]) {
      const { optimum, h, result } = challenge('g + h', direct, last, estimate);
      assert.equal(optimum, Math.min(direct, 1 + last));
      assert.equal(h, Math.min(last, estimate));
      assert.equal(result.cost, optimum);
      assert.ok(optimum <= direct && h <= last);
      assert.equal(optimum <= 1 + h, estimate >= Math.min(last, direct - 1));
    }
  }
}
console.log('A* workshop passed: both tie traces, 8/8 baseline, weighted trap and boundary cases.');
