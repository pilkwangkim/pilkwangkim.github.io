'use strict';
const assert = require('node:assert/strict');
const { estimate, search } = require('../assets/js/article-labs-astar-proof.js');
const { runSearch } = require('../assets/js/article-labs-pathfinding.js');

// Independently encode the diagram for the heap-based editable-map solver.
const names = ['S', 'A', 'B', 'C', 'G'];
const graph = {
  start: 0, goal: 4,
  edges: [[[1, 2], [2, 3]], [[4, 9]], [[3, 1]], [[4, 1]], []]
};
const reference = runSearch(graph, { algorithm: 'dijkstra' });
assert.equal(reference.cost, 5);
assert.deepEqual(reference.path, [0, 2, 3, 4]);
function compare(h) {
  const independent = runSearch(graph, { hValues: names.map(name => h[name]) });
  const frames = search(h);
  const last = frames.at(-1);
  assert(last.accepted);
  assert.equal(last.best.G, independent.cost);
  assert.deepEqual(last.path, independent.path.map(id => names[id]));
  assert.deepEqual(last.expanded, independent.expandedOrder.map(id => names[id]));
  assert.deepEqual(frames.slice(0, -1).map(frame => frame.queue[0].node), [...last.expanded, 'G']);
  return frames;
}
for (const r of [0, 1.1, 10, NaN, '1']) assert.throws(() => estimate(r), RangeError);
for (let r = 1; r <= 9; r++) {
  const h = estimate(r);
  assert.deepEqual(h, { S: Math.min(2 + r, 5), A: r, B: 2, C: 1, G: 0 });
  const frames = compare(h);
  assert.equal(frames.at(-1).best.G, 5);
  assert.equal(frames.at(-1).expanded.join(''), r < 3 ? 'SABC' : 'SBC');
  for (const { queue, witness } of frames.slice(0, -1)) {
    assert(witness && witness.f <= 5);
    assert(queue[0].f <= witness.f);
  }
}
const baseline = search(estimate(1));
assert.deepEqual(baseline.slice(0, -1).map(frame => frame.witness.node), ['S', 'B', 'B', 'C', 'G']);
assert.deepEqual(baseline[2].queue.map(item => item.f), [5, 11]);
assert.deepEqual(baseline[2].path, ['S', 'A', 'G']);
assert.deepEqual(baseline[4].queue.map(item => item.f), [5]); // Obsolete 11 filtered out.
const broken = compare({ ...estimate(1), B: 9 });
assert.deepEqual(broken[2].queue.map(item => item.f), [11, 12]);
assert.equal(broken[2].witness.f, 12);
assert.equal(broken.at(-1).best.G, 11);
assert.equal(broken.at(-1).queue[0].node, 'B');
console.log('PASS: all nine relaxations, optimal-prefix snapshots, overestimate counterexample, heap cross-check.');
