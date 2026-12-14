'use strict';
const assert = require('node:assert/strict');
const { timing } = require('../assets/js/article-labs-ispd.js');

assert.deepEqual(timing(800, 40, 0), {
  latest: 770, earliest: 65, setupLimit: 800, holdLimit: 75,
  setup: 30, hold: -10, lower: 10, upper: 30, feasible: true, passes: false
});
for (const [b, setup, hold, passes] of [
  [9, 21, -1, false], [10, 20, 0, true], [20, 10, 10, true],
  [30, 0, 20, true], [31, -1, 21, false]
]) {
  const r = timing(800, 40, b);
  assert.deepEqual([r.setup, r.hold, r.passes], [setup, hold, passes]);
}
assert.equal(timing(770, 40, 10).feasible, false);
assert.equal(timing(780, 40, 10).passes, true);
assert.equal(timing(830, -20, 0).passes, true);

// Exhaust the 1 ps slider grid. Compare the window with the list of delays
// that satisfy both edge inequalities, including singleton and empty sets.
let cases = 0;
for (let t = 750; t <= 850; t++) {
  for (let s = -20; s <= 80; s++) {
    const allowed = [];
    const initial = timing(t, s, 0);
    for (let b = 0; b <= 120; b++) {
      const r = timing(t, s, b);
      const ok = 770 + b + 40 <= t + s && 65 + b - 35 >= s;
      assert.equal(r.passes, ok);
      assert.equal(r.lower, initial.lower);
      assert.equal(r.upper, initial.upper);
      assert.equal(r.setup + r.hold, t - 780);
      assert.equal(r.setup, initial.setup - b);
      assert.equal(r.hold, initial.hold + b);
      assert.ok(r.latest >= 660 && r.latest <= 900 && r.setupLimit >= 660 && r.setupLimit <= 900);
      assert.ok(r.earliest >= 0 && r.earliest <= 240 && r.holdLimit >= 0 && r.holdLimit <= 240);
      if (ok) allowed.push(b);
      cases++;
    }
    assert.equal(initial.feasible, Boolean(allowed.length));
    if (allowed.length) {
      assert.equal(initial.lower, allowed[0]);
      assert.equal(initial.upper, allowed.at(-1));
    }
  }
}
console.log('ISPD timing window passed all ' + cases + ' slider settings.');
