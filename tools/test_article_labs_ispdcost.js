'use strict';

const assert = require('node:assert/strict');
const { holdBudget, editRank, setupComparison, runtime, runtimeLabels } = require('../assets/js/article-labs-ispdcost.js');
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-10, a + ' vs ' + b);
let settings = 0;

// Compare against the scoring equation in ns, not the lab's ps units.
for (let n = 10; n <= 50; n++) {
  const r = holdBudget(n);
  assert.equal(r.slacks.length, 50);
  assert.equal(r.slacks.filter(s => s < -10).length, 50 - n);
  near(r.relief * n, 100);
  near(r.tns, -500);
  assert.equal(r.wns, n === 50 ? -10 : -12);
  near(r.penalty, n === 50 ? 0 : .002 / .010001 / 3);
  settings++;
}

// In this range only D3 crosses zero. A ties B on WNS at D2 = −32,
// but loses there because fixing D3 gives B an extra 1 ps of TNS.
for (let m = -40; m <= -10; m++) {
  const { base, a, b } = editRank(m);
  assert.deepEqual(base.slacks, [-40, m, -5]);
  assert.deepEqual(a.slacks, [-20, m, -5]);
  assert.deepEqual(b.slacks, [-32, m + 8, 3]);
  assert.deepEqual([base.wns, base.tns], [-40, m - 45]);
  assert.deepEqual([a.wns, a.tns], [m < -20 ? m : -20, m - 25]);
  assert.deepEqual([b.wns, b.tns], [-32, m - 24]);
  assert.deepEqual([a.dw, a.dt, b.dw, b.dt], [Math.min(20, m + 40), 20, 8, 21]);
  near(a.gain, (Math.min(20, m + 40) * (45 - m) + 800) / (120 * (45 - m)));
  near(b.gain, (8 * (45 - m) + 840) / (120 * (45 - m)));
  assert.equal(a.gain > b.gain, m >= -31);
  for (const language of [0, 1]) {
    const reading = setupComparison({ base, a, b }, (...args) => args[language]);
    if (m >= -31) {
      assert.ok(reading.includes(`(${a.dw - b.dw}/40 − 1/${45 - m}) / 3 ≈ ${(a.gain - b.gain).toFixed(5)}`));
    } else if (m === -32) {
      assert.match(reading, /WNS gains tie|WNS 개선 폭은 같습니다/);
    } else {
      assert.ok(reading.includes((b.dw - a.dw) + ' ps'));
    }
  }
  settings++;
}
const cross = editRank(-31);
assert.deepEqual([cross.a.dw, cross.b.dw, cross.a.dt, cross.b.dt], [9, 8, 20, 21]);
near(cross.a.gain - cross.b.gain, (1 / 40 - 1 / 76) / 3);
assert.equal(editRank(-15).a.gain.toFixed(3), '0.278');
assert.equal(editRank(-15).b.gain.toFixed(3), '0.183');

// Compare against the change of two absolute runtime scores on a nonzero base.
const cost = (t, f) => .05 * (t / 83.357 - 1) + .05 * (f / 255.5233 - 1);
for (let count = 1; count <= 5; count++) {
  for (let seconds = 1; seconds <= 6; seconds++) {
    for (let routing = 0; routing <= 10; routing++) {
      for (let milli = 5; milli <= 20; milli++) {
        const gain = milli / 1000, r = runtime(count, seconds, routing, gain);
        const incremental = t => cost(60 + t, 200 + t + routing) - cost(60, 200);
        assert.equal(r.tool, count * seconds);
        assert.equal(r.flow, r.tool + routing);
        near(r.net, gain - incremental(r.tool));
        near(incremental(r.breakEven), gain);
        assert.equal(r.net > 0, r.tool < r.breakEven);
        const labels = runtimeLabels(r);
        assert.equal(Math.sign(Number(labels.breakEven) - r.tool), Math.sign(r.net));
        const scaled = n => Math.round(n * 100000);
        const delta = scaled(r.toolCost) + scaled(r.flowCost) - scaled(incremental(r.tool));
        assert.equal(labels.roundedApart, delta !== 0);
        assert.ok(Math.abs(delta) <= 1);
        // Fixed plot scales and five-place output must not clip or hide a sign.
        assert.ok(r.flow <= 40 && r.toolCost + r.flowCost <= .030);
        assert.ok(Math.abs(r.net) > .000005);
        settings++;
      }
    }
  }
}
assert.equal(runtime(2, 5, 0, .010).breakEven.toFixed(1), '12.6');
const nearBreakEven = runtime(1, 6, 1, .005);
assert.equal(runtimeLabels(nearBreakEven).breakEven, '6.04');
assert.equal(nearBreakEven.net.toFixed(5), '0.00003');
assert.equal(runtime(3, 5, 0, .010).net.toFixed(4), '-0.0019');
assert.ok(runtime(2, 5, 5, .010).net > 0);
console.log('ISPD score models passed ' + settings + ' settings.');
