'use strict';

const assert = require('node:assert/strict');
const { bufferDelay, corners, trial } = require('../assets/js/article-labs-ispdcell.js');

// Figure 13A, including a quarter-span site and an exact break-even case.
assert.deepEqual(bufferDelay(60, 50, 20), { first: 15, last: 15, saved: 30, total: 50, delta: -10 });
assert.deepEqual(bufferDelay(24, 50, 20), { first: 6, last: 6, saved: 12, total: 32, delta: 8 });
assert.equal(bufferDelay(60, 25, 20).total, 57.5);
assert.equal(bufferDelay(24, 50, 12).delta, 0);
for (const w of [24, 60]) for (let c = 10; c <= 30; c++) for (let p = 10; p <= 90; p += 5) {
  const b = bufferDelay(w, p, c);
  const reverse = bufferDelay(w, 100 - p, c);
  assert.equal(b.first, reverse.last);
  assert.equal(b.total, reverse.total);
  assert(Math.abs(b.saved - 2 * w * p * (100 - p) / 10000) < 1e-10);
  assert(Math.abs(b.total - (w + c - b.saved)) < 1e-10);
  assert(b.total >= w / 2 + c && b.total < 80);
}

// The same pin and hold requirement at all corners, not three unrelated paths.
assert.deepEqual(corners('RVT', 75).map(row => row.slack), [-2, 10, 18]);
assert.deepEqual(corners('LVT', 75).map(row => row.slack), [-4.12, 6.5, 12.66]);
for (let limit = 70; limit <= 90; limit++) {
  const rvt = corners('RVT', limit);
  const lvt = corners('LVT', limit);
  lvt.forEach((row, i) => {
    assert.equal(row.name, ['BC', 'TC', 'WC'][i]);
    assert.equal(row.arrival, [70.88, 81.5, 87.66][i]);
    assert(Math.abs(row.slack + limit - row.arrival) < 1e-10);
    assert(row.slack < rvt[i].slack);
  });
}

// Section 9.2: changing an endpoint's violation and changing the penalty
// are different events. Independently sum the shortfalls in hundredths of ps.
for (const other of [-900, -999.5]) for (let h = 100; h <= 300; h++) {
  const old = trial('RVT', h / 100, other);
  const edited = trial('LVT', h / 100, other);
  const deficit = Math.max(0, 212 - h);
  const total = -other * 100 + deficit;
  assert.equal(old.setup, -4);
  assert.equal(old.tns, other);
  assert.equal(old.hold, h / 100);
  assert(!old.violation && !old.rollback);
  assert.equal(edited.setup, 1.34);
  assert.equal(edited.hold, (h - 212) / 100);
  assert.equal(edited.wns, -8);
  assert.equal(edited.tns, -total / 100);
  assert.equal(edited.violation, h < 212);
  assert.equal(edited.excess, Math.max(total - 100000, 0) / 100);
  assert.equal(edited.rollback, total > 100000);
}
assert.equal(trial('LVT', 1, -900).tns, -901.12);
assert.equal(trial('LVT', 1, -999.5).excess, .62);
assert(!trial('LVT', 1.62, -999.5).rollback);
assert(!trial('LVT', 2.12, -999.5).violation);
console.log('ISPD: wire delays, corner arrivals and the shared NAND hold screen passed across all input settings.');
