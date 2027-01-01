'use strict';
const assert = require('node:assert/strict');
const { record, four, wheel, butterfly, reuse, valid, shortcuts, cancellation } = require('../assets/js/article-labs-fft');
const close = (a, b) => assert(Math.abs(a - b) < 1e-9, a + ' != ' + b);
const match = (a, b) => a.forEach((v, i) => close(v, b[i]));
const range = n => Array.from({ length: n }, (_, i) => i);
const tau = 2 * Math.PI;

match(four({ phase: 0 }).samples, [1, 0, -1, 0]);
match(four({ phase: -90 }).samples, [0, 1, 0, -1]);
match(four({ phase: -90 }).arrow, [0, -2]);
match(four({ phase: 45 }).arrow, [Math.SQRT2, Math.SQRT2]);
for (let phase = -180; phase <= 180; phase++) {
  const { samples, arrow, radius } = four({ phase });
  const angle = phase * Math.PI / 180;
  match(arrow, [2 * Math.cos(angle), 2 * Math.sin(angle)]);
  match(arrow, [Math.cos, Math.sin].map(fn =>
    samples.reduce((sum, x, n) => sum + x * fn(-tau * n / 4), 0)));
  close(radius, 2);
}
for (const phase of [NaN, '45', 2.5, 181, -181]) assert.throws(() => four({ phase }));

const base = { f: 7, a: .5, phase: 0 };
const ref = record(base);
// Ordinary controls must not reset the other sliders.
for (const [name, key] of Object.entries({ record:'f', reuse:'n', four:'phase', wheel:'k' })) {
  for (const [, patch] of shortcuts[name]) assert.deepEqual(Object.keys(patch), [key]);
}
const selectFrequency = Object.fromEntries(shortcuts.record);
const selectIndex = Object.fromEntries(shortcuts.reuse);
assert.deepEqual({ f:7, a:.8, phase:90, ...selectFrequency['25 Hz'] }, { f:25, a:.8, phase:90 });
assert.deepEqual({ ...base, ...selectFrequency['29 Hz'] }, { f:29, a:.5, phase:0 });
assert.deepEqual({ k:3, n:1, delta:-3, ...selectIndex['n = 2'] }, { k:3, n:2, delta:-3 });
assert.deepEqual(cancellation, { f:29, a:1, phase:180 });
assert.deepEqual(record({ ...base, f:9 }).bins,[3,9]);
assert.deepEqual(record({ ...base, f:7.5 }).bins,[3,7,8]);
assert.deepEqual(record({ ...base, f:24.5 }).bins,[3,7,8]);
const cancelled = record(cancellation);
assert.deepEqual(cancelled.bins,[3]);
match(cancelled.samples,range(32).map(()=>0));
assert(record({ ...base, f:9 }).amplitudes[9] > .499);
for (const m of [9,25]) match(wheel({k:5,m}).sum,wheel({k:5,m:m-1}).sum);
match(ref.amplitudes, range(17).map(k => k === 3 ? 1 : k === 7 ? .5 : 0));
for (const f of [0, 16]) {
  close(record({ ...base, f }).amplitudes[f], .5);
  close(record({ ...base, f, phase: 90 }).amplitudes[f], 0);
}
close(record({ f: 3, a: 1, phase: 180 }).amplitudes[3], 0);
assert(record({ ...base, f: 7.5 }).amplitudes[8] > .25);
for (let phase = -180; phase <= 180; phase += 15) {
  match(record({ ...base, phase }).amplitudes, ref.amplitudes);
  match(record({ ...base, phase }).samples, record({ ...base, f: 25, phase: -phase }).samples);
  for (let f = 0; f <= 29; f += .25) {
    const { samples, amplitudes } = record({ f, a: 1, phase });
    assert(samples.every(v => Math.abs(v) <= 2 + 1e-10));
    assert(amplitudes.every(v => v >= 0 && v <= 2 + 1e-10));
    // Parseval with one-sided amplitudes, including DC and Nyquist.
    close(samples.reduce((sum, v) => sum + v*v, 0) / 32,
      amplitudes.reduce((sum, v, k) => sum + v*v / (k === 0 || k === 16 ? 1 : 2), 0));
  }
}

for (const k of range(32)) {
  const { path, sum } = wheel({ k, m: 32 });
  match(sum, [[3, 29].includes(k) ? 16 : [7, 25].includes(k) ? 8 : 0, 0]);
  for (let m = 1; m <= 32; m++) {
    const p = wheel({ k, m }).sum;
    match(p, path[m]);
    assert(p[0] >= -4 && p[0] <= 17 && Math.abs(p[1]) <= 6 && Math.hypot(...p) <= 16 + 1e-10);
    const angle = tau * k * (m - 1) / 32;
    match(p.map((x, i) => x - path[m - 1][i]),
      [Math.cos(angle), -Math.sin(angle)].map(v => v * ref.samples[m - 1]));
  }
}

for (const k of range(4)) for (let odd = 0; odd <= 3; odd += .25) {
  const { plus, minus } = butterfly({ k, odd });
  const x = [1, odd, 0, 0, 0, 0, 0, 0];
  const dft = b => [Math.cos, Math.sin].map(fn =>
    x.reduce((sum, v, n) => sum + v * fn(-tau * n * b / x.length), 0));
  match(plus, dft(k));
  match(minus, dft(k + 4));
  match(plus.map((v, i) => v + minus[i]), [2, 0]);
}

// Recompute the two full eight-point DFT rows independently. In particular,
// do not derive the second row by changing signs in the test oracle.
const meeting = reuse({ k:1, n:1, delta:-2 });
match(meeting.q, [0,0]);
meeting.outputs.forEach(value => match(value, [1,-3]));
const pairDFT = (samples, bin) => [Math.cos, Math.sin].map(fn =>
  samples.reduce((sum, x, n) => sum + x * fn(-tau * bin * n / 8), 0));
for (const k of range(4)) for (const n of range(8)) for (let delta = -3; delta <= 3; delta++) {
  const base = [1, 2, 3, 0, 0, 0, 0, 0], x = [...base];
  x[n] += delta;
  const model = reuse({ k, n, delta });
  assert.deepEqual(model.samples, x);
  match(model.even, pairDFT(x.map((v, i) => i % 2 ? 0 : v), k));
  match(model.q, pairDFT(x.map((v, i) => i % 2 ? v : 0), k));
  [k, k + 4].forEach((bin, index) => {
    const expected = pairDFT(x, bin), previous = pairDFT(base, bin);
    match(model.outputs[index], expected);
    assert(model.outputs[index].every(v => Math.abs(v) <= 9 + 1e-10));
    match(model.changes[index], expected.map((v, j) => v - previous[j]));
    for (const p of range(8)) {
      const angle = -tau * bin * p / 8;
      match(model.rows[index][p], [Math.cos(angle), Math.sin(angle)]);
    }
  });
}
for (const name of ['record', 'four', 'wheel', 'butterfly', 'reuse']) {
  for (const arg of [null, [], {}, '']) assert(!valid(name, arg));
}
for (const change of [{a:'1'}, {f:NaN}, {f:30}, {phase:8}, {f:1.99}, {extra:0}])
  assert.throws(() => record({ ...base, ...change }));
assert.throws(() => wheel({ k: 32, m: 16 }));
assert.throws(() => wheel({ k: 1, m: 0 }));
assert.throws(() => butterfly({ k: 4, odd: 1 }));
assert.throws(() => butterfly({ k: 0, odd: .01 }));
for (const change of [{ k:4 }, { n:8 }, { n:-1 }, { delta:4 }, { delta:.25 }, { k:'2' }])
  assert.throws(() => reuse({ k:1, n:1, delta:0, ...change }));
console.log('FFT: 361 starting angles, 2925 spectral energy checks, aliasing, 1024 partial sums, 52 butterflies, 224 paired DFT cases and bounds passed.');
