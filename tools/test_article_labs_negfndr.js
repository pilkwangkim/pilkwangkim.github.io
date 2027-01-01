'use strict';

const assert = require('node:assert/strict');
const { solve, explain, SCALE, EF, STEP } = require('../assets/js/article-labs-negfndr.js');
const near = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) < tol, a + ' vs ' + b);
near(EF, .03540646882294098, 1e-14);
near(STEP, .00005, 1e-15);
near(SCALE, 77.48091734611054);
for (const value of [-1, 1.5, 201, NaN, '85', null]) assert.throws(() => solve(value), RangeError);

// Reference: tools/negf_ndr_figures.py, complex tridiagonal elimination on
// the article grid (independent of the lab's determinant recurrence).
const iv = new Map([
  [0, 0], [1, .1291916228180408], [20, 8.52950843141607], [40, 43.586201964592775],
  [85, 57.31218180043182], [90, 56.35330671358212], [99, 35.9386751782668],
  [100, 26.041168176453546], [101, 7.93767264371685], [102, 4.358533785629481],
  [130, .8984168838704051], [149, .6518583706781826], [200, 1.1226804238994625]
]);
near(solve(0).t[1009], .9896514064257099);
near(solve(85).t[158], .9979930100060388);
near(solve(100).t[7], .6607788669273057);
near(solve(149).t[158], .0001823667574438397);

const peak = solve(85);
let last = 0;
for (let mV = 0; mV <= 200; mV++) {
  const d = solve(mV);
  if (iv.has(mV)) near(d.current, iv.get(mV));
  near(d.u[0], 0);
  near(d.u[89], -mV / 1000);
  for (let j = 0; j < 90; j++) {
    near(d.u[j] + j * mV / 89000, [38, 39, 40, 49, 50, 51].includes(j) ? .45 : 0);
  }
  assert.equal(d.t.length, 1609);
  let sum = 0;
  for (let i = 0; i < d.t.length; i++) {
    assert.ok(d.t[i] >= 0 && d.t[i] <= 1);
    assert.ok(d.occupation[i] >= 0 && d.occupation[i] <= 1);
    assert.ok(d.spectrum[i] >= 0 && d.spectrum[i] <= SCALE);
    const e = .05 * i;
    const f = mu => 1 / (1 + Math.exp((e - mu) / 3));
    const difference = f(EF * 1000) - f(EF * 1000 - mV);
    near(d.occupation[i], difference, 1e-13);
    near(d.spectrum[i], d.t[i] * difference * SCALE);
    if (i) sum += (d.spectrum[i - 1] + d.spectrum[i]) * .025;
  }
  near(d.current, sum);
  if (mV) assert.ok((mV > 85 && mV <= 149) ? d.current < last : d.current > last);
  last = d.current;
  for (const language of [0, 1]) {
    const note = explain(d, peak, (...args) => args[language]);
    assert.ok(note && !/undefined|NaN/.test(note));
    if (mV === 85) assert.match(note, /7\.90 meV/);
    if (mV === 100) assert.match(note, /0\.35 meV/);
    if (mV === 149) assert.match(note, /1\.14%/);
  }
}
console.log('NEGF Example B: 201 bias settings, 13 independent current references and both languages passed.');
