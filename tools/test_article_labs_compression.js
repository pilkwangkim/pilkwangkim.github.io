'use strict';
const assert = require('node:assert/strict');
const { cost, encode, decode, validForecast, validWalk } = require('../assets/js/article-labs-compression');
const near = (a, b) => assert(Math.abs(a - b) < 1e-12, a + ' differs from ' + b);
const p = [1/2, 1/4, 1/8, 1/8];
const matched = cost(50, '2:1:1');
assert.deepEqual(matched.q, p);
assert.deepEqual(matched.terms, [4, 4, 3, 3]);
assert.equal(matched.total, 14);
assert.equal(matched.words.join(' '), '0 10 0 110 0 10 0 111');
for (const m of [matched, cost(25, '1:1:1'), cost(25, '4:1:1')]) {
  assert.equal(m.words.join('').length, m.total);
  const book = [0, 1, 3, 7].map(i => m.words[i]);
  book.forEach((word, i) => {
    assert.equal(2 ** -word.length, m.q[i]);
    assert(!book.some((other, j) => i !== j && other.startsWith(word)));
  });
}
assert.equal(cost(40, '3:2:1').words, null);
assert.equal(matched.extra, 0);
assert.equal(cost(25, '1:1:1').top, 0);
assert.equal(cost(25, '1:1:1').total, 16);
assert.equal(cost(25, '4:1:1').top, 1);
assert.equal(cost(25, '4:1:1').total, 16);
assert.deepEqual(cost(40, '3:2:1').q, [.4,.3,.2,.1]);
near(cost(90, '2:1:1').cross, 2.486965594166206);
for (const split of ['2:1:1', '1:1:1', '4:1:1', '3:2:1']) {
  const min = cost(50, split).cross;
  for (let a = 1; a <= 99; a++) {
    const { q, h, cross, extra, top, total } = cost(a, split);
    near(q.reduce((x,y) => x+y), 1);
    near(Math.max(...q), q[top]);
    near(h, 1.75);
    near(extra, p.reduce((s,x,i) => s + x * Math.log2(x / q[i]), 0));
    near(total, -Math.log2(q[0]**4 * q[1]**2 * q[2] * q[3]));
    near(total / 8, cross);
    assert(cross >= min && cross < 4.5 && extra >= 0);
  }
}
for (const a of [-1, 0, 100, '10', NaN, .1]) assert(!validForecast({a, split: '1:1:1'}));
assert.throws(() => cost(25, '0:3:0'));
const example = encode('ABAC');
assert.equal(example.bits, '0011001');
assert.deepEqual(example.cell, { lo: 25n, hi: 26n, scale: 128n });
assert.deepEqual(example.intervals.map(({lo, hi}) => [lo, hi]), [
  [0n,1n], [0n,4n], [16n,28n], [160n,208n], [1936n,2032n]
]);
const recovered = decode(example.bits, 4);
assert.equal(recovered.numerator, 51n);
assert.equal(recovered.denominator, 256n);
assert.equal(recovered.message, 'ABAC');
for (const message of ['', 'A ', 'AA\nA', 'AAAAAAAAB', 'ABCD!', 'ab', null, 7]) assert.throws(() => encode(message));
for (const bits of ['', '2', '00 ', '0'.repeat(29), null, ['0']]) assert.throws(() => decode(bits, 2));
for (const count of [-1, 0, 3.5, 9]) assert.throws(() => decode('0', count));
const state = { mode: 'decode', step: 4, message: 'ABCD' };
assert(validWalk(state));
for (const change of [{mode:'garbage'}, {message:'AX'}, {step:5}, {step:-1}, {step:'2'}, {step:.4}])
  assert(!validWalk({...state, ...change}));

// Test all short messages. Layout partitions must meet without gaps, in lexical order.
let checked = 0;
for (let n = 1; n <= 8; n++) {
  let previous = 0n;
  const scale = 10n ** BigInt(n);
  for (let i = 0; i < 4**n; i++) {
    const message = i.toString(4).padStart(n, '0').replace(/./g, d => 'ABCD'[d]);
    const {intervals, bits, cell} = encode(message);
    const {lo, hi} = intervals.at(-1);
    assert.equal(lo, previous);
    previous = hi;
    assert.equal(hi-lo, [...message].reduce((w, c) => w * BigInt(4-'ABCD'.indexOf(c)), 1n));
    assert.equal(decode(bits, n).message, message);
    assert.equal(cell.scale, 1n << BigInt(bits.length));
    assert.equal(cell.lo, BigInt('0b'+bits));
    assert(cell.lo*scale >= lo*cell.scale && cell.hi*scale <= hi*cell.scale);
    assert((cell.lo-1n)*scale < lo*cell.scale, 'must be leftmost');
    // Every shorter aligned interval contains whole cells at one bit less than this length.
    const coarser = cell.scale / 2n;
    assert((hi * coarser) / scale - ((lo*coarser + scale - 1n) / scale) < 1n, 'shorter prefix fits');
    checked++;
  }
  assert.equal(previous, scale);
}
console.log('Compression labs passed all 396 forecasts and ' + checked + ' messages, exact round trips, shortest prefixes and state bounds.');
