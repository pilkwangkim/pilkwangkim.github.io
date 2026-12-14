'use strict';

const assert = require('node:assert/strict');
const { validState, tokenSpan, tokenCosts, bits, visible } = require('../assets/js/article-labs-surprisal.js');
const { samples } = require('../assets/data/compression/trace.json');
let positions = 0, points = 0;

for (const lang of ['en', 'ko']) {
  const sample = samples[lang];
  const bytes = Buffer.from(sample.text, 'utf8');
  assert.equal(sample.bytes, bytes.length);
  assert.equal(sample.tokens, sample.pieces.length);
  assert.equal(sample.tokens, lang === 'en' ? 28 : 34);
  assert.equal(sample.platform.index, sample.pieces.findIndex(piece => piece.text === '8'));
  assert.equal(sample.platform.alternate_id, 24);
  assert.equal(sample.pieces[sample.platform.index].id, 23);
  assert.equal(sample.platform.alt_bits.length, 3);
  let nextByte = 0;
  for (let i = 0; i < sample.tokens; i++) {
    const piece = sample.pieces[i];
    assert(validState(samples, { lang, position: i + 1 }));
    const span = tokenSpan(sample, i);
    assert.equal(span.before + span.selected + span.after, sample.text);
    assert.equal(span.start, nextByte);
    nextByte += piece.bytes;
    assert.equal(span.end, nextByte);
    assert.equal(span.split, false);
    assert.equal(bytes.subarray(span.start, span.end).toString(), span.selected);
    assert.equal(span.selected, piece.text);
    const { rows, limit } = tokenCosts(sample, i);
    assert.equal(rows.length, 3);
    for (const [j, row] of rows.entries()) {
      const measured = sample.passes[j].surprisal[i];
      assert.deepEqual(row, i === sample.platform.index ? [measured, sample.platform.alt_bits[j]] : [measured]);
      for (const cost of row) {
        assert(cost <= limit && cost > 0);
        assert(Number(bits(cost)) > 0);
        assert(Math.abs(Number(bits(cost)) - cost) < 0.000051);
        points++;
      }
    }
    positions++;
  }
  assert.equal(nextByte, bytes.length);
  assert.equal(visible(tokenSpan(sample, sample.tokens - 1).selected), '↵');
  assert.equal(visible(' K'), '␠K');
  for (const pass of sample.passes) {
    assert.equal(pass.surprisal.length, sample.tokens);
    assert(Math.abs(pass.bits - pass.surprisal.reduce((sum, n) => sum + n, 0)) < 1e-10);
  }
  for (const position of [0, -1, 1.2, '1', null, sample.tokens + 1, Infinity]) {
    assert(!validState(samples, { lang, position }));
  }
}
for (const invalid of [null, {}, { lang: 'kr', position: 1 }, { lang: ['en'], position: 2 }]) {
  assert(!validState(samples, invalid));
}
// Here two tokens split 열, and the next two split a four-byte code point.
const split = { text: 'K열🚆!', pieces: [1, 2, 1, 1, 3, 1].map(bytes => ({ bytes })) };
for (const [i, glyph] of ['K', '열', '열', '🚆', '🚆', '!'].entries()) {
  const span = tokenSpan(split, i);
  assert.equal(span.selected, glyph);
  assert.equal(span.split, i > 0 && i < 5);
  assert.equal(span.before + span.selected + span.after, split.text);
}
assert.equal(points, 192);
console.log('Surprisal lab passed for ' + positions + ' token positions, ' + points + ' costs, and split UTF-8 characters.');

const { platformScores } = require('../assets/js/article-labs-surprisal.js');
const { cases } = require('../assets/data/compression/order.json');
assert.equal(cases.length, 6);
for (const current of ['8', '9']) {
  for (const order of ['old_then_current', 'current_then_old', 'from_to']) {
    const row = cases.find(c => c.current === current && c.order === order);
    const result = platformScores(cases, { current, order });
    assert.equal(result.prefix, row.prefix);
    assert(result.prefix.endsWith('\nK742 열차의 현재 출발 승강장은 '));
    assert.equal(result.favoured, order === 'from_to' ? row.old : current);
    assert(Math.abs(result.difference - row.old_minus_current_bits) < 1e-12);
    assert.deepEqual(result.gloss.match(/[89]/g),
      order === 'current_then_old' ? [current, row.old] : [row.old, current]);
    assert.deepEqual(result.digits.map(d => d.digit), ['8', '9']);
    assert(result.digits[0].percent + result.digits[1].percent < 100);
    for (const { digit, percent, cost } of result.digits) {
      assert.equal(percent, row.probabilities[digit] * 100);
      assert(Math.abs(cost - row.bits[digit]) < 1e-12);
    }
  }
}
for (const bad of [null, {}, { current: '8', order: 'other' }, { current: 9, order: 'from_to' }, { current: '7', order: 'from_to' }]) {
  assert.equal(platformScores(cases, bad), null);
}
console.log('Platform lab passed all six prefixes, probability and bit comparisons, and invalid states.');
