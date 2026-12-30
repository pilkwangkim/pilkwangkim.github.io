'use strict';
const assert = require('node:assert/strict');
const g = require('../assets/js/article-labs-gemma.js');
assert.equal(g.normalizeLimit(0, false), 10);
assert.equal(g.normalizeLimit(0, true), 0);
assert.equal(g.normalizeLimit(null, true), 10);
assert.equal(g.normalizeLimit(5, true), 5);
assert.equal(g.admittedCalls(32768, 8192, 18033, 119), 55);
assert.equal(g.admittedCalls(32768, 8192, 24578, 119), 0);
assert.equal(g.admittedCalls(100, 20, 80, 1), 1);
assert.equal(g.admittedCalls(32768, 8192, 18033, 20), 328);
assert.equal(g.parsedPath('read_file{filepath:<|"|>x.py\\",start_line\\":400<|"|>}'), 'x.py\\",start_line\\":400');
const factories = {};
global.window = { ArticleLabs: { register(id, factory) { factories[id] = factory; } } };
delete require.cache[require.resolve('../assets/js/article-labs-gemma.js')];
require('../assets/js/article-labs-gemma.js');
delete global.window;
for (const growth of [20, 66, 119, 500]) {
  let plot;
  factories['gemma-context']({
    control: (en, ko, opts) => ({ value: opts.min === 20 ? growth : opts.value }),
    metric: () => ({}), view: { replaceChildren() {}, append() {} }, status: {},
    text: en => en, plot: p => { plot = p; }, onChange: fn => fn()
  });
  const firstRejected = g.admittedCalls(32768, 8192, 18033, growth) + 1;
  assert.ok(plot.x[1] >= firstRejected);
  assert.equal(plot.series[1].points.at(-1)[0], plot.x[1]);
  assert.ok(plot.series[0].points.at(-1)[1] > 32768);
}
assert(g.admittedCalls(32768, 4096, 18033, 119) > 55);
assert.equal(g.parsedPath('read_file{filepath:<|"|>x.py<|"|>,start_line:4}'), 'x.py');
assert.equal(g.parsedPath('read_file{filepath:<|"|>x.py",start_line":4<|"|>}'), 'x.py",start_line":4');
assert(Math.abs(g.phi(0) - .5) < 1e-6);
const ref = g.finishChance(120, 20, 5, 2.5), slower = g.finishChance(120, 20, 5, 2.5, 1.18);
assert(ref > .99 && slower > .39 && slower < .41);
assert(slower * 12 / 58 < ref * 11 / 58);
assert.equal(g.finishChance(120, 20, 5, 0), 1);
assert.deepEqual(g.paired(2, 2, 3, 5), { n: 12, baseline: 4, candidate: 5, delta: 1 / 12, changed: 5 });
assert.equal(g.paired(0, 0, 0, 0).delta, 0);
console.log('Gemma article labs: contract, parser, admission, timing, and pairing invariants pass.');
