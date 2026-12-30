'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const lab = require('../assets/js/article-labs-rsna.js');
const { parseCSV } = require('../assets/js/article-labs.js');
const near = (a, b, eps = 1e-10) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
near(lab.auc([1, 0], [.8, .2]), 1);
near(lab.auc([1, 0], [.2, .8]), 0);
near(lab.auc([1, 0], [.5, .5]), .5);
const labels = [1, 1, 0, 0], scores = [.9, .4, .8, .1];
near(lab.auc(labels, scores), lab.auc(labels, scores.map(x => x ** 3)));
assert.deepEqual(lab.ranks([.2, .2, .9]), [.5, .5, 1]);
for (const q of [0, .02, .6, 1]) for (const p1 of [.01, .2, .8, .99]) for (const p2 of [.01, .3, .9, .99]) {
  const r = lab.windowLoss(q, p1, p2); assert.ok(r.combined <= r.separate + 1e-12);
  const h = 1e-6, z = lab.logit(p1), numeric = (lab.windowLoss(q, lab.sigmoid(z + h), p2).combined - lab.windowLoss(q, lab.sigmoid(z - h), p2).combined) / (2 * h);
  near(r.combinedGrad[0], numeric, 1e-7);
}
assert.equal(lab.teacherStatus(0, 1, [0, 1]), 'double-exclusion');
assert.equal(lab.teacherStatus(0, 1, [1]), 'evaluation-path');
assert.equal(lab.teacherStatus(0, 1, [0]), 'evaluation-excluded');
near(lab.geometry(130, 448, 16).pitch, 130 / 448);
near(lab.geometry(130, 448, 16).bytes / lab.geometry(130, 224, 16).bytes, 4);
const matrix = [[.99, .1, .3, .4], [.4, .8, .5, .6]];
assert.notDeepEqual(lab.reduce(matrix, .5, 'prob'), lab.reduce(matrix, .5, 'logit'));
// Two tied average ranks must retain equal weight after the second ranking.
const toy = [[.5, .9, .1, .3], [.9, .5, .7, .8], [.1, .1, .5, .5]];
assert.deepEqual(lab.reduce(toy, 1, 'nested'), [5 / 6, 5 / 6, 1 / 3]);
assert.deepEqual(lab.reduce(toy, .75, 'nested'), [.75 * 5 / 6 + .25 / 3, .75 * 5 / 6 + .25, .75 / 3 + .25 * 2 / 3]);
near(lab.reduce(toy, .5, 'mixed')[0], .5 * .75 + .5 * .2);
assert.equal(lab.budgetRecords.length, 6);
// A lightweight factory harness checks every control endpoint and both languages.
const factories = {};
global.window = { ArticleLabs: { register: (id, factory) => { factories[id] = factory; } } };
delete require.cache[require.resolve('../assets/js/article-labs-rsna.js')];
require('../assets/js/article-labs-rsna.js');
delete global.window;
function node() { return { append() {}, replaceChildren() {}, addEventListener() {}, textContent: '' }; }
function context(ko, preset) {
  const controls = [], ctx = { root: { dataset: { preset } }, ko, text: (en, kr) => ko ? kr : en, el: node, svg: node, view: node(), status: node(), metric: node, format: (v, n = 4) => Number(v).toFixed(n), table: () => node(),
    control(en, kr, opts) { const input = { ...node(), value: String(opts.value), checked: Boolean(opts.value), opts }; controls.push(input); return input; },
    onChange(fn) { ctx.render = fn; fn(); },
    plot(spec) { for (const s of spec.series || []) for (const [x, y] of s.points) { assert.ok(Number.isFinite(x) && Number.isFinite(y)); assert.ok(x >= spec.x[0] - 1e-8 && x <= spec.x[1] + 1e-8, `x outside ${spec.title}: ${x}`); assert.ok(y >= spec.y[0] - 1e-8 && y <= spec.y[1] + 1e-8, `y outside ${spec.title}: ${y}`); } return node(); }
  }; return { ctx, controls };
}
{
  const { ctx, controls } = context(false, '');
  let lines = [], side;
  const metrics = [];
  ctx.metric = () => { const item = node(); metrics.push(item); return item; };
  ctx.svg = (tag, attrs) => {
    if (tag === 'line') lines.push(attrs.x1);
    if (tag === 'rect' && attrs.stroke) side = attrs.width;
    return node();
  };
  factories['rsna-geometry'](ctx);
  const [crop, , count, depth] = controls;
  const original = lines;
  for (const width of [80, 130, 200]) {
    crop.value = width; lines = []; ctx.render();
    near(side, .8 * width);
    assert.deepEqual(lines, original);
  }
  for (const n of [4, 16, 40]) for (const mm of [40, 90, 120]) {
    count.value = n; depth.value = mm; lines = []; ctx.render();
    assert.equal(lines.length, n);
    near(lines[1] - lines[0], 2 * mm / n);
    near((lines[0] + lines[n - 1]) / 2, 460);
    assert.equal(metrics[1].textContent, (mm / n).toFixed(2) + ' mm');
    near(side, 160);
  }
}
{
  const { ctx } = context(false, '');
  let table;
  ctx.table = (headers, rows) => { table = rows; return node(); };
  factories['rsna-reference-objective'](ctx);
  assert.deepEqual(table[2], ['GPT', '0.8835', '0.8788', '-0.0046']);
}
for (const preset of ['', 'nested']) {
  const { ctx, controls } = context(false, preset);
  const metrics = [];
  ctx.metric = () => { const item = node(); metrics.push(item); return item; };
  factories['rsna-ensemble'](ctx);
  assert.equal(controls[0].value, preset === 'nested' ? 'logit' : 'prob');
  assert.deepEqual(controls[0].opts.options.map(o => o.value), preset === 'nested'
    ? ['prob', 'rank', 'logit', 'nested', 'mixed'] : ['prob', 'rank', 'logit']);
  for (const [weight, wins] of [[.5, [8, 7, 9]], [1, [7, 9, 8]]]) {
    controls[1].value = weight;
    ['prob', 'rank', 'logit'].forEach((method, i) => {
      controls[0].value = method; ctx.render();
      assert.equal(metrics[0].textContent, (wins[i] / 9).toFixed(3));
    });
  }
}
const rows = parseCSV(fs.readFileSync(path.join(__dirname, '../assets/img/posts/rsna-knee-series/part5-submission-history.csv'), 'utf8'));
assert.equal(rows.length, 154); assert.equal(lab.historyRows(rows, false, false).length, 153);
assert.equal(lab.historyRows(rows, false, true).length, 154);
assert.equal(lab.historyRows(rows, true, false).length, 60);
assert.equal(lab.historyRows(rows, true, true).length, 60);
assert.ok(lab.historyRows(rows, true, false).every(r => r.date_utc >= '2026-10-08'));
(async () => {
  {
    const { ctx, controls } = context(false, '');
    let plot;
    ctx.fetchCSV = async () => rows;
    ctx.plot = spec => { plot = spec; return node(); };
    await factories['rsna-history'](ctx);
    assert.equal(plot.yLabel, 'AUC');
    controls[2].value = 'public'; ctx.render();
    assert.equal(plot.xLabel, 'Public AUC');
    assert.equal(plot.yLabel, 'Private AUC');
    assert.equal(plot.markers.length, 60);
  }
  let renders = 0;
  for (const [id, factory] of Object.entries(factories)) for (const ko of [false, true]) {
    const { ctx, controls } = context(ko, id === 'rsna-window-loss' ? 'windows' : '');
    ctx.fetchCSV = async () => rows;
    await factory(ctx); renders++;
    for (const input of controls) {
      const original = input.value, checked = input.checked;
      const values = input.opts.type === 'select' ? input.opts.options.map(x => x.value) : input.opts.type === 'checkbox' ? [false, true] : [input.opts.min, input.opts.max];
      for (const v of values) { if (input.opts.type === 'checkbox') input.checked = v; else input.value = String(v); ctx.render(); renders++; }
      input.value = original; input.checked = checked;
    }
  }
  console.log(`RSNA numerical invariants and ${renders} bilingual factory/control renders passed (9 factories; 154 history rows).`);
})().catch(error => { console.error(error); process.exitCode = 1; });
