'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const g = require('../assets/js/article-labs-galois.js');
let checks = 0;
const check = value => { assert(value); checks++; };
for (let n = 1; n <= 5; n++) {
  const all = g.permutations(n), e = g.identity(n);
  for (const p of all) { assert.deepEqual(g.compose(p, g.inverse(p)), e); checks++; assert.deepEqual(g.compose(g.inverse(p), p), e); checks++; }
}
for (const [name, orders] of Object.entries({ C5: [5, 1], S3: [6, 3, 1], S4: [24, 12, 4, 1], A5: [60, 60], S5: [120, 60, 60] })) { assert.deepEqual(g.namedGroup(name).map(h => h.length), orders); checks++; }
for (let a = -9; a <= 9; a++) for (let b = -9; b <= 9; b++) {
  const u = g.pair(a, b), inverse = g.inversePair(u);
  assert.deepEqual(g.conjugatePair(g.conjugatePair(u)), u); checks++;
  if (a || b) { const x = inverse[0][0] / inverse[0][1], y = inverse[1][0] / inverse[1][1]; check(Math.abs(a * x + 2 * b * y - 1) < 1e-10); check(Math.abs(a * y + b * x) < 1e-10); } else check(inverse === null);
  for (const v of [[0, 0], [1, -1], [2, 3]]) { assert.deepEqual(g.conjugatePair(g.mulPair(u, v)), g.mulPair(g.conjugatePair(u), g.conjugatePair(v))); checks++; }
}
const rootPermutations = g.permutations(4), allowed = rootPermutations.filter(p => g.rootPermutationChecks(p).valid);
assert.equal(allowed.length, 4); checks++;
assert(!g.rootPermutationChecks([2, 3, 0, 1]).valid); checks++;
assert(g.rootPermutationChecks([1, 0, 3, 2]).valid); checks++;
const subgroups = new Set();
assert.deepEqual(g.CUBIC.map(([, p]) => p.join('')).sort(), g.permutations(3).map(p => p.join('')).sort());
for (const [level, count] of [6, 3, 1].entries()) {
  const valid = g.CUBIC.filter(([, p]) => g.cubicCheck(p, level).allowed);
  check(valid.length === count);
  for (const [, p] of g.CUBIC) {
    const result = g.cubicCheck(p, level);
    check(result.exponent === (g.parity(p) ? 2 : 1));
    check(result.allowed === (level === 0 || (level === 1 ? !g.parity(p) : p.join('') === '012')));
  }
}
for (let mask = 0; mask < 8; mask++) {
  const h = g.v4Closure([1, 2, 3].filter((_, i) => mask & 1 << i)); subgroups.add(h.join(','));
  check(h.length * g.fixedBasis(h).length === 4);
  for (const a of h) for (const b of h) check(h.includes(a ^ b));
}
check(subgroups.size === 5);
assert.deepEqual(g.fixedBasis([0, 1]), [0, 2]); checks++;
assert.deepEqual(g.fixedBasis([0, 2]), [0, 1]); checks++;
assert.deepEqual(g.fixedBasis([0, 3]), [0, 3]); checks++;
// The subgroup in quiz 4 includes every map fixing √3, not just the identity.
const fixesSqrt3 = [0, 1, 2, 3].filter(map => g.fixedBasis([map]).includes(2));
assert.deepEqual(fixesSqrt3, [0, 1]); checks++;
assert.deepEqual(g.QUIZ[3].options[g.QUIZ[3].answer], ['{e, σ}', '{e, σ}']); checks++;
// Fixing ω gives S₃′ for this cubic, whereas fixing α first does not.
const cubicMaps = g.CUBIC.map(([, permutation]) => permutation);
assert.deepEqual(g.derivedSubgroup(cubicMaps), cubicMaps.filter(p => g.cubicCheck(p, 1).allowed)); checks++;
assert.deepEqual(g.CUBIC.filter(([, p]) => p[0] === 0).map(([name]) => name), ['e', '(23)']); checks++;
// A common binary denominator suffices for every midpoint up to step 40.
// Evaluate both polynomials in integers to audit the displayed signs independently.
function scaledValue(name, x) {
  const d = 2n ** 41n, n = BigInt(x * Number(d));
  return name === 'obstruction' ? n ** 5n - 5n * n * d ** 4n + d ** 5n : n ** 5n - 2n * d ** 5n;
}
for (const [name, model] of Object.entries(g.QUINTICS)) for (let i = 0; i < model.brackets.length; i++) {
  let previous = Infinity;
  for (let steps = 0; steps <= 40; steps++) {
    const result = g.bisection(name, i, steps);
    check(result.width === 2 / 2 ** steps);
    check(scaledValue(name, result.lo) * scaledValue(name, result.hi) < 0n);
    for (const x of [result.lo, result.middle, result.hi]) {
      check(BigInt(Math.sign(model.f(x))) * scaledValue(name, x) > 0n);
    }
    check(result.width <= previous); check(model.f(result.lo) * model.f(result.hi) <= 0); previous = result.width;
    const endpoints = g.formatBisectionBracket(result.lo, result.hi).slice(1, -1).split(', ');
    check(Number(endpoints[0]) === result.lo); check(Number(endpoints[1]) === result.hi);
    check(result.lo === result.hi || endpoints[0] !== endpoints[1]);
  }
  const result = g.bisection(name, i, 40); check(Math.abs(result.residual) < 1e-9); check(result.width < 2e-12);
}
for (const bad of [['unknown', 0, 1], ['obstruction', -1, 0], ['radical', 1, 1], ['radical', 0, 41]]) { assert.throws(() => g.bisection(...bad)); checks++; }
assert.equal(g.QUIZ.length, 5); checks++;
for (const q of g.QUIZ) { check(q.options.length === 3 && q.optionReasons.length === 3); check(q.diagram.length >= 3); }
// Focused factory-state tests: invalid payloads must not partially mutate fields.
// Browser geometry and native validation remain separate real-browser checks.
class Element {
  constructor(tag = 'div', attrs = {}, children = []) { this.tagName = tag.toUpperCase(); Object.assign(this, attrs); this.children = [children].flat(Infinity).filter(x => x !== null); this.classList = { add() {} }; this.checked = false; this.value = ''; this.listeners = {}; }
  append(...children) { this.children.push(...children); }
  setAttribute(key, value) { this[key] = value; }
  replaceChildren(...children) { this.children = children; }
  addEventListener(type, callback) { (this.listeners[type] ||= []).push(callback); }
  click() { for (const callback of this.listeners.click || []) callback(); }
  get options() { return this.children.filter(x => x && x.tagName === 'OPTION'); }
}
const factories = new Map();
vm.runInNewContext(fs.readFileSync(require.resolve('../assets/js/article-labs-galois.js'), 'utf8'), { window: { ArticleLabs: { register: (id, factory) => factories.set(id, factory) } } });
let stateChecks = 0;
const visibleText = node => typeof node === 'string' ? node : [node.textContent || '', ...(node.children || []).map(visibleText)].join(' ');
function mount(id, factory, ko) {
  const fields = [], defaults = [], buttons = [], metrics = []; let state, render, reset = () => {};
  const el = (tag, attrs, children) => new Element(tag, attrs, children);
  const ctx = { root: new Element(), ui: new Element(), view: new Element(), status: new Element(), metrics: new Element(), ko,
    el, svg: el, text: (en, korean) => ko ? korean : en, metric: () => { const node = new Element('output'); metrics.push(node); return node; },
    plot: () => new Element(), button: (en, korean, callback) => { buttons.push(callback); return new Element('button'); },
    onChange: callback => { render = callback; render(); }, onReset: callback => { reset = callback; },
    stateLink: (name, provider) => { assert.equal(name, id); state = provider; },
    control: (_en, _ko, options) => {
      const field = new Element(options.type === 'select' ? 'select' : 'input', { type: options.type, min: options.min, max: options.max });
      field.value = String(options.value); field.checked = Boolean(options.value);
      if (options.options) field.children = options.options.map(o => Object.assign(new Element('option'), { value: o.value }));
      fields.push(field); defaults.push({ value: field.value, checked: field.checked }); return field;
    }
  };
  factory(ctx);
  return { fields, defaults, buttons, metrics, state, ctx, render: () => render(), reset: () => reset(),
    snapshot: () => JSON.stringify({ model: state.read(), view: visibleText(ctx.view), metrics: metrics.map(node => node.textContent), disabled: fields.map(node => Boolean(node.disabled)) }) };
}
for (const [id, factory] of factories) for (const ko of [false, true]) {
  const { fields, defaults, buttons, metrics, state, ctx, render, reset } = mount(id, factory, ko);
  const saved = JSON.parse(JSON.stringify(state.read())), baseline = JSON.stringify(saved);
  const reject = payload => { assert.equal(state.write(payload), false, id + ': invalid state accepted'); assert.equal(JSON.stringify(state.read()), baseline, id + ': invalid state partially changed fields'); stateChecks++; };
  reject({}); reject({ fields: [] }); reject({ ...saved, fields: [...saved.fields, 'extra'] });
  for (let i = 0; i < fields.length; i++) {
    const invalid = JSON.parse(baseline); invalid.fields[i] = fields[i].type === 'checkbox' ? 'true' : '__invalid__'; reject(invalid);
  }
  if (id === 'galois-quadratic') {
    assert.equal(state.write({ ...saved, fields: ['1', '2', '3', '4'] }), true); stateChecks++;
    const cards = ctx.view.children[0].children.map(card => card.children.map(item => visibleText(item).trim()));
    const outputs = Object.fromEntries(cards);
    assert.equal(outputs['σ(v)'], '3 − 4√2'); stateChecks++;
    assert.equal(outputs['σ(u × v)'], '19 − 10√2'); stateChecks++;
    assert.equal(outputs['σ(u) × σ(v)'], outputs['σ(u × v)']); stateChecks++;
    assert.equal(state.write(saved), true); stateChecks++;
    for (const bad of ['', ' ', '0x1', '0b1', '0o1', '+1', '1.', '1e', 'NaN', 'Infinity', '-10', '10', '0.5']) {
      const invalid = JSON.parse(baseline); invalid.fields[1] = bad; reject(invalid);
    }
    for (const valid of ['0', '-0', '01', '1.0', '.0', '1e0', '1E+0', '-9', '9']) {
      const payload = JSON.parse(baseline); payload.fields[1] = valid;
      assert.equal(state.write(payload), true); stateChecks++;
      assert.equal(state.write(saved), true); stateChecks++;
    }
    const zero = JSON.parse(baseline); zero.fields[0] = '0'; zero.fields[1] = '0';
    assert.equal(state.write(zero), true); stateChecks++;
    assert(visibleText(ctx.view).includes(ko ? '정의되지 않음 (u = 0)' : 'not defined (u = 0)')); stateChecks++;
    assert(!visibleText(ctx.view).includes('undefined')); stateChecks++;
    assert.equal(state.write(saved), true); stateChecks++;
  }
  if (id === 'galois-derived') {
    for (const bad of [-1, 99, .5, '1', null]) reject({ ...saved, step: bad });
    for (const [name, orders] of Object.entries({ C5:[5,1], S3:[6,3,1], S4:[24,12,4,1], A5:[60,60], S5:[120,60,60] })) {
      fields[0].value = name; render();
      for (const [step, order] of orders.entries()) {
        if (step) buttons[0]();
        const end = step === orders.length - 1;
        const answer = order === 1 ? ctx.text('Yes', '그렇다') : ctx.text('No', '아니다');
        check(metrics[0].textContent === String(order));
        check(metrics[1].textContent === (end ? answer : '?'));
        check(visibleText(ctx.view).includes(step ? orders[step - 1] + ' → ' + order : name));
      }
    }
    check(state.write(saved));
    check(metrics[1].textContent === '?');
  }
  if (id === 'galois-quintic') {
    for (const bad of [-1, 41, .5, '1', null]) reject({ ...saved, steps: bad });
    reject({ ...saved, fields: ['radical', '1'] });
    for (const [name, model] of Object.entries(g.QUINTICS)) for (let i = 0; i < model.brackets.length; i++) {
      for (const steps of [0, 1, 20, 40]) {
        check(state.write({ fields: [name, String(i)], steps }));
        const single = name === 'radical';
        check(fields[1].disabled === single);
        check(fields[1].options[0].textContent === (single ? ctx.text('Only real root', '유일한 실근') : ctx.text('Left real root', '왼쪽 실근')));
        const shapes = descendants(ctx.view);
        const detail = shapes.find(node => node.class === 'galois-detail');
        const line = detail.children.at(-1).d;
        check(line.startsWith('M0 ') && line.includes('L400 ') && !/NaN|Infinity/.test(line));
        const previous = g.bisection(name, i, Math.max(0, steps - 1));
        const left = model.f(previous.lo) * previous.residual < 0;
        if (steps) check(visibleText(ctx.view).includes(left ? 'f(a), f(m)' : 'f(m), f(b)'));
        const dot = shapes.find(node => node.class === 'galois-estimate');
        check(dot.style === 'left:' + (!steps ? 50 : left ? 25 : 75) + '%');
        if (steps) check(detail.children[0].x === (left ? 0 : 200));
      }
    }
    assert.equal(state.write({ ...saved, fields: ['radical', '0'] }), true); stateChecks++;
    assert(visibleText(ctx.view).includes(ko ? '실수가 아닌 복소수' : 'four roots are nonreal')); stateChecks++;
    assert.equal(state.write(saved), true); stateChecks++;
    for (let i = 0; i < 100; i++) buttons[1]();
    assert.equal(state.read().steps, 40); stateChecks++;
    const bracket = g.bisection('obstruction', 0, 40);
    assert(visibleText(ctx.view).includes(g.formatBisectionBracket(bracket.lo, bracket.hi))); stateChecks++;
    assert.equal(state.write(saved), true);
  }
  if (id === 'galois-quiz') {
    reject({ ...saved, answers: [3, null, null, null, null] });
    reject({ ...saved, hints: [true, true] });
    for (const [index, q] of g.QUIZ.entries()) {
      fields[0].value = String(index); render();
      check(visibleText(ctx.view).includes(ko ? q.promptKo : q.promptEn));
      if (index === 0) {
        check(q.diagram.at(-1) === '√(2 + √3)');
        check(q.diagram.every(expression => visibleText(ctx.view).includes(expression)));
      }
      if (index === 1) check(visibleText(ctx.view).includes('a + b√2') && visibleText(ctx.view).includes('a + 2b√2'));
      if (index === 2) check(!visibleText(ctx.view).includes('α²'));
      if (index === 3) check(visibleText(ctx.view).includes(ko ? '빠짐없이' : 'all the Q-automorphisms'));
      for (let option = 0; option < 3; option++) {
        descendants(ctx.view).filter(node => node.tagName === 'BUTTON')[option].click();
        check(visibleText(ctx.view).includes(q.optionReasons[option][Number(ko)]));
      }
    }
  }
  assert.equal(state.write(saved), true); assert.equal(JSON.stringify(state.read()), baseline); stateChecks++;
  fields.forEach((field, i) => Object.assign(field, defaults[i])); reset(); render();
  assert.equal(JSON.stringify(state.read()), baseline, id + ': Reset did not restore all defaults'); stateChecks++;
}
// The real checkpoint bridge invokes onChange after provider.write. Exercise
// progressed models on a fresh factory, then repeat that lifecycle render.
let lifecycleChecks = 0, progressedMounts = 0;
function descendants(node) { return (node.children || []).flatMap(child => child instanceof Element ? [child, ...descendants(child)] : []); }
for (const [id, factory] of factories) for (const ko of [false, true]) {
  const active = mount(id, factory, ko), { fields, buttons, render, ctx } = active;
  if (id === 'galois-quadratic') { ['-3', '2', '0', '-4'].forEach((value, i) => { fields[i].value = value; }); render(); }
  if (id === 'galois-permutations') buttons[2]();
  if (id === 'galois-cubic') {
    for (const [level, expected] of [6, 3, 1].entries()) {
      fields[0].value = String(level); render();
      const options = descendants(ctx.view).filter(node => node.tagName === 'BUTTON');
      check(options.length === 6 && options.filter(b => b['data-allowed'] === 'true').length === expected);
      options.forEach((button, i) => {
        button.click(); check(active.state.read().index === i);
        check(visibleText(ctx.view).includes(g.CUBIC[i][0]));
      });
    }
  }
  if (id === 'galois-correspondence') { fields.forEach((field, i) => { field.checked = i === 2; }); render(); }
  if (id === 'galois-derived') { fields[0].value = 'S4'; render(); buttons[0](); buttons[0](); }
  if (id === 'galois-quintic') { fields[1].value = '2'; render(); buttons[1](); buttons[0](); }
  if (id === 'galois-quiz') {
    fields[0].value = '1'; render(); descendants(ctx.view).filter(node => node.tagName === 'BUTTON')[0].click(); buttons[2]();
    buttons[1](); descendants(ctx.view).filter(node => node.tagName === 'BUTTON')[2].click();
  }
  const cases = [JSON.parse(JSON.stringify(active.state.read()))];
  if (id === 'galois-derived') { fields[0].value = 'S5'; render(); buttons[1](); cases.push(JSON.parse(JSON.stringify(active.state.read()))); }
  if (id === 'galois-quintic') { fields[0].value = 'radical'; render(); buttons[1](); buttons[1](); cases.push(JSON.parse(JSON.stringify(active.state.read()))); }
  for (const saved of cases) {
    assert.equal(active.state.write(saved), true); const expected = active.snapshot();
    const restored = mount(id, factory, ko); assert.equal(restored.state.write(saved), true); lifecycleChecks++;
    for (let repeat = 0; repeat < 3; repeat++) {
      restored.render(); assert.equal(restored.snapshot(), expected, id + ': checkpoint was lost on lifecycle render'); lifecycleChecks++;
    }
    const reject = payload => {
      assert.equal(restored.state.write(payload), false, id + ': invalid progressed state accepted');
      assert.equal(restored.snapshot(), expected, id + ': rejected state changed model or displayed results'); lifecycleChecks++;
    };
    reject({}); reject({ ...saved, fields: [...saved.fields, 'extra'] });
    for (let i = 0; i < fields.length; i++) for (const invalid of [null, {}, [], '__proto__', fields[i].type === 'checkbox' ? 'false' : false, 999]) {
      const bad = JSON.parse(JSON.stringify(saved)); bad.fields[i] = invalid; reject(bad);
    }
    if (id === 'galois-derived') for (const bad of [-1, 99, .5, '1', null]) reject({ ...saved, step: bad });
    if (id === 'galois-quintic') for (const bad of [-1, 41, .5, '1', null]) reject({ ...saved, steps: bad });
    if (id === 'galois-quiz') { reject({ ...saved, answers: [3, null, null, null, null] }); reject({ ...saved, hints: [true, 'true', false, false, false] }); }
    restored.fields.forEach((field, i) => Object.assign(field, restored.defaults[i])); restored.reset(); restored.render();
    assert.equal(restored.snapshot(), mount(id, factory, ko).snapshot(), id + ': progressed Reset differs from a fresh factory'); lifecycleChecks++; progressedMounts++;
  }
}
console.log(JSON.stringify({ status: 'passed', checks, stateChecks, lifecycleChecks, progressedMounts, rootPermutations: 24, validAutomorphisms: 4, intermediateFields: subgroups.size, derivedOrders: Object.fromEntries(['C5', 'S3', 'S4', 'A5', 'S5'].map(name => [name, g.namedGroup(name).map(h => h.length)])), quizzes: 5 }, null, 2));
