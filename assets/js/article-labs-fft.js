/* Complex values are [real, imaginary]. The forward DFT is unnormalized. */
(function () {
  'use strict';
  const N = 32, tau = 2 * Math.PI;
  const range = n => Array.from({ length: n }, (_, i) => i);
  const polar = (r, angle) => [r * Math.cos(angle), r * Math.sin(angle)];
  const length = z => Math.hypot(...z);
  const limits = {
    record: { f: [0, 29, .25, 7], a: [0, 1, .05, .5], phase: [-180, 180, 15, 0] },
    wheel: { k: [0, 31, 1, 3], m: [1, 32, 1, 32] },
    reuse: { k: [0, 3, 1, 1], n: [0, 7, 1, 1], delta: [-3, 3, 1, 0] },
    butterfly: { k: [0, 3, 1, 1], odd: [0, 3, .25, 2] }
  };

  function valid(name, state) {
    return !!state && typeof state === 'object' && !Array.isArray(state)
      && Object.keys(state).length === Object.keys(limits[name]).length
      && Object.entries(limits[name]).every(([key, [min, max, step]]) => {
        const x = state[key], pos = (x - min) / step;
        return Number.isFinite(x) && x >= min && x <= max && Math.abs(pos - Math.round(pos)) < 1e-10;
      });
  }

  function waveform(t, { f, a, phase }) {
    return Math.cos(tau * 3 * t) + a * Math.cos(tau * (f * t + phase / 360));
  }

  // Include the origin: path[m] is the sum after m steps.
  function partials(samples, k) {
    const path = [[0, 0]];
    samples.forEach((x, n) => {
      const [dx, dy] = polar(x, -tau * k * n / samples.length);
      path.push([path[n][0] + dx, path[n][1] + dy]);
    });
    return path;
  }

  function record(s) {
    if (!valid('record', s)) throw new RangeError('Invalid signal');
    const samples = range(N).map(n => waveform(n / N, s));
    const amplitudes = range(N / 2 + 1).map(k => {
      const factor = (k === 0 || k === N / 2) ? 1 : 2;
      return length(partials(samples, k)[N]) * factor / N;
    });
    return { samples, amplitudes };
  }

  const original = record({ f: 7, a: .5, phase: 0 }).samples;
  function wheel(s) {
    if (!valid('wheel', s)) throw new RangeError('Invalid bin or count');
    const path = partials(original, s.k).slice(0, s.m + 1);
    return { path, sum: path[s.m] };
  }

  function butterfly(s) {
    if (!valid('butterfly', s)) throw new RangeError('Invalid butterfly');
    const [x, y] = polar(s.odd, -tau * s.k / 8);
    return { product: [x, y], plus: [1 + x, y], minus: [1 - x, -y] };
  }

  // Calculate only one row of phases. Both outputs use the same two partial
  // sums. The signs for the second row follow from W_8^(4n) = (-1)^n.
  const add = ([a,b], [c,d]) => [a + c, b + d];
  const scale = (x, [a,b]) => [x * a, x * b];
  function reuse(s) {
    if (!valid('reuse', s)) throw new RangeError('Invalid bin, sample index or change');
    const samples = [1, 2, 3, 0, 0, 0, 0, 0];
    samples[s.n] += s.delta;
    const phases = range(8).map(n => polar(1, -tau * s.k * n / 8));
    const other = phases.map((v, n) => scale(n % 2 ? -1 : 1, v));
    const sums = [[0, 0], [0, 0]];
    samples.forEach((x, n) => { sums[n % 2] = add(sums[n % 2], scale(x, phases[n])); });
    const [even, q] = sums;
    const outputs = [add(even, q), add(even, scale(-1, q))];
    const changes = [phases, other].map(row => scale(s.delta, row[s.n]));
    return { samples, rows: [phases, other], even, q, outputs, changes };
  }

  if (typeof module === 'object' && module.exports) module.exports = { valid, waveform, partials, record, wheel, butterfly, reuse };
  if (typeof window === 'undefined') return;

  const labs = window.ArticleLabs;
  const blue = 'var(--al-blue)', gold = 'var(--al-gold)', gray = 'var(--al-muted)';
  const rounded = n => Number(n.toFixed(3));
  const number = n => String(rounded(n)).replace('-', '−');
  const complex = ([re, im]) => !rounded(im) ? number(re)
    : !rounded(re) ? number(im) + 'i' : number(re) + (im > 0 ? ' + ' : ' − ') + number(Math.abs(im)) + 'i';

  function setup(ctx, name, labels, presets, render) {
    ctx.root.classList.add('fft-lab');
    const keys = Object.keys(limits[name]);
    const controls = keys.map((key, i) => {
      const [min, max, step, value] = limits[name][key];
      return ctx.control(...labels[i], { min, max, step, value });
    });
    const read = () => Object.fromEntries(keys.map((key, i) => [key, Number(controls[i].value)]));
    const buttons = presets.map(value => {
      const label = name === 'record' ? value + ' Hz' : 'k = ' + value;
      return ctx.button(label, label, () => {
        controls[0].value = String(value);
        controls[0].dispatchEvent(new Event('input', { bubbles: true }));
      });
    });
    const update = () => {
      const state = read();
      buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(state[keys[0]] === presets[i])));
      render(state);
    };
    ctx.onChange(update);
    ctx.stateLink('fft-' + name, {
      read,
      write(state) {
        if (!valid(name, state)) return false;
        controls.forEach((field, i) => { field.value = String(state[keys[i]]); });
        update();
      }
    });
  }

  function key(ctx, items) {
    return ctx.el('div', { class: 'fft-key' }, items.map(([symbol, color, label]) =>
      ctx.el('span', {}, [ctx.el('b', { style: 'color:' + color, 'aria-hidden': 'true' }, symbol), ' ' + label])));
  }

  // A common coordinate frame keeps the physical scales fixed as controls move.
  function axes(ctx, title, domain, xticks, yticks, equal = false) {
    const [x0, x1, y0, y1] = domain;
    const left = 36, top = 12, width = 340;
    const height = equal ? width * (y1 - y0) / (x1 - x0) : 116;
    const X = x => left + width * (x - x0) / (x1 - x0);
    const Y = y => top + height * (y1 - y) / (y1 - y0);
    const canvas = ctx.svg('svg', { class: 'fft-canvas', role: 'img', 'aria-label': title, viewBox: '0 0 392 ' + (height + 40) });
    function add(tag, attrs, label) {
      const item = ctx.svg(tag, attrs, label);
      canvas.append(item);
      return item;
    }
    function line(a, b, stroke, width, attrs = {}) {
      add('line', { x1: X(a[0]), y1: Y(a[1]), x2: X(b[0]), y2: Y(b[1]), stroke, 'stroke-width': width, ...attrs });
    }
    for (const x of xticks) {
      line([x, y0], [x, y1], gray, 1, { opacity: x === 0 ? .65 : .16 });
      add('text', { x: X(x), y: Y(y0) + 19, 'text-anchor': 'middle' }, number(x));
    }
    for (const y of yticks) {
      line([x0, y], [x1, y], gray, 1, { opacity: y === 0 ? .65 : .2 });
      add('text', { x: left - 7, y: Y(y) + 5, 'text-anchor': 'end' }, number(y));
    }
    const dot = ([x, y], fill, r, attrs = {}) => add('circle', { cx: X(x), cy: Y(y), fill, r, ...attrs });
    function arrow(a, b, color, w) {
      const dx = X(b[0]) - X(a[0]), dy = Y(b[1]) - Y(a[1]);
      const d = Math.hypot(dx, dy);
      if (d < .05) return;
      const size = Math.min(3 * w, d * .54);
      const u = dx * size / d, v = dy * size / d;
      line(a, b, color, w);
      add('path', { d: 'M' + X(b[0]) + ' ' + Y(b[1]) + 'l' + (-u + v / 2) + ' ' + (-v - u / 2)
        + 'l' + -v + ' ' + u + 'Z', fill: color });
    }
    return { canvas, X, Y, add, line, dot, arrow };
  }

  labs.register('fft-record', ctx => {
    const { el, text } = ctx;
    const bin3 = ctx.metric('3 Hz amplitude', '3 Hz 진폭');
    const bin7 = ctx.metric('7 Hz amplitude', '7 Hz 진폭');
    setup(ctx, 'record', [
      ['Frequency f (Hz)', '주파수 f (Hz)'], ['Amplitude a', '진폭 a'], ['Phase φ (°)', '위상 φ (°)']
    ], [7, 7.5, 25], s => {
      const { samples, amplitudes } = record(s);
      bin3.textContent = number(amplitudes[3]);
      bin7.textContent = number(amplitudes[7]);
      const wave = axes(ctx, text('Input and samples, time in seconds', '원래 파형과 sample, 시간 단위는 초'),
        [0, 1, -2, 2], [0, .25, .5, .75, 1], [-2, 0, 2]);
      const curve = range(641).map(i => wave.X(i / 640) + ',' + wave.Y(waveform(i / 640, s)));
      wave.add('polyline', { points: curve.join(' '), stroke: gray, fill: 'none', 'stroke-width': 1.5 });
      samples.forEach((x, n) => wave.dot([n / N, x], blue, 3.6).append(ctx.svg('title', {}, 'x[' + n + '] = ' + number(x))));

      const spectrum = axes(ctx, text('One-sided amplitude spectrum', '한쪽 주파수만 표시한 진폭 스펙트럼'),
        [-.5, 16.5, 0, 2], [0, 3, 7, 10, 13, 16], [0, 1, 2]);
      amplitudes.forEach((y, k) => {
        const bar = spectrum.add('rect', { x: spectrum.X(k) - 6, y: spectrum.Y(y), width: 12,
          height: spectrum.Y(0) - spectrum.Y(y), fill: gold });
        bar.append(ctx.svg('title', {}, k + ' Hz: ' + number(y)));
      });
      ctx.view.replaceChildren(
        key(ctx, [['━', gray, text('Input', '원래 파형')], ['●', blue, text('Samples', 'Sample')]]),
        wave.canvas, el('div', { class: 'fft-axis' }, text('Time (s)', '시간 (s)')),
        key(ctx, [['▮', gold, text('One-sided amplitude', '진폭 (one-sided)')]]),
        spectrum.canvas, el('div', { class: 'fft-axis' }, text('Frequency (Hz)', '주파수 (Hz)'))
      );
      const folded = s.f > 16 ? 32 - s.f : s.f;
      let note;
      if (!s.a) {
        note = text('Only the 3 Hz wave remains. Raise a to bring back the second wave.',
          '3 Hz 파형만 남았습니다. a를 올리면 두 번째 파형도 다시 보입니다.');
      } else if (s.f > 16) {
        note = text('The dots also fit a ' + folded + ' Hz cosine with phase ' + number(-s.phase) + '°. The spectrum cannot distinguish the two inputs.',
          '두 번째 파형의 주파수를 ' + folded + ' Hz로, 위상을 ' + number(-s.phase) + '°로 바꿔도 점의 위치는 같습니다. 이 값만으로는 두 입력을 구분할 수 없습니다.');
      } else if (s.f === 3) {
        note = text('Both waves have the same frequency. At a = 1 and φ = 180°, the two cancel.',
          '두 파형의 주파수가 같습니다. a = 1, φ = 180°로 맞추면 두 파형이 서로 상쇄됩니다.');
      } else if (s.f === 0 || s.f === 16) {
        note = text('At this frequency the samples see only a cos(φ) from the second wave, with alternating signs at 16 Hz.',
          '두 번째 파형에서 얻는 값은 0 Hz일 때 a cos(φ)로 일정하고, 16 Hz일 때는 부호가 번갈아 바뀝니다.');
      } else if (!Number.isInteger(s.f)) {
        note = text('The second wave falls between bins. Its contribution spreads across several bars.',
          '두 번째 파형의 주파수가 두 bin 사이에 있습니다. 막대가 여러 개 생기는 이유입니다.');
      } else {
        note = text('Change φ. The dots move, but the two bar heights stay the same.',
          'φ를 바꿔 보세요. 점의 위치는 달라져도 두 막대의 높이는 그대로입니다.');
      }
      ctx.status.textContent = note;
    });
  });

  labs.register('fft-wheel', ctx => {
    const { el, text } = ctx;
    const value = ctx.metric('Sum Sₘ', '합 Sₘ');
    const magnitude = ctx.metric('Magnitude |Sₘ|', '크기 |Sₘ|');
    setup(ctx, 'wheel', [
      ['Bin k', 'Bin k'], ['Terms m', '항의 개수 m']
    ], [3, 5, 7], s => {
      const { path, sum } = wheel(s);
      value.textContent = complex(sum);
      magnitude.textContent = number(length(sum));
      const plane = axes(ctx, text('Sum in the complex plane', '복소평면에서 더한 결과'),
        [-4, 17, -6, 6], [-4, 0, 4, 8, 12, 16], [-6, -3, 0, 3, 6], true);
      plane.line([0, 0], sum, gold, 4.5, { opacity: .74 });
      path.slice(1).forEach((z, i) => plane.arrow(path[i], z, blue, 1.75));
      plane.dot([0, 0], 'none', 4.5, { stroke: gray, 'stroke-width': 1.5 });
      plane.dot(sum, gold, 3.5);
      const trace = axes(ctx, text('Magnitude after each addition', '한 항씩 더할 때마다 계산한 합의 크기'),
        [0, 32, 0, 16], [0, 8, 16, 24, 32], [0, 8, 16]);
      path.slice(1).forEach((z, i) => trace.line([i, length(path[i])], [i + 1, length(z)], blue, 2));
      trace.dot([s.m, length(sum)], gold, 4);
      ctx.view.replaceChildren(
        key(ctx, [['↗', blue, text('Terms', '각 항')], ['●', gold, text('Sum', '합')]]),
        plane.canvas, el('div', { class: 'fft-axis' }, text('Real →   ·   Imaginary ↑', '실수부 →   ·   허수부 ↑')),
        key(ctx, [['━', blue, '|Sₘ|']]), trace.canvas,
        el('div', { class: 'fft-axis' }, text('Number of terms', '더한 항의 개수'))
      );
      const result = 'X[' + s.k + '] = ' + complex(sum);
      ctx.status.textContent = s.m < N
        ? text('Terms n = 0 through ' + (s.m - 1) + ' are included. Continue to m = 32 to get X[' + s.k + '].',
          'n = 0부터 ' + (s.m - 1) + '까지 더한 값입니다. m = 32까지 더하면 X[' + s.k + ']가 됩니다.')
        : result + (rounded(length(sum)) === 0
          ? text('. The path returns to the origin.', '. 마지막 점이 원점으로 돌아옵니다.')
          : text('. Try k = 5 to see what cancels.', '. k = 5일 때의 합과 비교해 보세요.'));
    });
  });

  // Unit weights are independent of the amplitudes, including samples at zero.
  function weights(ctx, s, model) {
    const { svg, text } = ctx;
    const rows = [s.k, s.k + 4];
    const title = text('Unit weights for bins ', '단위 화살표를 비교할 bin: ') + rows.join(', ') + '. '
      + text('For even n they agree; for odd n they point in opposite directions.',
        'n이 짝수면 방향이 같고 홀수면 반대입니다.');
    const grid = svg('svg', { class: 'fft-canvas fft-phases', viewBox: '0 0 376 146', role: 'img', 'aria-label': title });
    const label = (x, y, msg, color = 'currentColor', strong = false) => grid.append(svg('text',
      { x, y, 'text-anchor': 'middle', fill: color, 'font-weight': strong ? 700 : 450 }, msg));
    label(21, 19, 'n');
    label(21, 44, 'x[n]');
    label(21, 81, 'k=' + s.k, blue, true);
    label(21, 124, 'k=' + (s.k + 4), gold, true);
    for (const n of range(8)) {
      const cx = 65 + 41 * n;
      const selected = s.n === n;
      if (selected) grid.append(svg('rect', { x: cx - 19, y: 1, width: 38, height: 143,
        rx: 5, fill: 'var(--fft-wash)', stroke: 'currentColor', 'stroke-width': 1.6 }));
      label(cx, 19, n, gray, selected);
      label(cx, 44, number(model.samples[n]), 'currentColor', selected);
      model.rows.forEach((row, index) => {
        const y = index ? 118 : 75;
        const color = index ? gold : blue;
        const [re, im] = row[n];
        const dir = -Math.atan2(im, re) * 180 / Math.PI;
        grid.append(svg('circle', { cx, cy: y, r: 16, fill: 'none', stroke: gray, opacity: .42 }));
        grid.append(svg('circle', { cx, cy: y, r: 2, fill: color }));
        grid.append(svg('path', { d: 'M0 0H15M9 -4.5L15 0L9 4.5',
          transform: 'translate(' + cx + ' ' + y + ') rotate(' + dir + ')',
          fill: 'none', stroke: color, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'stroke-width': 2.6 }));
      });
    }
    return grid;
  }

  function displacement(ctx, k, end, change, color) {
    const { svg } = ctx;
    const start = add(end, scale(-1, change));
    const title = 'X[' + k + ']: ' + complex(start) + ' → ' + complex(end);
    const chart = svg('svg', { class: 'fft-vector', viewBox: '0 0 180 148', role: 'img', 'aria-label': title });
    const x = z => 90 + 7 * z[0], y = z => 74 - 7 * z[1];
    chart.append(svg('path', { d: 'M20 74H160M90 144V4', stroke: gray, opacity: .5, fill: 'none' }));
    chart.append(svg('text', { x: 149, y: 60, fill: gray }, 'Re'));
    chart.append(svg('text', { x: 61, y: 16, fill: gray }, 'Im'));
    chart.append(svg('line', { x1: 90, y1: 74, x2: x(end), y2: y(end),
      stroke: color, 'stroke-width': 2.6, opacity: .78 }));
    chart.append(svg('circle', { cx: x(start), cy: y(start), r: length(change) ? 4.5 : 7,
      stroke: gray, fill: 'none', 'stroke-width': 1.8 }));
    if (length(change)) {
      chart.append(svg('line', { x1: x(start), y1: y(start), x2: x(end), y2: y(end),
        stroke: 'currentColor', 'stroke-width': 1.7, 'stroke-dasharray': '3 2' }));
    }
    chart.append(svg('circle', { cx: x(end), cy: y(end), r: 4.5, fill: color }));
    return chart;
  }

  labs.register('fft-reuse', ctx => {
    const { el, text } = ctx;
    const even = ctx.metric('Even n · E', '짝수 n · E');
    const odd = ctx.metric('Odd n · Q', '홀수 n · Q');
    setup(ctx, 'reuse', [
      ['Bin k', 'Bin k'], ['Sample n', '위치 n'], ['Change Δx', '변화량 Δx']
    ], [], s => {
      const model = reuse(s);
      even.textContent = complex(model.even);
      odd.textContent = complex(model.q);
      const outputs = model.outputs.map((z, i) => {
        const k = s.k + i * 4;
        const color = i ? gold : blue;
        return el('div', { class: 'fft-answer' }, [
          el('div', {}, 'X[' + k + '] = E ' + (i ? '−' : '+') + ' Q'),
          el('strong', { style: 'color:' + color }, complex(z)),
          displacement(ctx, k, z, model.changes[i], color),
          el('div', {}, 'ΔX = ' + complex(model.changes[i]))
        ]);
      });
      ctx.view.replaceChildren(
        el('div', { class: 'fft-axis' }, text('Unit arrows before multiplying by x[n]', 'x[n]을 곱하기 전의 방향')),
        weights(ctx, s, model),
        el('div', { class: 'fft-pair' }, outputs),
        key(ctx, [['○', gray, text('Original', '처음 값')], ['●', 'currentColor', text('Current', '현재 값')]])
      );
      const n = s.n;
      const before = model.samples[n] - s.delta;
      const prefix = 'x[' + n + ']: ' + number(before) + (s.delta ? ' → ' + number(model.samples[n]) : '') + '. ';
      const msg = n % 2
        ? text('For odd n the arrows point in opposite directions. Changing Δx affects only Q, so the points move in opposite directions.',
          'n이 홀수라 두 화살표의 방향이 반대입니다. Δx를 바꾸면 Q만 달라지므로 두 점도 서로 반대 방향으로 움직입니다.')
        : text('For even n the arrows agree. Changing Δx affects only E, so the points move the same distance in the same direction.',
          'n이 짝수라 두 화살표의 방향이 같습니다. Δx를 바꾸면 E만 달라지므로 두 점이 같은 방향으로 같은 거리만큼 움직입니다.');
      ctx.status.textContent = prefix + msg;
    });
  });

  labs.register('fft-butterfly', ctx => {
    const { text, el } = ctx;
    const product = ctx.metric('Q = W₈ᵏ O', 'Q = W₈ᵏ O');
    const plus = ctx.metric('X[k] = E + Q', 'X[k] = E + Q');
    const minus = ctx.metric('X[k+4] = E − Q', 'X[k+4] = E − Q');
    setup(ctx, 'butterfly', [
      ['Bin k', 'Bin k'], ['x[1] = O', 'x[1] = O']
    ], [], s => {
      const model = butterfly(s);
      const midpoint = [1, 0];
      product.textContent = complex(model.product);
      plus.textContent = complex(model.plus);
      minus.textContent = complex(model.minus);
      const plane = axes(ctx, text('Two outputs centered on E = 1', '두 결과의 중점은 E = 1'),
        [-2.5, 4.5, -3.4, 3.4], [-2, -1, 0, 1, 2, 3, 4], [-3, -2, -1, 0, 1, 2, 3], true);
      const radius = plane.X(1 + s.odd) - plane.X(1);
      plane.dot(midpoint, 'none', radius, { stroke: gray, 'stroke-dasharray': '4 4', 'stroke-width': 1.5 });
      if (s.k && s.odd) {
        // From the unrotated O (positive real direction) to Q, clockwise.
        const arc = radius * .7;
        const angle = Math.PI * s.k / 4;
        const cx = plane.X(1), cy = plane.Y(0);
        const x = cx + arc * Math.cos(angle), y = cy + arc * Math.sin(angle);
        plane.add('path', { d: 'M' + (cx + arc) + ',' + cy + ' A' + arc + ',' + arc + ' 0 0 1 ' + x + ',' + y,
          stroke: blue, 'stroke-width': 1.7, fill: 'none', opacity: .9 });
        const size = Math.min(1, arc / 32);
        plane.add('path', { d: 'M-9 -4L0 0L-9 4Z', transform: 'translate(' + x + ' ' + y + ') rotate(' +
          (90 + s.k * 45) + ') scale(' + size + ')', fill: blue });
      }
      plane.arrow(midpoint, model.plus, blue, 3.5);
      plane.arrow(midpoint, model.minus, gold, 3.5);
      plane.dot(model.plus, 'none', s.odd ? 6.5 : 9, { stroke: blue, 'stroke-width': 2 });
      plane.dot(model.minus, gold, s.odd ? 4.5 : 6);
      plane.dot(midpoint, 'currentColor', 3.5);
      ctx.view.replaceChildren(
        key(ctx, [
          ['•', 'currentColor', 'E = 1'],
          ['○', blue, 'X[' + s.k + '] = E + Q'],
          ['●', gold, 'X[' + (s.k + 4) + '] = E − Q']
        ]), plane.canvas,
        el('div', { class: 'fft-axis' }, text('Real →   ·   Imaginary ↑', '실수부 →   ·   허수부 ↑'))
      );
      ctx.status.textContent = !s.odd
        ? text('O = 0, so both outputs equal 1 for every k.', 'O = 0이면 k에 관계없이 두 값이 모두 1입니다.')
        : text('Rotation: ' + number(-45 * s.k) + '°. Each output is ' + s.odd + ' units from E. Their sum stays at 2.',
          '회전 각도는 ' + number(-45 * s.k) + '°입니다. 두 점은 E에서 각각 ' + s.odd + '만큼 떨어져 있고 두 값의 합은 항상 2입니다.');
    });
  });
})();
