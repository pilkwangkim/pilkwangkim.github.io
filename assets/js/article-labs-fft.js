/* Complex values are [real, imaginary]. The forward DFT is unnormalized. */
(function () {
  'use strict';
  const N = 32, tau = 2 * Math.PI;
  const range = n => Array.from({ length: n }, (_, i) => i);
  const polar = (r, angle) => [r * Math.cos(angle), r * Math.sin(angle)];
  const length = z => Math.hypot(...z);
  const limits = {
    record: { f: [0, 29, .25, 7], a: [0, 1, .05, .5], phase: [-180, 180, 15, 0] },
    four: { phase: [-180, 180, 1, 0] },
    wheel: { k: [0, 31, 1, 5], m: [1, 32, 1, 1] },
    reuse: { k: [0, 3, 1, 1], n: [0, 7, 1, 1], delta: [-3, 3, 1, 2] },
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
    const folded = s.f > N / 2 ? N - s.f : s.f;
    const bins = [...new Set([3, Math.floor(folded), Math.ceil(folded)])];
    return { samples, amplitudes, folded, bins };
  }

  const cycle = (n, phase) => Math.cos(tau * (n / 4 + phase / 360));
  function four(s) {
    if (!valid('four', s)) throw new RangeError('Invalid starting angle');
    const samples = range(4).map(n => cycle(n, s.phase));
    const arrow = [samples[0] - samples[2], samples[3] - samples[1]];
    return { samples, arrow, radius: length(arrow) };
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

  const rounded = n => Number(n.toFixed(3));
  const number = n => String(rounded(n)).replace('-', '−');
  // A shortcut changes only the variable on its label. The cancellation
  // example is a separate action because it sets all three signal parameters.
  const shortcuts = {
    record: [7, 7.5, 9, 16, 25, 29].map(f => [f + ' Hz', { f }]),
    four: [0, -90, 45].map(phase => [number(phase) + '°', { phase }]),
    wheel: [3, 5, 7].map(k => ['k = ' + k, { k }]),
    reuse: [1, 2].map(n => ['n = ' + n, { n }])
  };
  const cancellation = { f: 29, a: 1, phase: 180 };

  if (typeof module === 'object' && module.exports) module.exports = { valid, waveform, partials, record, four, wheel, butterfly, reuse, shortcuts, cancellation };
  if (typeof window === 'undefined') return;

  const labs = window.ArticleLabs;
  const blue = 'var(--al-blue)', gold = 'var(--al-gold)', gray = 'var(--al-muted)';
  const complex = ([re, im]) => !rounded(im) ? number(re)
    : !rounded(re) ? number(im) + 'i' : number(re) + (im > 0 ? ' + ' : ' − ') + number(Math.abs(im)) + 'i';

  function setup(ctx, name, labels, render, install) {
    ctx.root.classList.add('fft-lab');
    const keys = Object.keys(limits[name]);
    const controls = keys.map((key, i) => {
      const [min, max, step, value] = limits[name][key];
      return ctx.control(...labels[i], { min, max, step, value });
    });
    const read = () => Object.fromEntries(keys.map((key, i) => [key, Number(controls[i].value)]));
    const set = state => {
      controls.forEach((field,i) => {
        if (state[keys[i]] !== undefined) field.value = String(state[keys[i]]);
      });
      controls[0].dispatchEvent(new Event('input', { bubbles: true }));
    };
    const buttons = (shortcuts[name] || []).map(([label, state]) =>
      ({ button: ctx.button(label, label, () => set(state)), state }));
    if (name === 'record') {
      const settings = '29\u00a0Hz, a\u00a0=\u00a01, φ\u00a0=\u00a0180°';
      const button = ctx.button('Cancellation: ' + settings, '상쇄 예제: ' + settings, () => set(cancellation));
      button.classList.add('fft-example');
      buttons.push({ button, state: cancellation });
    }
    const sync = install?.(read, set);
    const update = () => {
      const state = read();
      buttons.forEach(({button,state: target}) => button.setAttribute('aria-pressed',
        String(Object.entries(target).every(([k,v]) => state[k] === v))));
      sync?.(state);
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
    const meters = range(3).map(() => ctx.metric('', ''));
    setup(ctx, 'record', [
      ['Frequency f (Hz)', '주파수 f (Hz)'], ['Amplitude a', 'Amplitude a'], ['Phase φ (°)', 'Phase φ (°)']
    ], s => {
      const { samples, amplitudes, folded, bins } = record(s);
      meters.forEach((meter,i) => {
        const item = meter.closest('div'), k = bins[i];
        item.hidden = k === undefined;
        item.querySelector('dt').textContent = item.hidden ? '' : k + text(' Hz bar', ' Hz 막대');
        meter.textContent = item.hidden ? '' : number(amplitudes[k]);
      });
      const wave = axes(ctx, text('Input and samples, time in seconds', '원래 파형과 측정값, 시간 단위는 초'),
        [0, 1, -2, 2], [0, .25, .5, .75, 1], [-2, 0, 2]);
      const curve = range(641).map(i => wave.X(i / 640) + ',' + wave.Y(waveform(i / 640, s)));
      wave.add('polyline', { points: curve.join(' '), stroke: gray, fill: 'none', 'stroke-width': 1.5 });
      samples.forEach((x, n) => wave.dot([n / N, x], blue, 3.6).append(ctx.svg('title', {}, 'x[' + n + '] = ' + number(x))));

      const spectrum = axes(ctx, text('One-sided amplitude spectrum', 'One-sided amplitude spectrum'),
        [-.5, 16.5, 0, 2], range(9).map(i => 2*i), [0, 1, 2]);
      amplitudes.forEach((y, k) => {
        const selected = bins.includes(k);
        if (selected) {
          spectrum.add('rect', { x:spectrum.X(k)-9, y:spectrum.Y(2), width:18,
            height:116, fill:k===3 ? blue : gold, opacity:.09 });
        }
        const bar = spectrum.add('rect', { x: spectrum.X(k) - 6, y: spectrum.Y(y), width: 12,
          height: spectrum.Y(0) - spectrum.Y(y), fill: k===3 ? blue : selected ? gold : gray });
        bar.append(ctx.svg('title', {}, k + ' Hz: ' + number(y)));
      });
      ctx.view.replaceChildren(
        key(ctx, [['━', gray, text('Input', '원래 파형')], ['●', blue, text('Samples', '측정값')]]),
        wave.canvas, el('div', { class: 'fft-axis' }, text('Time (s)', '시간 (s)')),
        key(ctx, [['▮', blue, '3 Hz'], ['▮', gold, bins.slice(1).join(' / ') + (bins.length>1?' Hz':'')],
          ['▮', gray, text('Other bins', '나머지 bin')]].filter(item => item[2])),
        spectrum.canvas, el('div', { class: 'fft-axis' }, text('Frequency (Hz)', '주파수 (Hz)'))
      );
      let note;
      if (!s.a) {
        note = text('Only the 3 Hz wave remains. Raise a to bring back the second wave.',
          '3 Hz 진동만 남았습니다. a를 키우면 두 번째 진동이 다시 나타납니다.');
      } else if (s.f === 29 && s.a === 1 && Math.abs(s.phase) === 180) {
        note = text('Between samples the table moves. At each dot the 29 Hz motion cancels the 3 Hz motion exactly: all 32 readings are zero.',
          '점과 점 사이에서 실험대는 계속 움직입니다. 측정하는 순간마다 29 Hz와 3 Hz 진동이 서로 상쇄돼 32개 측정값이 모두 0입니다.');
      } else if (s.f > 16) {
        note = text('Keep a fixed. Replacing the second wave with a ' + folded + ' Hz cosine at phase ' + number(-s.phase) + '° gives the same 32 readings.',
          '진폭은 그대로 두고 두 번째 진동의 주파수를 ' + folded + ' Hz로, phase를 ' + number(-s.phase) + '°로 바꿔도 측정값 32개는 똑같습니다.');
        if (folded === 3) {
          note += text(' Both waves contribute to the same 3 Hz bar.',
            ' 두 진동의 성분이 모두 3 Hz 막대 하나에 반영됩니다.');
        }
      } else if (s.f === 3) {
        note = s.a === 1 && Math.abs(s.phase) === 180
          ? text('The two 3 Hz waves cancel at every instant, even between samples. Compare this with the 29 Hz cancellation example.',
            '두 3 Hz 진동은 측정하는 순간뿐 아니라 그 사이에도 서로 상쇄됩니다. 29 Hz 상쇄 예제와 비교해 보세요.')
          : text('Both waves have the same frequency. At a = 1 and φ = 180°, the two cancel.',
            '두 진동의 주파수가 같습니다. a = 1, φ = 180°로 맞추면 두 진동이 서로 상쇄됩니다.');
      } else if (s.f === 0 || s.f === 16) {
        note = s.f === 0
          ? text('At 0 Hz the second term adds a constant offset of a cos(φ) to every sample.',
            '0 Hz에서는 두 번째 항이 상수입니다. 모든 측정값에 a cos(φ)가 똑같이 더해집니다.')
          : Math.abs(s.phase) === 90
            ? text('The 16 Hz wave crosses zero at every sample. Its bar vanishes even though the wave is still there.',
              '16 Hz 진동의 변위가 0일 때마다 측정합니다. 위쪽 곡선에는 이 진동이 남아 있지만 아래쪽 16 Hz 막대는 사라집니다.')
            : text('The 16 Hz wave contributes a cos(φ) and −a cos(φ) on alternate samples. Try φ = 90°.',
              '16 Hz 진동은 측정할 때마다 a cos(φ)와 −a cos(φ)가 번갈아 나옵니다. φ를 90°로 바꿔 보세요.');
      } else if (!Number.isInteger(s.f)) {
        const lo = Math.floor(s.f);
        note = text('There is no ' + s.f + ' Hz bar. Its contribution spreads beyond ' + lo + ' and ' + (lo+1) + ' Hz. Each bar measures the combined signal.',
          s.f + ' Hz에 해당하는 막대가 없습니다. 두 번째 진동은 ' + lo + ' Hz와 ' + (lo+1) + ' Hz뿐 아니라 주변 막대에도 영향을 줍니다. 각 막대는 두 진동을 더한 신호에서 구한 값입니다.');
      } else {
        note = text('Change φ. The dots move, but the two bar heights stay the same.',
          'φ를 바꿔 보세요. 위쪽 그래프에서 점이 움직여도 아래쪽 막대 두 개의 높이는 그대로입니다.');
      }
      ctx.status.textContent = note;
    });
  });

  function fourReadings(ctx, phase, samples) {
    const title = ctx.text('Four readings: ', '측정값 네 개: ') + samples.map(number).join(', ');
    const wave = axes(ctx, title, [-.12, 4, -1.12, 1.12], [], [-1, 0, 1]);
    wave.canvas.setAttribute('viewBox', '0 0 392 180');
    const curve = range(161).map(i => wave.X(i / 40) + ',' + wave.Y(cycle(i / 40, phase)));
    wave.add('polyline', { points: curve.join(' '), stroke: gray, fill: 'none', 'stroke-width': 2.4 });
    samples.forEach((v, n) => {
      const color = n % 2 ? gold : blue;
      wave.line([n, -1.12], [n, 1.12], color, 1, { opacity: .25 });
      wave.line([n, 0], [n, v], color, 3, { opacity: .7 });
      wave.dot([n, v], color, 5.5);
      const attrs = { x: wave.X(n), 'text-anchor': 'middle', fill: color };
      wave.add('text', { ...attrs, y: 149 }, 'x[' + n + ']');
      wave.add('text', { ...attrs, y: 171, 'font-weight': 650 }, number(v));
    });
    return wave.canvas;
  }

  function fourDirection(ctx, [right, up]) {
    const { svg, text } = ctx;
    const label = text('Arrow: horizontal ', '화살표: 가로 ') + number(right)
      + text(', vertical ', ', 세로 ') + number(up);
    const plot = svg('svg', { viewBox: '0 0 200 200', class: 'fft-direction', role: 'img', 'aria-label': label });
    const x = 100 + 35 * right, y = 100 - 35 * up;
    plot.append(svg('circle', { cx: 100, cy: 100, r: 70, fill: 'none', stroke: gray, 'stroke-width': 1.5, 'stroke-dasharray': '4 4' }));
    plot.append(svg('path', { d: 'M20 100H180M100 20V180', fill: 'none', stroke: gray, opacity: .6 }));
    for (const [tx, ty, caption, color] of [[12, 106, '−2', blue], [190, 106, '2', blue],
      [100, 16, '2', gold], [100, 194, '−2', gold]]) {
      plot.append(svg('text', { x: tx, y: ty, fill: color, 'text-anchor': 'middle' }, caption));
    }
    // Travel horizontally to (right, 0), then vertically to (right, up).
    plot.append(svg('line', { x1: 100, y1: 100, x2: x, y2: 100, stroke: blue, 'stroke-width': 5 }));
    plot.append(svg('line', { x1: x, y1: 100, x2: x, y2: y, stroke: gold, 'stroke-width': 5 }));
    const direction = -Math.atan2(up, right) * 180 / Math.PI;
    plot.append(svg('path', { d: 'M0 -1.5H57V-7L70 0L57 7V1.5H0Z',
      transform: 'translate(100 100) rotate(' + direction + ')', fill: 'currentColor' }));
    plot.append(svg('circle', { cx: 100, cy: 100, r: 3.5, fill: 'currentColor' }));
    return plot;
  }

  labs.register('fft-four', ctx => {
    const { el, text } = ctx;
    setup(ctx, 'four', [['Starting angle (°)', '시작 각도 (°)']], ({ phase }) => {
      const { samples, arrow, radius } = four({ phase });
      const difference = (label, i, j, color) => {
        const a = samples[i], b = samples[j];
        const subtract = rounded(b) < 0 ? '(' + number(b) + ')' : number(b);
        const exact = [a, b].every(x => Math.abs(x - rounded(x)) < 1e-12);
        return el('div', { class: 'fft-difference', style: 'color:' + color }, [
          el('b', {}, label + ' = x[' + i + '] − x[' + j + ']'),
          el('div', {}, number(a) + ' − ' + subtract),
          el('strong', {}, (exact ? '= ' : '≈ ') + number(a - b))
        ]);
      };
      ctx.view.replaceChildren(
        fourReadings(ctx, phase, samples),
        el('div', { class: 'fft-four-steps' }, [
          el('div', {}, [
            difference(text('Right', '가로'), 0, 2, blue),
            difference(text('Up', '세로'), 3, 1, gold)
          ]),
          el('div', {}, [
            fourDirection(ctx, arrow),
            el('div', { class: 'fft-length' }, text('Length = ', '길이 = ') + number(radius))
          ])
        ])
      );
      ctx.status.textContent = phase === 0
        ? text('The arrow points right. Select −90° to delay the wave by one sample.',
          '화살표가 오른쪽을 가리킵니다. −90°를 눌러 진동을 한 칸 늦춰 보세요.')
        : phase === -90
          ? text('The peak has moved from sample 0 to sample 1. The arrow points down, but its length is still 2.',
            '이제 가장 높은 점은 0번이 아니라 1번입니다. 화살표는 아래를 향하고 길이는 여전히 2입니다.')
          : phase === 45
            ? text('Both differences are equal and positive. The arrow points halfway between right and up.',
              '가로 좌표와 세로 좌표가 둘 다 양수이고 크기도 같습니다. 화살표는 오른쪽 위 45° 방향을 가리킵니다.')
            : text('At ' + number(phase) + '° the tip is at (' + arrow.map(number).join(', ') + '). Its distance from the center is still 2.',
              '각도를 ' + number(phase) + '°로 바꾸면 끝점의 좌표는 (' + arrow.map(number).join(', ') + ')입니다. 원점에서 끝점까지의 거리는 여전히 2입니다.');
    });
  });

  labs.register('fft-wheel', ctx => {
    const { el, text } = ctx;
    const value = ctx.metric('Sum Sₘ', '합 Sₘ');
    const magnitude = ctx.metric('Magnitude |Sₘ|', '크기 |Sₘ|');
    const term = ctx.metric('Newest term', '방금 더한 항');
    setup(ctx, 'wheel', [
      ['Bin k', 'Bin k'], ['Terms m', '항의 개수 m']
    ], s => {
      const { path, sum } = wheel(s);
      const n = s.m-1;
      term.textContent = complex(add(sum,scale(-1,path[n])));
      value.textContent = complex(sum);
      magnitude.textContent = number(length(sum));
      const plane = axes(ctx, text('Sum in the complex plane', '복소평면에 표시한 합'),
        [-4, 17, -6, 6], [-4, 0, 4, 8, 12, 16], [-6, -3, 0, 3, 6], true);
      plane.line([0, 0], sum, gold, 4.5, { opacity: .74 });
      path.slice(1).forEach((z, i) => plane.arrow(path[i], z, blue, i === n ? 3 : 1.75));
      plane.dot([0, 0], 'none', 4.5, { stroke: gray, 'stroke-width': 1.5 });
      plane.dot(path[n], 'none', 5.5, { stroke: blue, 'stroke-width': 1.5 });
      plane.dot(sum, gold, 3.5);
      const trace = axes(ctx, text('Magnitude after each addition', '한 항씩 더할 때마다 달라지는 합의 크기'),
        [0, 32, 0, 16], [0, 8, 16, 24, 32], [0, 8, 16]);
      path.slice(1).forEach((z, i) => trace.line([i, length(path[i])], [i + 1, length(z)], blue, 2));
      trace.dot([s.m, length(sum)], gold, 4);
      ctx.view.replaceChildren(
        key(ctx, [['○', blue, text('Before', '더하기 전')], ['●', gold, text('Sum', '현재 합')]]),
        plane.canvas, el('div', { class: 'fft-axis' }, text('Real → / Imaginary ↑', '실수부 → / 허수부 ↑')),
        key(ctx, [['━', blue, '|Sₘ|']]), trace.canvas,
        el('div', { class: 'fft-axis' }, text('Number of terms', '더한 항의 개수'))
      );
      const result = 'X[' + s.k + '] = ' + complex(sum);
      ctx.status.textContent = s.m < N
        ? Math.abs(original[n]) < 1e-12
          ? text('x['+n+'] = 0. The sum stays put because there is nothing to add.',
            'x['+n+'] = 0이라서 더해지는 값도 0입니다. 점이 같은 자리에 머뭅니다.')
          : text('At sample '+n+', add '+term.textContent+'. '+(N-s.m)+' terms remain for X['+s.k+'].',
            n+'번 측정값에 해당하는 항은 '+term.textContent+'입니다. '+(N-s.m)+'개를 더하면 X['+s.k+']가 됩니다.')
        : result + (rounded(length(sum)) === 0
          ? text('. The path returns to the origin.', '. 마지막 항까지 더하면 원점으로 돌아옵니다.')
          : text('. Try k = 5 to see what cancels.', '. k = 5일 때의 합과 비교해 보세요.'));
    }, (read,set) => {
      let timer = null;
      const stop = () => {
        clearInterval(timer);
        timer = null;
        play.textContent = text('Play','재생');
      };
      ctx.button('Start','처음', () => { stop(); set({m:1}); });
      const play = ctx.button('Play','재생', () => {
        if (timer !== null) return stop();
        if (read().m === N) set({m:1});
        play.textContent = text('Pause','일시정지');
        timer = setInterval(() => {
          if (document.hidden || !ctx.root.isConnected || read().m >= N) return stop();
          set({m:read().m+1});
        }, 450);
      });
      ctx.button('End','끝', () => { stop(); set({m:N}); });
      ctx.onReset(stop);
      ctx.ui.addEventListener('input', e => { if (e.isTrusted) stop(); });
      return s => { if (s.m === N) stop(); };
    });
  });

  // Unit weights are independent of the amplitudes, including samples at zero.
  function weights(ctx, s, model) {
    const { svg, text } = ctx;
    const rows = [s.k, s.k + 4];
    const title = text('Unit weights for bins ', '단위 화살표를 비교하는 두 bin의 번호: ') + rows.join(', ') + '. '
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
    const even = ctx.metric('Even n (E)', '짝수 위치의 합 E');
    const odd = ctx.metric('Odd n (Q)', '홀수 위치의 합 Q');
    setup(ctx, 'reuse', [
      ['Bin k', 'Bin k'], ['Sample n', '위치 n'], ['Change Δx', '변화량 Δx']
    ], s => {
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
        el('div', { class: 'fft-axis' }, text('Unit arrows before multiplying by x[n]', 'x[n]을 곱하기 전의 단위 화살표')),
        weights(ctx, s, model),
        el('div', { class: 'fft-pair' }, outputs),
        key(ctx, [['○', gray, text('Original', '처음 값')], ['●', 'currentColor', text('Current', '현재 값')]])
      );
      const n = s.n;
      const before = model.samples[n] - s.delta;
      const prefix = 'x[' + n + ']: ' + number(before) + (s.delta ? ' → ' + number(model.samples[n]) : '') + '. ';
      const msg = n % 2
        ? text('For odd n the arrows point in opposite directions. Changing Δx affects only Q, so the points move in opposite directions.',
          'n이 홀수라 두 화살표가 서로 반대쪽을 가리킵니다. Δx를 바꾸면 두 합 중 Q만 달라져서 아래 두 점도 반대 방향으로 움직입니다.')
        : text('For even n the arrows agree. Changing Δx affects only E, so the points move the same distance in the same direction.',
          'n이 짝수라 두 화살표가 같은 쪽을 가리킵니다. Δx를 바꾸면 두 합 중 E만 달라져서 아래 두 점이 같은 방향으로 같은 거리만큼 움직입니다.');
      if (!s.delta) {
        ctx.status.textContent = prefix + text('With Δx = 0 both outputs are unchanged. Set Δx to 2, then switch between n = 1 and n = 2.',
          'Δx가 0이라 두 값 모두 처음과 같습니다. Δx를 2로 바꾼 뒤 n = 1과 n = 2를 번갈아 눌러 보세요.');
        return;
      }
      const meet = n % 2 && length(model.q) < 1e-12;
      ctx.status.textContent = prefix + text('Relative to the hollow circles, the changes are ', '빈 원을 기준으로 두 값의 변화량은 각각 ') +
        model.changes.map(complex).join(', ') + text('. ', '입니다. ') + (meet
          ? text('The two changes point in opposite directions. Here Q = 0, so both outputs meet at E = ',
            '두 점이 서로 반대 방향으로 움직여 같은 위치에 도달합니다. Q가 0이므로 두 값 모두 E = ') +
            complex(model.even) + text('.', '입니다.')
          : msg);
    });
  });

  labs.register('fft-butterfly', ctx => {
    const { text, el } = ctx;
    const product = ctx.metric('Q = W₈ᵏ O', 'Q = W₈ᵏ O');
    const plus = ctx.metric('X[k] = E + Q', 'X[k] = E + Q');
    const minus = ctx.metric('X[k+4] = E − Q', 'X[k+4] = E − Q');
    setup(ctx, 'butterfly', [
      ['Bin k', 'Bin k'], ['x[1] = O', 'x[1] = O']
    ], s => {
      const model = butterfly(s);
      const midpoint = [1, 0];
      product.textContent = complex(model.product);
      plus.textContent = complex(model.plus);
      minus.textContent = complex(model.minus);
      const plane = axes(ctx, text('Two outputs centered on E = 1', '두 점의 중점은 E = 1'),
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
        el('div', { class: 'fft-axis' }, text('Real → / Imaginary ↑', '실수부 → / 허수부 ↑'))
      );
      ctx.status.textContent = !s.odd
        ? text('O = 0, so both outputs equal 1 for every k.', 'O = 0이면 k를 어떻게 바꿔도 두 값 모두 1입니다.')
        : text('Rotation: ' + number(-45 * s.k) + '°. Each output is ' + s.odd + ' units from E. Their sum stays at 2.',
          '회전 각도는 ' + number(-45 * s.k) + '°입니다. E에서 두 점까지의 거리는 각각 ' + s.odd + '입니다. 두 bin의 값 X[k]와 X[k+4]를 더하면 항상 2가 됩니다.');
    });
  });
})();
