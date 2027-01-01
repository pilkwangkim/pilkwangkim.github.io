/* Coding experiments: fixed-length blocks, forecasts, exact intervals and context. */
(function () {
  'use strict';
  const symbols = 'ABCD';
  const sample = 'ABACABAD';
  const counts = [4, 2, 1, 1];
  // At these dyadic forecasts every ideal length is a whole number of bits.
  const codebooks = {
    '50/2:1:1': ['0', '10', '110', '111'],
    '25/1:1:1': ['00', '01', '10', '11'],
    '25/4:1:1': ['10', '0', '110', '111']
  };
  const splits = ['2:1:1', '1:1:1', '4:1:1', '3:2:1'];
  const cuts = [0n, 4n, 7n, 9n, 10n];
  const unit = { lo: 0n, hi: 1n, scale: 1n };
  const validForecast = s => s && Number.isInteger(s.a) && s.a >= 1 && s.a <= 99 && splits.includes(s.split);
  const validMessage = word => typeof word === 'string' && /^[ABCD]{1,8}$/.test(word);
  const validWalk = s => s && validMessage(s.message) && ['encode', 'decode'].includes(s.mode)
    && Number.isInteger(s.step) && s.step >= 0 && s.step <= s.message.length;
  const validBlock = s => s && Number.isInteger(s.m) && s.m >= 2 && s.m <= 8
    && Number.isInteger(s.n) && s.n >= 1 && s.n <= 100;
  const validHistory = word => typeof word === 'string' && /^[AB]{1,24}$/.test(word);
  const validContext = s => s && validHistory(s.word)
    && Number.isInteger(s.position) && s.position >= 1 && s.position <= s.word.length;

  function block(m, n) {
    if (!validBlock({ m, n })) throw new RangeError('Invalid block');
    // Index all blocks starting at zero. No floating-point ceiling at powers of two.
    const size = BigInt(m) ** BigInt(n);
    const bits = (size - 1n).toString(2).length;
    const entropy = Math.log2(m), average = bits / n;
    return { size, bits, entropy, average, extra: average - entropy, bound: 1 / n };
  }

  // All three rules are fixed before reading the first symbol. Charge a fair
  // coin whenever the reference position does not yet exist.
  function contextCosts(word) {
    if (!validHistory(word)) throw new RangeError('Use 1-24 letters A or B');
    return [0, 1, 2].map(lag => {
      let total = 0;
      return [...word].map((symbol, i) => {
        const ref = lag && i >= lag ? word[i - lag] : null;
        const p = !ref ? .5 : ref === symbol ? .1 : .9;
        const bits = -Math.log2(p);
        total += bits;
        return { ref, p, bits, total };
      });
    });
  }

  function contextExplanation(text, selected, one, two) {
    if (!one.ref) return text(
      'There is no earlier letter. All three rules give ' + selected + ' a 50% chance, for an ideal length of 1 bit.',
      '첫 글자를 예측할 때는 참고할 글자가 없습니다. 세 규칙 모두 ' + selected + '가 나올 확률을 50%로 보므로 이상적인 부호 길이는 1 bit입니다.');
    const p1 = one.p * 100 + '%', p2 = two.p * 100 + '%';
    if (one.p === two.p) return text(
      'Both earlier letters are ' + one.ref + '. Both rules give ' + selected + ' a ' + p1 + ' chance, so each adds ' + one.bits.toFixed(3) + ' bits here.',
      '한 칸 전과 두 칸 전의 글자가 모두 ' + one.ref + '입니다. 두 규칙 모두 ' + selected + '가 나올 확률을 ' + p1 + '로 보므로 이번에 더하는 값도 ' + one.bits.toFixed(3) + ' bit로 같습니다.');

    const comparison = !two.ref
      ? text('There is no letter two places back yet, so “Two back” uses ' + p2 + ' (1 bit) for ' + selected + '. “One back” gives it ' + p1 + ' (' + one.bits.toFixed(3) + ' bits).',
        '두 칸 전에는 아직 글자가 없어 A와 B가 나올 확률을 반반으로 봅니다(1 bit). ‘한 칸 전’ 규칙은 ' + selected + '가 나올 확률을 ' + p1 + '로 봅니다(' + one.bits.toFixed(3) + ' bit).')
      : text('“One back” gives ' + selected + ' a ' + p1 + ' chance, while “Two back” gives it ' + p2 + '.',
        selected + '가 나올 확률을 ‘한 칸 전’ 규칙은 ' + p1 + '로, ‘두 칸 전’ 규칙은 ' + p2 + '로 봅니다.');
    const gap = Math.abs(one.bits - two.bits).toFixed(3);
    const winner = one.bits < two.bits ? text('One back', '한 칸 전') : text('Two back', '두 칸 전');
    return comparison + text(' The ideal code length for this letter is ' + gap + ' bits shorter with “' + winner + '”.',
      ' 이번 글자의 이상적인 부호 길이는 ‘' + winner + '’ 규칙을 쓸 때 ' + gap + ' bit 더 짧습니다.');
  }

  function cost(a, split) {
    if (!validForecast({ a, split })) throw new RangeError('Invalid forecast');
    const weights = split.split(':').map(Number);
    const sum = weights.reduce((x, y) => x + y);
    const q = [a / 100, ...weights.map(w => (100 - a) * w / (100 * sum))];
    const terms = q.map((p, i) => -counts[i] * Math.log2(p));
    const total = terms.reduce((x, y) => x + y);
    const top = q.indexOf(Math.max(...q));
    const book = codebooks[a + '/' + split];
    const words = book ? [...sample].map(letter => book[symbols.indexOf(letter)]) : null;
    return { q, terms, h: 1.75, cross: total / 8, extra: total / 8 - 1.75, total, top, words };
  }

  // lo and hi are numerators; each new symbol adds a factor 10 to scale.
  function part({ lo, hi, scale }, index) {
    const edge = i => 10n * lo + (hi - lo) * cuts[i];
    return { lo: edge(index), hi: edge(index + 1), scale: scale * 10n };
  }

  function encode(message) {
    if (!validMessage(message)) throw new RangeError('Use 1-8 letters A-D');
    const intervals = [unit];
    for (const symbol of message) intervals.push(part(intervals.at(-1), symbols.indexOf(symbol)));
    const { lo, hi, scale } = intervals.at(-1);
    // At each depth only the leftmost cell with start >= lo / scale can fit first.
    for (let size = 2n, length = 1; ; size *= 2n, length++) {
      const k = (lo * size + scale - 1n) / scale;
      if ((k + 1n) * scale <= hi * size) {
        return { intervals, bits: k.toString(2).padStart(length, '0'), cell: { lo: k, hi: k + 1n, scale: size } };
      }
    }
  }

  // Count complete binary cells with integer endpoints before plotting. The
  // two rows start at ceil(-log2(width)) and one bit finer. At still lower
  // precision a cell is wider than the interval.
  function cellGrid({ lo, hi, scale }) {
    const coarse = ((scale - 1n) / (hi - lo)).toString(2).length;
    return [coarse, coarse + 1].map(bits => {
      const size = 1n << BigInt(bits);
      return { bits, size, first: (lo * size + scale - 1n) / scale, end: hi * size / scale };
    });
  }

  // Only the prefix and the symbol count are available to the decoder.
  function decode(bits, length) {
    if (typeof bits !== 'string' || !/^[01]{1,28}$/.test(bits) || !Number.isInteger(length) || length < 1 || length > 8)
      throw new RangeError('Invalid prefix or symbol count');
    const numerator = 2n * BigInt('0b' + bits) + 1n;
    const denominator = 2n ** BigInt(bits.length + 1);
    const intervals = [unit];
    let message = '';
    while (message.length < length) {
      for (let i = 0; i < 4; i++) {
        const next = part(intervals.at(-1), i);
        if (numerator * next.scale < next.hi * denominator) {
          intervals.push(next);
          message += symbols[i];
          break;
        }
      }
    }
    return { message, intervals, numerator, denominator };
  }

  if (typeof module === 'object' && module.exports) module.exports = {
    cost, encode, cellGrid, decode, validForecast, validWalk, block, validBlock, contextCosts, contextExplanation, validContext
  };
  if (typeof window === 'undefined') return;

  const labs = window.ArticleLabs;
  const blue = 'var(--al-blue)', gold = 'var(--al-gold)', muted = 'var(--al-muted)';
  const paper = 'var(--lab-paper)', rule = 'var(--al-line)';

  // Shared fixed frame. Labels are outside the data area, including at endpoints.
  function chart(ctx, title, max, ticks, x) {
    const node = ctx.svg('svg', { viewBox: '0 0 440 212', class: 'cp-graph', role: 'img', 'aria-label': title });
    const y = v => 178 - v / max * 164;
    const draw = (tag, attrs, content) => node.append(ctx.svg(tag, attrs, content));
    const line = (x1, y1, x2, y2, stroke, width = 1, dash = 'none') =>
      draw('line', { x1, y1, x2, y2, stroke, 'stroke-width': width, 'stroke-dasharray': dash });
    const label = (u, v, word, anchor = 'middle', fill = muted) =>
      draw('text', { x: u, y: v, fill, 'text-anchor': anchor }, word);
    const trace = (points, color, dash = 'none') => draw('polyline', {
      points: points.map(([i, v]) => x(i) + ',' + y(v)).join(' '),
      fill: 'none', stroke: color, 'stroke-width': 2.5, 'stroke-dasharray': dash
    });
    const marker = (i, v, color, r = 5) =>
      draw('circle', { cx: x(i), cy: y(v), r, fill: color, stroke: paper, 'stroke-width': 1.5 });
    for (const tick of ticks) {
      line(44, y(tick), 421, y(tick), rule);
      label(36, y(tick) + 5, tick, 'end');
    }
    return { node, line, label, trace, marker, y };
  }

  labs.register('compression-block', ctx => {
    const { root, text, el, metric } = ctx;
    root.classList.add('cp-lab', 'cp-block');
    const count = ctx.control('Symbols m', '기호 종류 m', {
      type: 'select', options: [2, 3, 4, 5, 6, 7, 8].map(value => ({ value })), value: 3
    });
    const size = ctx.control('Block size n', '묶음 크기 n', { min: 1, max: 100, step: 1, value: 5 });
    const presets = [5, 6, 10, 100].map(n => {
      const title = 'n = ' + n;
      return { n, button: ctx.button(title, title, () => set({ m: +count.value, n })) };
    });
    const bits = metric('Bits per block', '묶음당 길이');
    const rate = metric('Bits per symbol', '기호당 길이');
    const h = metric('Entropy (bits/symbol)', '기호당 entropy');
    const read = () => ({ m: +count.value, n: +size.value });
    function set(s) {
      if (!validBlock(s)) return false;
      count.value = s.m;
      size.value = s.n;
      render();
    }
    function render() {
      const { m, n } = read();
      const b = block(m, n), previous = block(m, Math.max(1, n - 1));
      const history = Array.from({ length: 100 }, (_, i) => block(m, i + 1));
      presets.forEach(p => p.button.setAttribute('aria-pressed', String(n === p.n)));
      bits.textContent = b.bits + ' bit';
      rate.textContent = b.average.toFixed(4) + ' bit';
      h.textContent = b.entropy.toFixed(4) + ' bit';
      const x = i => 44 + 188 * Math.log10(i);
      const title = text('Rounding cost per symbol (bits)', '올림으로 추가된 기호당 길이 (bit)');
      const g = chart(ctx, title, 1, [0, .25, .5, .75, 1], x);
      for (const tick of [1, 2, 5, 10, 20, 50, 100]) {
        g.line(x(tick), 178, x(tick), 184, muted);
        g.label(x(tick), 203, tick);
      }
      g.line(x(n), 12, x(n), 180, muted, 1.5);
      g.trace(history.map((r, i) => [i + 1, r.bound]), gold, '6 4');
      g.trace(history.map((r, i) => [i + 1, r.extra]), blue);
      g.marker(n, b.bound, gold, 6);
      g.marker(n, b.extra, blue, 4.5);
      const bar = i => {
        const v = history[i - 1];
        return el('div', { class: 'cp-rate', 'data-selected': String(i === n) }, [
          el('span', {}, 'n = ' + i),
          el('div', { class: 'cp-meter', 'aria-hidden': 'true' }, [
            el('i', { style: 'width:' + 100 * v.entropy / 3 + '%' }),
            el('i', { style: 'width:' + 100 * v.extra / 3 + '%' })
          ]),
          el('span', {}, v.average.toFixed(4))
        ]);
      };
      ctx.view.replaceChildren(
        el('div', { class: 'cp-subhead' }, text('Length per symbol (0-3 bits)', '기호당 길이 (0-3 bit)')),
        bar(n === 1 ? 1 : n - 1), bar(n === 1 ? 2 : n),
        el('div', { class: 'cp-key' }, [
          el('span', {}, text('Entropy', 'Entropy')), el('span', {}, text('Rounding', '올림으로 늘어난 길이'))
        ]),
        el('div', { class: 'cp-subhead' }, title), g.node,
        el('div', { class: 'cp-axis' }, text('Block size n (log scale)', '묶음 크기 n (로그 눈금)')),
        el('div', { class: 'cp-key cp-bound' }, [
          el('span', {}, text('Extra ', '추가 ') + b.extra.toFixed(4)), el('span', {}, '1/n = ' + b.bound.toFixed(4))
        ]));
      const countNote = n <= 10
        ? text('There are ' + b.size + ' possible blocks. ', '가능한 묶음은 ' + b.size + '가지입니다. ') : '';
      const comparison = n === 1 ? '' : text(
        'From n = ' + (n - 1) + ' to ' + n + ' the block grows from ' + previous.bits + ' to ' + b.bits + ' bits. ',
        '한 묶음에 기호를 ' + (n - 1) + '개 대신 ' + n + '개 넣으면 ' + previous.bits + ' bit에서 ' + b.bits + ' bit로 늘어납니다. ');
      ctx.status.textContent = countNote + (b.extra === 0
        ? text(m + ' is a power of two. All binary addresses are used for every block size, so rounding costs nothing.',
          '기호가 ' + m + '개면 기호 하나를 정확히 ' + b.entropy + ' bit로 나타낼 수 있습니다. 몇 개씩 묶어도 올림이 필요 없습니다.')
        : comparison + (b.average > previous.average
          ? text('The cost per symbol rises even though the dashed upper bound falls.',
            '점선으로 표시한 상한은 낮아지지만 기호당 길이는 오히려 늘어납니다.')
          : text('Rounding adds less than one bit per block, so the extra cost per symbol stays below 1/n.',
            '한 묶음의 길이를 정수로 올림할 때 늘어나는 길이는 1 bit 미만입니다. 따라서 기호당 추가 길이는 항상 1/n보다 작습니다.')));
    }
    ctx.onChange(render);
    ctx.stateLink('compression-block', { read, write: set });
  });
  labs.register('compression-cost', ctx => {
    const { root, text, el, plot, format, metric } = ctx;
    root.classList.add('cp-lab', 'cp-cost');
    const a = ctx.control('Q(A) in %', 'Q(A) (%)', { min: 1, max: 99, step: 1, value: 50 });
    const split = ctx.control('B : C : D', 'B : C : D', {
      type: 'select', options: splits.map(value => ({ value })), value: splits[0]
    });
    const presets = [
      ['Match P', 'P와 일치', 50], ['Uniform', '균등', 25],
      ['Swap A/B', 'A/B 교환', 25], ['4:3:2:1', '4:3:2:1', 40]
    ].map(([en, ko, level], i) => ({
      level, button: ctx.button(en, ko, () => set({ a: level, split: splits[i] }))
    }));
    const h = metric('H(P)', 'H(P)');
    const cross = metric('H(P, Q)', 'H(P, Q)');
    const extra = metric('KL (extra per symbol)', 'KL (기호당 추가 길이)');
    const total = metric('ABACABAD (ideal bits)', 'ABACABAD (이상적인 길이)');
    const read = () => ({ a: Number(a.value), split: split.value });
    function set(s) {
      if (!validForecast(s)) return false;
      a.value = String(s.a); split.value = s.split; render();
    }
    function render() {
      const s = read(), m = cost(s.a, s.split);
      presets.forEach(({ level, button }, i) =>
        button.setAttribute('aria-pressed', String(s.a === level && s.split === splits[i])));
      h.textContent = m.h + ' bit';
      cross.textContent = format(m.cross) + ' bit';
      extra.textContent = format(m.extra) + ' bit';
      total.textContent = format(m.total) + ' bit';

      const curve = Array.from({ length: 99 }, (_, i) => [i + 1, cost(i + 1, s.split).cross]);
      const graph = plot({
        x: [0, 100], y: [1.5, 4.5], xTicks: [1, 25, 50, 75, 99], yTicks: [1.75, 2.5, 3.5, 4.5],
        title: text('Cross-entropy at each Q(A). Minimum at 50%.', 'Q(A)가 50%일 때 cross-entropy가 가장 작습니다.'),
        xLabel: 'Q(A) (%)', yLabel: text('H(P, Q) (bits per symbol)', 'H(P, Q) (기호당 bit 수)'),
        series: [
          { color: 'gold', dash: true, label: 'H(P)', points: [[0, m.h], [100, m.h]] },
          { color: 'blue', points: curve, label: 'H(P, Q)' },
          { color: 'gold', points: [[s.a, m.h], [s.a, m.cross]] }
        ],
        markers: [{ x: s.a, y: m.h, color: 'gold', label: 'H(P) = 1.75' },
          { x: s.a, y: m.cross, color: 'blue', label: s.a + '%, ' + format(m.cross) + ' bit' }]
      });
      const head = [text('Symbol', '기호'), 'P', 'Q', '−log₂ Q', text('Bits × count', 'bit × 횟수')];
      const table = el('table', { class: 'cp-table' }, [
        el('thead', {}, el('tr', {}, head.map(v => el('th', { scope: 'col' }, v)))),
        el('tbody', {}, counts.map((count, i) => el('tr', {}, [
          el('th', { scope: 'row' }, symbols[i]),
          el('td', {}, format(count / 8, 3)), el('td', {}, format(m.q[i], 4)),
          el('td', {}, format(m.terms[i] / count, 3)),
          el('td', { style: '--cp-share:' + (100 * m.terms[i] / m.total) + '%' }, format(m.terms[i], 3))
        ])))
      ]);
      const pick = symbols[m.top], correct = counts[m.top];
      const payload = m.words ? el('div', { class: 'cp-sample' }, [
        text('One prefix code', 'Prefix code 예시'), el('strong', { class: 'cp-bits' }, m.words.join(' '))
      ]) : el('div', { class: 'cp-sample' }, text(
        'Fractional costs add up across the message. A binary payload needs a whole number of bits.',
        '각 기호의 이상적인 부호 길이는 소수점 아래까지 더합니다. 실제로 보내는 bit 수는 정수입니다.'
      ));
      ctx.view.replaceChildren(graph, table, payload, el('div', { class: 'cp-choice' }, [
        text('Predict ', '매번 '), el('strong', {}, pick),
        text(' every time, ', ' 선택 시 정답 '), el('strong', {}, correct + '/8'),
        text(' correct', '')
      ]));
      const tie = m.q.filter(q => q === m.q[m.top]).length > 1;
      const gain = format(m.total - 14, 3);
      const worst = m.terms.indexOf(Math.max(...m.terms));
      const note = text('The bars show each symbol’s share of the total. ', '마지막 열의 막대는 전체 길이에서 각 기호가 차지하는 비율입니다. ');
      ctx.status.textContent = note + (tie ? text('Ties go to the first letter. ', '확률이 같을 때는 알파벳순으로 고릅니다. ') : '')
        + (m.extra === 0
          ? text('Q matches P. The curve touches H(P) here: 1.75 × 8 = 14 bits. Raise Q(A) to 90% and watch B.',
            'P와 Q가 일치해 곡선이 점선에 닿습니다. 총길이는 1.75 × 8 = 14 bit입니다. Q(A)를 90%로 올리면 B에 몇 bit를 쓸까요?')
          : text('Compared with 14 bits at Q = P, this costs ' + gain + ' extra bits. ' + symbols[worst] + ' alone takes '
            + format(m.terms[worst], 3) + ' bits for ' + counts[worst] + ' occurrences.',
            'Q가 P와 같을 때의 14 bit보다 ' + gain + ' bit 더 듭니다. ' + symbols[worst] + '를 ' + counts[worst] + '번 보내는 데만 '
            + format(m.terms[worst], 3) + ' bit가 필요합니다.'));
    }
    ctx.onChange(render);
    ctx.stateLink('compression-cost', { read, write: set });
  });

  const ratio = (x, d) => Number(x) / Number(d);
  function exact(x, d) {
    const digits = [String(x / d)];
    let rem = x % d;
    if (rem) digits.push('.');
    while (rem) {
      rem *= 10n;
      digits.push(String(rem / d));
      rem %= d;
    }
    return digits.join('');
  }
  function intervalLabel({ lo, hi, scale }) {
    return '[' + exact(lo, scale) + ', ' + exact(hi, scale) + ')';
  }

  function gridDiagram(ctx, current, encoded, rows) {
    const { text, svg } = ctx;
    const desc = text('Binary cells within the final interval. The solid cell is sent.',
      '마지막 구간과 이진 눈금입니다. 진한 색으로 채운 칸의 번호를 보냅니다.');
    const node = svg('svg', { viewBox: '0 0 440 118', class: 'cp-graph', role: 'img', 'aria-label': desc });
    // Pin the target interval at the centre. Equal widths always use the
    // same magnification; clip to [0,1) at the edges.
    const units = rows[0].size;
    const left = ratio(current.lo * units, current.scale), right = ratio(current.hi * units, current.scale);
    const start = (left + right) / 2 - 1.7;
    const x = v => 67 + (v - start) * 108;
    node.append(svg('rect', { x: x(left), y: 5, width: x(right) - x(left), height: 108, fill: gold, opacity: .15 }));
    for (const [i, row] of rows.entries()) {
      const y = 15 + 51 * i, factor = 2 ** i;
      node.append(svg('text', { x: 1, y: y + 24, fill: blue }, row.bits + ' bit'));
      const end = Math.min(Number(row.size), Math.ceil((start + 3.4) * factor));
      for (let j = Math.max(0, Math.floor(start * factor)); j < end; j++) {
        const a = x(Math.max(start, j / factor)), b = x(Math.min(start + 3.4, (j + 1) / factor));
        const fits = BigInt(j) >= row.first && BigInt(j) < row.end;
        const chosen = fits && row.bits === encoded.bits.length && BigInt(j) === encoded.cell.lo;
        node.append(svg('rect', { x: a, y, width: b - a, height: 36, stroke: muted,
          fill: chosen ? blue : fits ? gold : 'none', 'fill-opacity': chosen ? 1 : .26 }));
        if (fits) node.append(svg('text', {
          x: (a + b) / 2, y: y + 24, fill: chosen ? paper : blue, 'text-anchor': 'middle'
        }, '✓'));
      }
    }
    for (const edge of [left, right]) node.append(svg('line', {
      x1: x(edge), x2: x(edge), y1: 4, y2: 114, stroke: gold, 'stroke-width': 2, 'stroke-dasharray': '4 3'
    }));
    return node;
  }

  labs.register('compression-interval', ctx => {
    const { root, text, el, format, metric } = ctx;
    root.classList.add('cp-lab', 'cp-interval');
    const field = ctx.control('Message (A-D)', '메시지 (A-D)', { type: 'text', value: 'ABAC' });
    field.setAttribute('autocomplete', 'off');
    field.setAttribute('spellcheck', 'false');
    field.setAttribute('autocapitalize', 'characters');
    field.setAttribute('maxlength', '8');
    const mode = ctx.control('Direction', '방향', {
      type: 'select', value: 'encode', options: [
        { value: 'encode', en: 'Encode', ko: '부호화' }, { value: 'decode', en: 'Decode', ko: '복호화' }
      ]
    });
    let step = 0, timer = null;
    const back = ctx.button('Back', '이전', () => move(-1));
    const next = ctx.button('Next', '다음', () => move(1));
    const play = ctx.button('Play', '재생', () => {
      if (timer !== null) { stop(); render(); return; }
      if (!validMessage(message())) return;
      if (step === message().length) step = 0;
      if (typeof window.setInterval === 'function') {
        timer = window.setInterval(() => {
          if (!root.isConnected || document.hidden) { stop(); render(); return; }
          step++;
          if (step >= message().length) stop();
          render();
        }, 1350);
      }
      render();
    });
    const examples = ['ABAC', 'AABC'].map(word => ({
      word, button: ctx.button(word, word, () => set({ message: word, mode: mode.value, step: word.length }))
    }));
    const count = metric('Step', '단계');
    const ideal = metric('Ideal bits so far', '지금까지의 이상적인 길이');
    const length = metric('Full message (payload)', '전체 메시지 부호 길이');
    const message = () => field.value.toUpperCase();
    // The editor saves the text field separately, including any unfinished draft.
    let lastMessage = field.value;
    const read = () => ({ message: lastMessage, mode: mode.value, step });
    function stop() {
      if (timer !== null) window.clearInterval(timer);
      timer = null;
    }
    function restart() { stop(); step = 0; }
    function move(n) {
      stop();
      step = Math.max(0, Math.min(step + n, message().length));
      render();
    }
    function set(s) {
      if (!validWalk(s)) return false;
      stop(); field.value = s.message; mode.value = s.mode; step = s.step; render();
    }
    function rail(parent, selected, pin) {
      const row = el('div', { class: 'cp-rail' }, [...symbols].map((symbol, i) => el('span', {
        class: selected === symbol ? 'cp-selected' : '',
        title: symbol + ' ' + intervalLabel(part(parent, i))
      }, symbol)));
      if (pin !== null) row.append(el('i', { class: 'cp-pin', style: 'left:' + (pin * 100) + '%', 'aria-hidden': 'true' }));
      return row;
    }
    function render() {
      const word = message(), valid = validMessage(word);
      const share = root.querySelector('.al-share-button');
      if (share) share.disabled = !valid;
      field.setAttribute('aria-invalid', String(!valid));
      play.disabled = !valid;
      play.textContent = timer === null ? text('Play', '재생') : text('Pause', '일시정지');
      back.disabled = !valid || step === 0;
      next.disabled = !valid || step >= word.length;
      examples.forEach(p => p.button.setAttribute('aria-pressed', String(word === p.word && word.length === step)));
      if (!valid) {
        count.textContent = ideal.textContent = length.textContent = '-';
        ctx.view.replaceChildren();
        ctx.status.textContent = text('Enter 1-8 letters using only A, B, C and D.', 'A, B, C, D만 써서 1~8자를 입력하세요.');
        return;
      }
      lastMessage = word;
      const encoded = encode(word), decoding = mode.value === 'decode';
      const decoded = decode(encoded.bits, word.length);
      if (decoded.message !== word) throw new Error('Arithmetic round trip failed');
      const path = decoding ? decoded : encoded;
      const current = path.intervals[step], parent = path.intervals[Math.max(0, step - 1)];
      const sequence = decoding ? decoded.message : word;
      const progress = el('div', { class: 'cp-progress' }, [...sequence].map((c, j) =>
        el('span', { class: j === step - 1 ? 'cp-active' : j < step ? 'cp-done' : '' }, decoding && j >= step ? '·' : c)
      ));
      const { numerator, denominator } = decoded;
      const pin = decoding ? ratio(numerator * parent.scale - parent.lo * denominator, (parent.hi - parent.lo) * denominator) : null;
      const done = step === word.length;
      const rows = done ? cellGrid(current) : null;
      count.textContent = step + ' / ' + word.length;
      ideal.textContent = format(-Math.log2(ratio(current.hi - current.lo, current.scale)), 5) + ' bit';
      length.textContent = encoded.bits.length + ' bit';
      const label = value => el('div', { class: 'cp-numbers' }, value);
      ctx.view.replaceChildren(
        progress,
        label(intervalLabel(parent)),
        rail(parent, step ? sequence[step - 1] : '', pin),
        step ? el('div', { class: 'cp-zoom' }, ['↓ ', sequence[step - 1], ', ', intervalLabel(current)]) :
          el('div', { class: 'cp-zoom' }, text('Press Next to read one symbol.', '‘다음’을 누를 때마다 기호를 하나씩 읽습니다.')),
        el('div', { class: 'cp-detail' }, [
          text('Current width ', '현재 구간의 폭 '),
          el('strong', {}, exact(current.hi - current.lo, current.scale))
        ]),
        el('div', { class: 'cp-prefix' }, [
          text('Entire message', '전체 메시지'), el('strong', { class: 'cp-bits' }, encoded.bits)
        ]),
        label(intervalLabel(encoded.cell)),
        ...(decoding ? [label(text('Mark at ', '표시점 ') + exact(numerator, denominator))] : []),
        ...(done ? [
          el('div', { class: 'cp-subhead' }, text('Dashed boundaries: final interval', '두 점선 사이가 마지막 구간입니다')),
          gridDiagram(ctx, current, encoded, rows),
          label(text('✓ complete cell / solid fill: sent cell', '✓ 온전히 들어간 칸 / 진한 색: 선택한 칸')),
          el('div', { class: 'cp-choice' }, [
          text('Decoded ', '복호화 결과 '), el('strong', {}, decoded.message),
          text(' (exact match)', ' (원문과 일치)')
        ])] : [])
      );
      if (done) {
        const coarse = rows[0].bits;
        ctx.status.textContent = (encoded.bits.length === coarse
          ? text('One whole cell fits already at ' + coarse + ' bits.', coarse + ' bit 눈금에서 이미 한 칸이 통째로 들어갑니다.')
          : text('Every ' + coarse + '-bit cell extends outside the interval. Halving the cell width gives a fit.',
            coarse + ' bit 눈금에서는 어느 칸도 온전히 들어가지 않습니다. 칸을 반으로 나누면 그 안에 들어가는 칸이 생깁니다.'))
          + (word === 'ABAC' || word === 'AABC'
            ? text(' Compare ABAC with AABC: same width, different alignment.',
              'ABAC와 AABC를 번갈아 눌러 보세요. 두 구간의 폭은 같지만 눈금과 만나는 위치가 다릅니다.') : '');
      } else if (!step) {
        ctx.status.textContent = decoding
          ? text('The mark is the midpoint of the transmitted cell. Which letter contains it?',
            '표시점은 전송한 칸의 중점입니다. 어느 기호의 구간에 들어가나요?')
          : text('Choose the interval for each letter, or press ABAC or AABC to jump to the final grid.',
            '기호를 하나씩 읽거나 ABAC와 AABC를 눌러 마지막 눈금을 바로 비교해 보세요.');
      } else {
        const letter = sequence[step - 1], pct = (4 - symbols.indexOf(letter)) * 10;
        ctx.status.textContent = decoding
          ? text('The mark at ' + format(pin * 100, 3) + '% of this interval selects ' + letter + '. Zoom into that cell for the next letter.',
            '현재 구간에서 왼쪽부터 ' + format(pin * 100, 3) + '% 지점은 ' + letter + '에 속합니다. 다음 기호를 읽을 때는 이 칸만 확대합니다.')
          : text('Keep ' + pct + '% for ' + letter + '. The next step subdivides only this interval.',
            letter + '에 해당하는 ' + pct + '%만 남겼습니다. 다음 단계에서는 이 구간을 다시 네 칸으로 나눕니다.');
      }
    }
    field.addEventListener('input', restart);
    mode.addEventListener('change', restart);
    mode.addEventListener('input', restart);
    ctx.onReset(restart);
    ctx.onChange(render);
    ctx.stateLink('compression-interval', { read, write: set });
  });

  labs.register('compression-context', ctx => {
    const { text, el, root } = ctx;
    root.classList.add('cp-lab', 'cp-context');
    const first = 'AB'.repeat(8);
    const field = ctx.control('Message (A/B)', '메시지 (A/B)', { type: 'text', value: first });
    field.maxLength = 24;
    field.spellcheck = false;
    field.autocomplete = 'off';
    const cursor = ctx.control('Position', '기호 위치', { min: 1, max: first.length, step: 1, value: 3 });
    const presets = ['AB', 'AABB'].map(pattern => {
      const word = pattern.repeat(16 / pattern.length);
      const name = word.slice(0, 6) + '…';
      return { word, button: ctx.button(name, name, () => set({ word, position: Math.min(+cursor.value, word.length) })) };
    });
    const names = [text('Fair coin', '반반'), text('One back', '한 칸 전'), text('Two back', '두 칸 전')];
    const totals = [ctx.metric('Fair coin (full)', '반반 (전체)'), ctx.metric('One back (full)', '한 칸 전 (전체)'),
      ctx.metric('Two back (full)', '두 칸 전 (전체)')];
    let last;
    function set(s) {
      if (!validContext(s)) return false;
      field.value = s.word;
      cursor.max = s.word.length;
      cursor.value = s.position;
      render();
    }
    function render() {
      const word = field.value.toUpperCase(), valid = validHistory(word);
      const share = root.querySelector('.al-share-button');
      if (share) share.disabled = !valid;
      cursor.disabled = !valid || word.length === 1;
      field.setAttribute('aria-invalid', String(!valid));
      presets.forEach(p => p.button.setAttribute('aria-pressed', String(word === p.word)));
      if (!valid) {
        totals.forEach(out => { out.textContent = '-'; });
        ctx.view.replaceChildren();
        ctx.status.textContent = text('Use 1-24 letters A or B.', 'A와 B만 써서 1~24자를 입력하세요.');
        return;
      }
      cursor.max = word.length;
      const pos = +cursor.value, rows = contextCosts(word);
      last = { word, position: pos };
      // Scale to the message length, never to its contents or the cursor.
      // The first letter costs 1 bit; no later one costs more than -log₂(0.1).
      const x = i => 44 + i * 375 / word.length;
      const limit = 1 + (word.length - 1) * Math.log2(10);
      const step = Math.ceil(limit / 5);
      const title = text('Cumulative ideal length (bits)', '지금까지 더한 이상적인 부호 길이 (bit)');
      const g = chart(ctx, title, 5 * step, [0, step, 2 * step, 3 * step, 4 * step, 5 * step], x);
      g.line(x(pos), 12, x(pos), 203, 'var(--lab-wash)', 15);
      g.line(x(pos), 12, x(pos), 178, muted, 1.25);
      const inks = [muted, blue, gold];
      const heads = [text('Rule', '참고한 위치'), text('Probability', '확률'), text('Here (bit)', '이번 (bit)'), text('So far (bit)', '누적 (bit)')];
      const table = el('table', { class: 'cp-table' }, [
        el('thead', {}, el('tr', {}, heads.map(v => el('th', { scope: 'col' }, v)))),
        el('tbody', {}, rows.map((row, lag) => {
          const here = row[pos - 1];
          totals[lag].textContent = row.at(-1).total.toFixed(3) + ' bit';
          g.trace([[0, 0], ...row.map((point, i) => [i + 1, point.total])], inks[lag], ['4 4', 'none', '10 4'][lag]);
          return el('tr', {}, [
            el('th', { scope: 'row' }, [el('i', { 'aria-hidden': 'true' }), names[lag]]),
            el('td', {}, here.p * 100 + '%'), el('td', {}, here.bits.toFixed(3)), el('td', {}, here.total.toFixed(3))
          ]);
        }))
      ]);
      rows.forEach((row, lag) => g.marker(pos, row[pos - 1].total, inks[lag], 7 - 2 * lag));
      [...word].forEach((symbol, i) => g.label(x(i + 1), 201, symbol, 'middle', i + 1 === pos ? gold : blue));
      const selected = word[pos - 1];
      ctx.view.replaceChildren(
        el('div', { class: 'cp-subhead' }, title),
        g.node,
        el('div', { class: 'cp-axis' }, text('Position ' + pos + ' of ' + word.length + ': ' + selected,
          word.length + '개 중 ' + pos + '번째 기호: ' + selected)),
        table,
        el('div', { class: 'cp-choice' }, rows.slice(1).map((row, i) => {
          const { ref, p } = row[pos - 1];
          const result = ref
            ? ref + ' → ' + selected + ' (' + 100 * p + '%)'
            : text('no reference (50%)', '아직 없음 (50%)');
          return el('div', {}, [names[i + 1] + ': ', el('strong', {}, result)]);
        })));
      ctx.status.textContent = contextExplanation(text, selected, rows[1][pos - 1], rows[2][pos - 1]);
    }
    ctx.onReset(() => { cursor.max = first.length; cursor.value = 3; });
    ctx.onChange(render);
    ctx.stateLink('compression-context', { read: () => last, write: set });
  });
})();
