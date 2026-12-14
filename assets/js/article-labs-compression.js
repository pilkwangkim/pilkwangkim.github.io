/* Fixed source, adjustable forecast; exact integer intervals for 1–8 letters. */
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
    if (!validMessage(message)) throw new RangeError('Use 1–8 letters A–D');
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

  if (typeof module === 'object' && module.exports) module.exports = { cost, encode, decode, validForecast, validWalk };
  if (typeof window === 'undefined') return;

  const labs = window.ArticleLabs;
  labs.register('compression-cost', ctx => {
    const { root, text, el, plot, format, metric } = ctx;
    root.classList.add('cp-lab', 'cp-cost');
    const a = ctx.control('Q(A) in %', 'Q(A) (%)', { min: 1, max: 99, step: 1, value: 50 });
    const split = ctx.control('B : C : D', 'B : C : D', {
      type: 'select', options: splits.map(value => ({ value })), value: splits[0]
    });
    const presets = [
      ['Match P', 'P와 일치', 50], ['Uniform', '균등', 25],
      ['Swap A/B', 'A·B 교환', 25], ['4:3:2:1', '4:3:2:1', 40]
    ].map(([en, ko, level], i) => ({
      level, button: ctx.button(en, ko, () => set({ a: level, split: splits[i] }))
    }));
    const h = metric('H(P)', 'H(P)');
    const cross = metric('H(P, Q)', 'H(P, Q)');
    const extra = metric('KL · extra per symbol', 'KL · 기호당 추가 길이');
    const total = metric('ABACABAD · ideal bits', 'ABACABAD · 이상적인 길이');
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
        xLabel: 'Q(A) (%)', yLabel: text('H(P, Q) · bits per symbol', 'H(P, Q) · 기호당 bit 수'),
        series: [{ color: 'gold', dash: true, points: [[0, m.h], [100, m.h]] }, { color: 'blue', points: curve }],
        markers: [{ x: s.a, y: m.cross, color: 'blue', label: s.a + '% · ' + format(m.cross) + ' bit' }]
      });
      const head = [text('Symbol', '기호'), 'P', 'Q', '−log₂ Q', text('Bits × count', 'bit × 횟수')];
      const table = el('table', { class: 'cp-table' }, [
        el('thead', {}, el('tr', {}, head.map(v => el('th', { scope: 'col' }, v)))),
        el('tbody', {}, counts.map((count, i) => el('tr', {}, [
          el('th', { scope: 'row' }, symbols[i]),
          el('td', {}, format(count / 8, 3)), el('td', {}, format(m.q[i], 4)),
          el('td', {}, format(m.terms[i] / count, 3)),
          el('td', {}, format(m.terms[i], 3))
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
        text(' every time · ', ' 선택 시 정답 '), el('strong', {}, correct + '/8'),
        text(' correct', '')
      ]));
      ctx.status.textContent = text(
        'The dashed line is H(P). Change Q(A) while keeping the B:C:D ratio fixed. Ties go to the first letter.',
        '점선은 H(P)입니다. B:C:D 비율은 그대로 두고 Q(A)를 바꿔 보세요. 확률이 가장 높은 기호가 여럿이면 알파벳 순으로 첫 기호를 고릅니다.'
      );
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

  labs.register('compression-interval', ctx => {
    const { root, text, el, format, metric } = ctx;
    root.classList.add('cp-lab', 'cp-interval');
    const field = ctx.control('Message · A–D', '메시지 · A–D', { type: 'text', value: 'ABAC' });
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
    const count = metric('Step', '단계');
    const ideal = metric('Ideal bits so far', '지금까지의 이상적인 길이');
    const length = metric('Full message · payload', '전체 메시지 · 부호 길이');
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
      if (!valid) {
        count.textContent = ideal.textContent = length.textContent = '—';
        ctx.view.replaceChildren();
        ctx.status.textContent = text('Enter 1–8 letters using only A, B, C and D.', 'A, B, C, D만 써서 1~8자를 입력하세요.');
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
      count.textContent = step + ' / ' + word.length;
      ideal.textContent = format(-Math.log2(ratio(current.hi - current.lo, current.scale)), 5) + ' bit';
      length.textContent = encoded.bits.length + ' bit';
      const label = value => el('div', { class: 'cp-numbers' }, value);
      ctx.view.replaceChildren(
        progress,
        label(intervalLabel(parent)),
        rail(parent, step ? sequence[step - 1] : '', pin),
        step ? el('div', { class: 'cp-zoom' }, ['↓ ', sequence[step - 1], ' · ', intervalLabel(current)]) :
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
        ...(done ? [el('div', { class: 'cp-choice' }, [
          text('Decoded ', '복호화 결과 '), el('strong', {}, decoded.message),
          text(' · exact match', ' · 원문과 일치')
        ])] : [])
      );
      ctx.status.textContent = decoding
        ? text('The mark is the midpoint of the binary interval. Read the symbol under it, then zoom in.',
          '표시점은 이진 눈금에서 고른 칸의 중점입니다. 이 점이 어느 칸에 있는지 확인하고, 그 칸의 기호를 읽은 뒤 칸을 확대합니다.')
        : text('Read left to right. The four widths are 40%, 30%, 20% and 10% of the interval above.',
          '위 구간을 왼쪽부터 40%, 30%, 20%, 10%로 나눕니다. 선택한 칸이 다음 단계의 전체 구간입니다.');
    }
    field.addEventListener('input', restart);
    mode.addEventListener('change', restart);
    mode.addEventListener('input', restart);
    ctx.onReset(restart);
    ctx.onChange(render);
    ctx.stateLink('compression-interval', { read, write: set });
  });
})();
