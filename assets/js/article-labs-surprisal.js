/* Inspect the recorded next-token probabilities, keeping all three prefixes intact. */
(function () {
  'use strict';

  function validState(samples, state) {
    return !!state && (state.lang === 'en' || state.lang === 'ko') &&
      Number.isInteger(state.position) && state.position >= 1 && state.position <= samples[state.lang].tokens &&
      (state.changed === undefined || state.changed === false || (state.changed === true && state.lang === 'ko'));
  }

  function tokenSpan(sample, index) {
    // A token can cut through a UTF-8 character. Highlight the overlapping
    // characters using byte offsets in the original text, never piece.text.
    const start = sample.pieces.slice(0, index).reduce((sum, piece) => sum + piece.bytes, 0);
    const end = start + sample.pieces[index].bytes;
    let before = '', selected = '', after = '', offset = 0, split = false;
    for (const ch of sample.text) {
      const code = ch.codePointAt(0);
      const next = offset + (code < 128 ? 1 : code < 2048 ? 2 : code < 65536 ? 3 : 4);
      if (next <= start) before += ch;
      else if (offset >= end) after += ch;
      else {
        selected += ch;
        if (offset < start || next > end) split = true;
      }
      offset = next;
    }
    if (!selected || end > offset) throw new Error('Invalid token span');
    return { before, selected, after, split, start, end };
  }

  function tokenCosts(sample, index) {
    const rows = sample.passes.map((pass, i) => {
      const entries = [pass.surprisal[index]];
      if (index === sample.platform.index) entries.push(sample.platform.alt_bits[i]);
      return entries;
    });
    if (rows.length !== 3 || rows.flat().some(x => !Number.isFinite(x) || x < 0)) throw new Error('Invalid token costs');
    return { rows, limit: 30 };
  }

  function numbers(sample) {
    return sample.pieces.flatMap((piece, i) => piece.text === '8' ? [i] : []);
  }

  function cumulative(costs) {
    const result = [0];
    for (const value of costs) result.push(result[result.length - 1] + value);
    return result;
  }

  // Alternate scores after a fixed prefix are NOT a replay. For line three
  // use the separate recorded trajectory whenever both numbers change.
  function experiment(samples, change, state) {
    if (!validState(samples, state)) throw new RangeError('Invalid token selection');
    const sample = samples[state.lang], index = state.position - 1;
    const edited = state.changed && change.changed;
    const original = sample.passes[2], costs = edited ? edited.third_surprisal : original.surprisal;
    const text = edited ? edited.text.slice(2 * sample.text.length) : sample.text;
    const span = tokenSpan({ pieces: sample.pieces, text }, index);
    const digit = numbers(sample).indexOf(index);
    const piece = sample.pieces[index];
    const id = edited && digit >= 0 ? sample.platform.alternate_id : piece.id;
    const { rows, limit } = tokenCosts(sample, index);
    if (digit !== 0) rows[2] = [costs[index]];
    const totals = sample.passes.map(pass => pass.bits);
    if (edited) totals[2] = edited.third_bits;
    return {
      index, digit, span, id, rows, limit, totals, selected: costs[index],
      original: cumulative(original.surprisal), running: cumulative(costs),
      codec: edited ? edited.codec : sample.codec,
      modelBits: edited ? edited.total_bits : sample.total.bits
    };
  }

  function bits(value) {
    return value > 0 && value < 0.01 ? String(Number(value.toPrecision(4))) : value.toFixed(4);
  }
  function visible(value) {
    return value.replace(/ /g, '␠').replace(/\n/g, '↵');
  }

  const wordings = [
    { value: 'old_then_current', en: 'Old first', ko: '이전 먼저' },
    { value: 'current_then_old', en: 'Current first', ko: '현재 먼저' },
    { value: 'from_to', en: 'From … to …', ko: '…에서 …으로' }
  ];
  function platformScores(cases, state) {
    const row = state && cases.find(c => c.current === state.current && c.order === state.order);
    if (!row) return null;
    const { current, old, order, prefix, probabilities } = row;
    // The other vocabulary entries keep their mass.
    const digits = ['8', '9'].map(digit => {
      const p = probabilities[digit];
      if (!Number.isFinite(p) || p <= 0 || p >= 1) throw new Error('Invalid platform probability');
      return { digit, percent: 100 * p, cost: -Math.log2(p) };
    });
    const difference = Math.log2(probabilities[current] / probabilities[old]);
    const gloss = {
      old_then_current: 'K742 used to leave from platform ' + old + '. It now leaves from ' + current + '.',
      current_then_old: 'K742 now leaves from platform ' + current + '. It used to leave from ' + old + '.',
      from_to: 'K742’s departure platform has changed from ' + old + ' to ' + current + '.'
    }[order] + ' K742 now leaves from platform __.';
    const remainder = 100 * (1 - probabilities['8'] - probabilities['9']);
    return { prefix, gloss, digits, difference, remainder, old, favoured: difference > 0 ? current : old };
  }

  if (typeof module === 'object' && module.exports) module.exports = {
    validState, tokenSpan, tokenCosts, bits, visible, platformScores, experiment
  };
  if (typeof window === 'undefined') return;

  function section(ctx, heading, value) {
    return ctx.el('div', { class: 'st-reference st-rule' }, [
      ctx.el('strong', {}, heading), ctx.el('span', {}, value)
    ]);
  }

  function packet(ctx, codec, mdl, edited) {
    const { el, text } = ctx;
    const { quantized_bits, packet_bytes, payload_bits, padding_bits, header_bytes } = codec;
    const parts = [header_bytes * 8, payload_bits, padding_bits];
    return el('div', { class: 'st-packet' }, [
      section(ctx, text('All three lines', '세 줄 전체'), packet_bytes + text(' bytes', ' byte')),
      el('div', { class: 'st-sub' }, text(
        'Model: ' + mdl.toFixed(3) + ' bits. Integer grid: ' + quantized_bits.toFixed(3) + ' bits.',
        '모델 확률 기준 ' + mdl.toFixed(3) + ' bit, 정수 눈금 기준 ' + quantized_bits.toFixed(3) + ' bit'
      )),
      el('div', { class: 'st-parts', 'aria-hidden': 'true' }, parts.map((n, i) =>
        el('span', { class: 'st-part-' + i, style: 'width:' + n / (33 * 8) * 100 + '%' })
      )),
      el('div', { class: 'st-key' }, parts.map((n, i) =>
        el('span', {}, [
          el('i', { class: 'st-part-' + i, 'aria-hidden': 'true' }),
          text(['Header', 'Address', 'Padding'][i], ['헤더', '주소', 'Padding'][i]) + ' ' + n + text(' bits', ' bit')
        ])
      )),
      edited && el('div', { class: 'st-sub' }, text(
        '31 → 33 bytes: 13 more address bits and 3 more padding bits.',
        '31 → 33 byte: 주소가 13 bit, padding이 3 bit 늘었습니다.'
      ))
    ]);
  }

  function linePlot(ctx, result, edited) {
    const { text, el, plot } = ctx;
    const { index, original, running } = result;
    const total = running.length - 1, n = index + 1;
    const ticks = total === 34 ? [0, 8, 17, 26, 34] : [0, 7, 14, 21, 28];
    const series = [{ data: original, color: 'blue', label: text('Keep 8', '8번 유지') }];
    if (edited) series.unshift({ data: running, color: 'gold', label: text('Change both to 9', '두 곳 모두 9번') });
    const axisLabel = text('Tokens read on line 3', '셋째 줄에서 읽은 token 수');
    return el('div', { class: 'st-profile' }, [
      section(ctx, text('Line 3 so far', '셋째 줄 누적 길이'), running[n].toFixed(4) + text(' bits', ' bit')),
      plot({
        title: axisLabel + ': ' + n + ', ' + running[n].toFixed(4) + ' bit',
        x: [0, total], xTicks: ticks, y: [0, 16], yTicks: [0, 4, 8, 12, 16], xLabel: axisLabel,
        bands: [{ x0: n - 1, x1: n, color: edited ? 'gold' : 'blue' }],
        series: series.map(({ data, color, label }) => ({
          color, label, dash: edited && color === 'blue', points: data.map((y, x) => [x, y])
        })),
        markers: series.map(({ data, color, label }) => ({
          x: n, y: data[n], color, label: label + ': ' + data[n].toFixed(4) + ' bit'
        }))
      })
    ]);
  }

  window.ArticleLabs.register('surprisal-tokens', async ctx => {
    const [{ samples }, change] = await Promise.all(['trace', 'change'].map(name =>
      ctx.fetchJSON('/assets/data/compression/' + name + '.json')
    ));
    const { el, text } = ctx;
    let current = 'ko';
    ctx.root.classList.add('st-lab', 'st-tokens');
    const language = ctx.control('Announcement', '안내문', {
      type: 'select', value: current, options: [{ value: 'ko', en: '한국어' }, { value: 'en', en: 'English' }]
    });
    const version = ctx.control('Line 3', '셋째 줄', {
      type: 'select', value: '8', options: [
        { value: '8', en: 'Keep 8', ko: '8번 유지' },
        { value: '9', en: 'Change both to 9', ko: '두 곳 모두 9번' }
      ]
    });
    const cursor = ctx.control('Token position', 'token 위치', {
      min: 1, max: samples.ko.tokens, step: 1, value: samples.ko.platform.index + 1
    });
    cursor.closest('.al-control').classList.add('st-slider');
    const jumps = ['First number', 'Second number'].map((label, i) =>
      ctx.button(label, ['첫 번째 번호', '두 번째 번호'][i], () => {
        cursor.value = String(numbers(samples[current])[i] + 1);
        render();
      })
    );
    const totals = [1, 2, 3].map(n => ctx.metric('Line ' + n + ' (bits)', ['첫째', '둘째', '셋째'][n - 1] + ' 줄 (bit)'));

    function select(lang, position, changed) {
      current = lang;
      language.value = lang;
      version.value = changed ? '9' : '8';
      cursor.max = String(samples[lang].tokens);
      cursor.value = String(position);
    }
    const read = () => ({ lang: current, position: Number(cursor.value), changed: version.value === '9' });
    function render() {
      const sample = samples[language.value];
      if (current !== language.value) {
        const i = numbers(samples[current]).indexOf(Number(cursor.value) - 1);
        select(language.value, i < 0 ? 1 : numbers(sample)[i] + 1, false);
      }
      version.disabled = current !== 'ko';
      const state = read(), edited = state.changed;
      const result = experiment(samples, change, state);
      const { id, digit, span, rows, limit, selected, codec, modelBits } = result;
      jumps.forEach((b, i) => b.setAttribute('aria-pressed', String(i === digit)));
      const label = text('Line 3, token ', '셋째 줄 token ') + cursor.value + ' / ' + sample.tokens + ', ID ' + id;
      const byteLabel = 'UTF-8 byte ' + (span.start === span.end - 1 ? span.end : (span.start + 1) + '-' + span.end);
      cursor.setAttribute('aria-valuetext', label + ', ' + visible(span.selected));
      const chart = rows.map((values, i) => {
        totals[i].textContent = result.totals[i].toFixed(3);
        const chosen = edited && i === 2;
        return el('div', { class: 'st-copy' }, [
          el('span', { class: 'st-label' }, text('Line ' + (i + 1), ['첫째', '둘째', '셋째'][i] + ' 줄')),
          el('div', { class: 'st-bars' }, values.map((value, j) => {
            const nine = digit === 0 ? j === 1 : chosen && digit === 1;
            return el('div', { class: 'st-row' + (nine || (chosen && digit < 0) ? ' st-alt' : '') }, [
              digit >= 0 && el('b', { class: chosen === nine ? 'st-chosen' : '' }, nine ? '9' : '8'),
              el('div', { class: 'st-track', 'aria-hidden': 'true' },
                el('span', { style: 'width:' + (100 * value / limit) + '%' })),
              el('span', { class: 'st-value' }, bits(value))
            ]);
          }))
        ]);
      });
      // Keep the main 30-bit ruler. If every bar is tiny, draw a separately
      // labelled 1-bit detail using the same rows, in the same order.
      const detail = rows.every(row => row.length === 1 && row[0] < 1)
        ? [section(ctx, text('Same values, enlarged', '같은 값 확대'), '0-1 bit'),
          ...rows.map(([value], i) => el('div', { class: 'st-row st-zoom' + (edited && i === 2 ? ' st-alt' : '') }, [
            el('span', { class: 'st-label' }, text('Line ' + (i + 1), ['첫째', '둘째', '셋째'][i] + ' 줄')),
            digit === 1 && el('b', { class: 'st-chosen' }, edited && i === 2 ? '9' : '8'),
            el('div', { class: 'st-track', 'aria-hidden': 'true' }, el('span', { style: 'width:' + 100 * value + '%' })),
            el('span', { class: 'st-value' }, bits(value))
          ]))]
        : [];
      ctx.view.replaceChildren(
        el('div', { class: 'st-message', lang: current }, [
          span.before, el('mark', {}, visible(span.selected)), span.after
        ]),
        el('div', { class: 'st-reference' }, [el('span', {}, label), el('span', {}, byteLabel)]),
        section(ctx, text('Token surprisal', 'token별 surprisal'), '0-' + limit + text(' bits', ' bit')),
        ...chart, ...detail,
        el('div', { class: 'st-sub' }, digit === 0 ? text(
          'Both digits follow the same prefix in each pair. Only the boxed digit counts.',
          '각 줄에서 번호 직전까지 읽고 8과 9를 비교했습니다. 테두리 안의 숫자만 합계에 들어갑니다.'
        ) : edited ? text(
          'At this position on line 3, keeping both 8s costs ' + bits(sample.passes[2].surprisal[result.index]) + ' bits.',
          '두 곳 모두 8번으로 안내했을 때 셋째 줄의 같은 자리에는 ' + bits(sample.passes[2].surprisal[result.index]) + ' bit가 들었습니다.'
        ) : text(
          'Each bar shows the cost of the token in that line, including the effect of earlier lines.',
          '각 줄의 같은 위치에서 앞서 읽은 내용에 따라 이 token의 부호 길이가 어떻게 달라졌는지 비교해 보세요.'
        )),
        linePlot(ctx, result, edited), packet(ctx, codec, modelBits, edited)
      );
      if (current === 'en') {
        ctx.status.textContent = text(
          'The English recording repeats all three lines. Select 한국어 to see the platform change.',
          '영어 안내문은 세 줄이 같습니다. 승강장이 바뀐 실험은 한국어를 선택하면 볼 수 있습니다.'
        );
      } else if (digit === 0) {
        ctx.status.textContent = edited ? text(
          'The first 9 costs ' + selected.toFixed(3) + ' bits. Select Second number: the model has now seen the new platform.',
          '처음 나온 9에 ' + selected.toFixed(3) + ' bit가 들었습니다. 두 번째 번호를 눌러 보세요. 이제 모델도 앞에서 9를 한 번 읽었습니다.'
        ) : text(
          'The third 8 at this position costs just ' + bits(selected) + ' bits. Change both numbers on line 3 to 9 and watch the jump at token 8.',
          '셋째 줄에서 첫 번째 8을 보내는 데는 ' + bits(selected) + ' bit밖에 들지 않습니다. 두 곳 모두 9번으로 바꾸면 여덟 번째 token에서 누적 길이가 얼마나 늘어날까요?'
        );
      } else if (digit === 1) {
        const first = edited ? change.changed.digit_bits[0] : change.original.digit_bits[0];
        ctx.status.textContent = text(
          'The two ' + version.value + 's on line 3 cost ' + bits(first) + ' and ' + bits(selected) +
            ' bits. This second score includes the first digit in its context.',
          '셋째 줄에서 첫 번째 번호를 보낼 때는 ' + bits(first) + ' bit, 두 번째는 ' + bits(selected) +
            ' bit가 들었습니다. 두 번째 번호를 예측할 때는 앞에서 읽은 ' + version.value + '도 참고할 수 있습니다.'
        );
      } else {
        ctx.status.textContent = text(
          'Through token ' + state.position + ' on line 3: ' + result.running[state.position].toFixed(4) + ' bits. ' +
            (edited ? 'With both 8s: ' + result.original[state.position].toFixed(4) + ' bits.' : '␠ is a space and ↵ a line break.'),
          '셋째 줄의 ' + state.position + '번째 token까지 더하면 ' + result.running[state.position].toFixed(4) + ' bit입니다. ' +
            (edited ? '8번을 유지했을 때는 ' + result.original[state.position].toFixed(4) + ' bit입니다.' : '␠는 공백, ↵는 줄바꿈입니다.')
        );
      }
    }
    ctx.onReset(() => select('ko', samples.ko.platform.index + 1, false));
    ctx.onChange(render);
    ctx.stateLink('surprisal-tokens', {
      read,
      write: state => {
        if (!validState(samples, state)) return false;
        select(state.lang, state.position, state.changed);
        render();
        return true;
      }
    });
  });
  window.ArticleLabs.register('surprisal-order', async ctx => {
    const { cases } = await ctx.fetchJSON('/assets/data/compression/order.json');
    const { el, text } = ctx;
    ctx.root.classList.add('st-lab', 'st-order');
    const current = ctx.control('Current platform', '현재 승강장', {
      type: 'select', value: '9', options: [{ value: '9' }, { value: '8' }]
    });
    const order = ctx.control('Wording', '안내 문구', {
      type: 'select', value: wordings[0].value, options: wordings
    });
    const costs = [ctx.metric('8 (bits)', '8의 부호 길이 (bit)'), ctx.metric('9 (bits)', '9의 부호 길이 (bit)')];
    const gap = ctx.metric('Old − current (bits)', '이전 − 현재 (bit)');
    const read = () => ({ current: current.value, order: order.value });

    function render() {
      const { prefix, gloss, digits, difference, favoured, old, remainder } = platformScores(cases, read());
      gap.textContent = (difference > 0 ? '+' : '−') + Math.abs(difference).toFixed(3);
      const rows = digits.map(({ digit, percent, cost }, i) => {
        costs[i].textContent = cost.toFixed(3);
        const actual = digit === current.value;
        return el('div', { class: actual ? 'st-row' : 'st-row st-alt' }, [
          el('span', { class: 'st-digit' }, [
            el('b', {}, digit), actual ? text(' (current)', ' (현재)') : text(' (old)', ' (이전)')
          ]),
          el('div', { class: 'st-track', 'aria-hidden': 'true' },
            el('span', { style: 'width:' + percent + '%' })),
          el('span', { class: 'st-value' }, percent.toFixed(2) + '%')
        ]);
      });
      ctx.view.replaceChildren(
        el('div', { class: 'st-message', lang: 'ko' }, [prefix, el('mark', { 'aria-label': '빈칸' }, '?')]),
        ...(ctx.ko ? [] : [el('div', { class: 'st-gloss' }, gloss)]),
        section(ctx, text('Next-token probability', '다음 token의 확률'), '0-100%'),
        ...rows,
        el('div', { class: 'st-row st-rest' }, [
          el('span', { class: 'st-digit' }, text('All others', '나머지 합계')),
          el('div', { class: 'st-track', 'aria-hidden': 'true' },
            el('span', { style: 'width:' + remainder + '%' })),
          el('span', { class: 'st-value' }, remainder.toFixed(2) + '%')
        ])
      );
      const ratio = (2 ** Math.abs(difference)).toFixed(2), now = current.value;
      ctx.status.textContent = {
        old_then_current: text(
          'The last number is the current one, ' + now + '. It is ' + ratio + ' times as likely as ' + old + '. Try “Current first”.',
          '마지막에 나온 번호가 현재 승강장입니다. 모델이 ' + now + '에 매긴 확률은 ' + old + '의 ' + ratio + '배입니다. ‘현재 먼저’를 선택해 보세요.'
        ),
        current_then_old: text(
          'The last number is ' + old + ', but the current number (' + now + ') is still ' + ratio + ' times as likely as ' + old + '.',
          '마지막에 나온 번호는 ' + old + '입니다. 그래도 모델이 현재 번호인 ' + now + '에 매긴 확률은 ' + old + '의 ' + ratio + '배입니다.'
        ),
        from_to: text(
          'The model assigns the old number ' + favoured + ' a probability ' + ratio + ' times that of ' + now + '. The ideal code length for the current number is ' + Math.abs(difference).toFixed(2) + ' bits longer.',
          '모델이 이전 번호인 ' + favoured + '에 매긴 확률은 현재 번호인 ' + now + '의 ' + ratio + '배입니다. 그래서 현재 번호의 이상적인 부호 길이가 ' + Math.abs(difference).toFixed(2) + ' bit 더 깁니다.'
        )
      }[order.value];
    }
    ctx.onChange(render);
    ctx.stateLink('surprisal-order', {
      read, write: state => {
        if (!platformScores(cases, state)) return false;
        current.value = state.current;
        order.value = state.order;
        render();
        return true;
      }
    });
  });
})();
