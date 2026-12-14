/* Inspect the recorded next-token probabilities, keeping all three prefixes intact. */
(function () {
  'use strict';

  function validState(samples, state) {
    return !!state && (state.lang === 'en' || state.lang === 'ko') &&
      Number.isInteger(state.position) && state.position >= 1 && state.position <= samples[state.lang].tokens;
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
    const max = Math.max(...rows.flat());
    const step = max >= 1 || max === 0 ? 1 : 10 ** Math.floor(Math.log10(max));
    const limit = max ? Math.ceil(max / step) * step : 1;
    return { rows, limit };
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
    // The other vocabulary entries keep their mass, even though we only plot two.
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
    return { prefix, gloss, digits, difference, favoured: difference > 0 ? current : old };
  }

  if (typeof module === 'object' && module.exports) module.exports = { validState, tokenSpan, tokenCosts, bits, visible, platformScores };
  if (typeof window === 'undefined') return;

  window.ArticleLabs.register('surprisal-tokens', async ctx => {
    const { samples } = await ctx.fetchJSON('/assets/data/compression/trace.json');
    const { el, text } = ctx;
    const initial = ctx.ko ? 'ko' : 'en';
    let current = initial;
    ctx.root.classList.add('st-lab');
    const language = ctx.control('Announcement', '안내문', {
      type: 'select', value: initial, options: [{ value: 'en', en: 'English' }, { value: 'ko', en: '한국어' }]
    });
    const cursor = ctx.control('Token position', 'token 위치', { min: 1, max: samples[initial].tokens, step: 1, value: 1 });
    ctx.button('First platform 8', '첫 번째 승강장 번호 8', () => {
      cursor.value = String(samples[current].platform.index + 1);
      render();
    });
    const totals = [1, 2, 3].map(n => ctx.metric('Copy ' + n + ' · total bits', n + '번째 줄 합계 (bit)'));

    function select(lang, position) {
      current = lang;
      language.value = lang;
      cursor.max = String(samples[lang].tokens);
      cursor.value = String(position);
    }
    function render() {
      const sample = samples[language.value];
      if (current !== language.value) {
        const atProbe = Number(cursor.value) === samples[current].platform.index + 1;
        select(language.value, atProbe ? sample.platform.index + 1 : 1);
      }
      const index = Number(cursor.value) - 1;
      const piece = sample.pieces[index], probe = index === sample.platform.index;
      const span = tokenSpan(sample, index);
      const { rows, limit } = tokenCosts(sample, index);
      const label = text('Token ', 'token ') + cursor.value + ' / ' + sample.tokens + ' · ID ' + piece.id;
      const byteLabel = piece.bytes === 1
        ? text('UTF-8 byte ', 'UTF-8 byte ') + span.end
        : text('UTF-8 bytes ', 'UTF-8 byte ') + (span.start + 1) + '–' + span.end;
      cursor.setAttribute('aria-valuetext', label + ' · ' + visible(span.selected));
      const chart = rows.map((values, i) => {
        totals[i].textContent = sample.passes[i].bits.toFixed(3);
        return el('div', { class: 'st-copy' }, [
          el('span', { class: 'st-label' }, text('Copy ' + (i + 1), (i + 1) + '번째 줄')),
          el('div', { class: 'st-bars' }, values.map((value, j) =>
            el('div', { class: j ? 'st-row st-alt' : 'st-row' }, [
              probe && el('b', {}, j ? '9' : '8'),
              el('div', { class: 'st-track', 'aria-hidden': 'true' },
                el('span', { style: 'width:' + (100 * value / limit) + '%' })),
              el('span', { class: 'st-value' }, bits(value))
            ])
          ))
        ]);
      });
      ctx.view.replaceChildren(
        el('div', { class: 'st-message', lang: current }, [
          span.before, el('mark', {}, visible(span.selected)), span.after
        ]),
        el('div', { class: 'st-reference' }, [
          el('span', {}, label),
          el('span', {}, byteLabel)
        ]),
        el('div', { class: 'st-reference' }, [
          el('strong', {}, text('Token surprisal', 'token별 surprisal')),
          el('span', {}, '0–' + Number(limit.toPrecision(4)) + text(' bits', ' bit'))
        ]),
        ...chart
      );
      if (probe) {
        ctx.status.textContent = text(
          '8 is the original digit. The model scored 9 (ID ' + sample.platform.alternate_id + ') after the same prefix. Only 8 contributes to the totals.',
          '원문의 8 대신 9(ID ' + sample.platform.alternate_id + ')가 올 때의 부호 길이도 계산했습니다. 합계에는 원래 숫자인 8만 반영했습니다.'
        );
      } else if (span.split) {
        ctx.status.textContent = text('The highlight includes a character shared by adjacent tokens.', '강조한 글자 중에는 두 token에 걸쳐 있는 글자도 있습니다.');
      } else {
        ctx.status.textContent = text('␠ marks a space and ↵ a line break in the selected token.', '선택한 token에서 ␠는 공백을, ↵는 줄바꿈을 뜻합니다.');
      }
    }
    ctx.onReset(() => select(initial, 1));
    ctx.onChange(render);
    ctx.stateLink('surprisal-tokens', {
      read: () => ({ lang: current, position: Number(cursor.value) }),
      write: state => {
        if (!validState(samples, state)) return false;
        select(state.lang, state.position);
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
    const costs = [ctx.metric('8 · bits', '8의 부호 길이 (bit)'), ctx.metric('9 · bits', '9의 부호 길이 (bit)')];
    const gap = ctx.metric('Old − current · bits', '이전 − 현재 (bit)');
    const read = () => ({ current: current.value, order: order.value });

    function render() {
      const { prefix, gloss, digits, difference, favoured } = platformScores(cases, read());
      gap.textContent = (difference > 0 ? '+' : '−') + Math.abs(difference).toFixed(3);
      const rows = digits.map(({ digit, percent, cost }, i) => {
        costs[i].textContent = cost.toFixed(3);
        const actual = digit === current.value;
        return el('div', { class: actual ? 'st-row' : 'st-row st-alt' }, [
          el('span', { class: 'st-digit' }, [
            el('b', {}, digit), actual ? text(' · current', ' · 현재') : text(' · old', ' · 이전')
          ]),
          el('div', { class: 'st-track', 'aria-hidden': 'true' },
            el('span', { style: 'width:' + percent + '%' })),
          el('span', { class: 'st-value' }, percent.toFixed(2) + '%')
        ]);
      });
      ctx.view.replaceChildren(
        el('div', { class: 'st-message', lang: 'ko' }, [prefix, el('mark', { 'aria-label': '빈칸' }, '?')]),
        ...(ctx.ko ? [] : [el('div', { class: 'st-gloss' }, gloss)]),
        el('div', { class: 'st-reference' }, [
          el('strong', {}, text('Next-token probability', '다음 token의 확률')), el('span', {}, '0–100%')
        ]),
        ...rows
      );
      const correct = favoured === current.value;
      ctx.status.textContent = text(
        'Of the two digits, the model favours ' + favoured + (correct
          ? ', the current platform.' : ', the old platform. The current one is ' + current.value + '.'),
        '모델은 ' + (correct ? '현재 승강장인 ' : '이전 승강장인 ') + favoured + '번에 더 높은 확률을 줬습니다.' +
          (correct ? '' : ' 현재 승강장은 ' + current.value + '번입니다.')
      );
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
