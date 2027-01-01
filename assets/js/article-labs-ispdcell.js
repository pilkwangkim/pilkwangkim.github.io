(function (global) {
  'use strict';

  // Delays are in ps. Use the article's rounded arc savings as inputs; all
  // allowed settings give exact hundredths. Round before checking equality.
  const ps2 = n => Number(n.toFixed(2));
  const savings = { BC: 2.12, TC: 3.50, WC: 5.34 }; // TC is illustrative.
  function bufferDelay(wire, position, extra) {
    const p = position / 100;
    const first = ps2(wire * p * p);
    const last = ps2(wire * (1 - p) ** 2);
    const saved = ps2(wire - first - last);
    return { first, last, saved, total: ps2(first + extra + last), delta: ps2(extra - saved) };
  }

  function corners(vt, required) {
    return Object.entries({ BC: 73, TC: 85, WC: 93 }).map(([name, rvt]) => {
      const lvt = ps2(rvt - savings[name]);
      const arrival = vt === 'LVT' ? lvt : rvt;
      return { name, rvt, lvt, arrival, slack: ps2(arrival - required) };
    });
  }

  function trial(vt, initialHold, otherTns) {
    const setup = vt === 'LVT' ? ps2(-4 + savings.WC) : -4;
    const hold = vt === 'LVT' ? ps2(initialHold - savings.BC) : initialHold;
    const wns = Math.min(-8, hold);
    const tns = ps2(otherTns + Math.min(0, hold));
    const excess = Math.max(0, ps2(-tns - 1000));
    return { setup, hold, wns, tns, excess, violation: hold < 0, rollback: excess > 0 || wns < -10 };
  }

  if (typeof module === 'object' && module.exports) module.exports = { bufferDelay, corners, trial };
  if (!global.ArticleLabs) return;

  const signed = n => (n > 0 ? '+' : '') + String(n).replace('-', '−');
  const pick = (value, choices) => ({ type: 'select', value, options: choices.map(([key, en, ko]) => ({ value: key, en, ko })) });
  const vtChoice = value => pick(value, [['RVT'], ['LVT']]);
  function settings(ctx, specs, draw) {
    // The shared link button uses the live status for copy/restore notices.
    // Keep the explanation with the plot so a notice cannot erase it.
    function render(state) {
      draw(state);
      ctx.view.append(ctx.el('p', { class: 'al-status ispd-reading', role: 'status' }, ctx.status.textContent));
      ctx.status.textContent = '';
    }
    ctx.root.classList.add('ic-lab');
    const fields = Object.entries(specs).map(([key, [en, ko, config]]) => {
      const input = ctx.control(en, ko, config);
      input.setAttribute('data-ispd-control', key);
      return { key, input, config };
    });
    const read = () => Object.fromEntries(fields.map(({ key, input, config }) =>
      [key, config.type === 'select' ? input.value : Number(input.value)]));
    ctx.stateLink(ctx.root.dataset.articleLab, {
      read,
      write(state) {
        if (!state || !fields.every(({ key, config }) => {
          const n = state[key];
          if (config.type === 'select') return config.options.some(o => o.value === n);
          const step = (n - config.min) / config.step;
          return Number.isFinite(n) && n >= config.min && n <= config.max && Math.abs(step - Math.round(step)) < 1e-7;
        })) return false;
        fields.forEach(({ key, input }) => { input.value = state[key]; });
        render(read());
        return true;
      }
    });
    ctx.onChange(() => render(read()));
  }

  // Stable 320-unit plotting frames keep all labels outside moving geometry.
  const ink = 'currentColor', muted = 'var(--al-muted)', wireInk = 'var(--ic-wire)', cellInk = 'var(--ic-cell)';
  const resultInk = slack => slack < 0 ? 'var(--ic-late)' : 'var(--ic-pass)';
  function drawing(ctx, height, description) {
    const { svg } = ctx;
    const chart = svg('svg', { viewBox: '0 0 320 ' + height, class: 'ic-chart', role: 'img', 'aria-label': description });
    function add(tag, attrs, value) { chart.append(svg(tag, attrs, value)); }
    const path = (d, stroke = ink, width = 1.5, extra = {}) =>
      add('path', { d, fill: 'none', stroke, 'stroke-width': width, 'stroke-linejoin': 'round', ...extra });
    const label = (x, y, value, anchor = 'middle', fill = ink, weight = 500) =>
      add('text', { x, y, 'text-anchor': anchor, 'font-weight': weight, fill }, value);
    const rect = (x, y, width, h, fill, opacity = 1) => add('rect', { x, y, width, height: h, fill, opacity });
    const dot = (cx, cy, fill) => add('circle', { cx, cy, r: 4.5, fill, stroke: 'var(--ic-bg)', 'stroke-width': 1.5 });
    return { chart, add, path, label, rect, dot };
  }

  global.ArticleLabs.register('ispd-buffer', ctx => {
    const { text, el } = ctx;
    settings(ctx, {
      wire: ['Wire alone', '기존 wire delay', pick('60', [['60', 'Long: 60 ps', '긴 배선: 60 ps'], ['24', 'Short: 24 ps', '짧은 배선: 24 ps']])],
      position: ['Position (%)', 'Buffer 위치 (%)', { min: 10, max: 90, step: 5, value: 50 }],
      extra: ['Added cost (ps)', '추가 지연 (ps)', { min: 10, max: 30, step: 1, value: 20 }]
    }, ({ wire, position, extra }) => {
      const w = Number(wire);
      const r = bufferDelay(w, position, extra);
      const x = p => 33 + 2.62 * p;
      const y = t => 184 - 1.55 * t;
      const site = x(position);
      const { chart, path, label, rect, dot } = drawing(ctx, 291, text(
        'Buffer at ' + position + '% from the driver. Delay falls toward the midpoint. At this site: ' + r.total + ' ps.',
        'Driver에서 배선 길이의 ' + position + '% 지점에 buffer가 있습니다. 중앙에 가까울수록 지연이 짧아지며 이 위치에서는 ' + r.total + ' ps입니다.'));
      // The triangle follows the same position coordinate as the point below it.
      label(33, 14, 'Driver', 'start');
      label(295, 14, 'Load', 'end');
      path('M33 25v12M33 31H' + (site - 11) + 'M' + (site + 11) + ' 31H295M295 25v12', wireInk, 2.5);
      path('M' + (site - 11) + ' 20l22 11-22 11Z', cellInk, 2, { fill: cellInk });
      label(25, 45, 'ps', 'end', muted);
      for (let t = 0; t <= 80; t += 20) {
        path('M33 ' + y(t) + 'H295', muted, 1, { opacity: .25 });
        label(25, y(t) + 5, t, 'end', muted);
      }
      path('M33 ' + y(w) + 'H295', ink, 1.5, { 'stroke-dasharray': '5 4' });
      path('M' + site + ' 43V184', cellInk, 1.3, { 'stroke-dasharray': '3 3' });
      // Only legal slider positions are shown. The full wire remains the 0-100% reference.
      path(Array.from({ length: 17 }, (_, i) => {
        const p = 10 + 5 * i;
        return (i ? 'L' : 'M') + x(p) + ' ' + y(bufferDelay(w, p, extra).total);
      }).join(''), wireInk, 2.75);
      dot(site, y(r.total), cellInk);
      for (const p of [0, 25, 50, 75, 100]) {
        path('M' + x(p) + ' 184v5', muted);
        label(x(p), 209, p + '%', 'middle', muted);
      }
      // The second plot uses delay, not position, on the horizontal axis.
      const unit = 262 / 80;
      label(33, 230, text('Total delay', '전체 지연'), 'start', ink, 650);
      label(295, 230, r.total + ' ps', 'end', wireInk, 700);
      rect(33, 240, 262, 16, muted, .12);
      rect(33, 240, r.first * unit, 16, wireInk);
      rect(33 + r.first * unit, 240, extra * unit, 16, cellInk);
      rect(33 + (r.first + extra) * unit, 240, r.last * unit, 16, wireInk);
      path('M' + (33 + unit * w) + ' 235v26', ink, 1.7, { 'stroke-dasharray': '4 3' });
      for (const t of [0, 20, 40, 60, 80]) label(33 + t * unit, 277, t === 80 ? '80 ps' : t, 'middle', muted);
      ctx.view.replaceChildren(
        el('div', { class: 'ic-key' }, [
          el('span', { class: 'ic-solid' }, text('With buffer', 'Buffer 추가 후')),
          el('span', { class: 'ic-dashed' }, text('Original: ', '기존 배선: ') + w + ' ps')
        ]),
        chart,
        el('div', { class: 'ic-sum' }, [
          el('span', {}, [text('Wire 1', '첫 구간'), el('strong', {}, r.first + ' ps')]),
          el('span', {}, [text('Buffer + load', '추가 지연'), el('strong', {}, extra + ' ps')]),
          el('span', {}, [text('Wire 2', '둘째 구간'), el('strong', {}, r.last + ' ps')])
        ])
      );
      ctx.status.textContent = text(
        'At ' + position + '%, splitting the wire saves ' + r.saved + ' ps. The buffer and load change cost ' + extra + ' ps. ',
        position + '% 지점에서 배선을 나누면 지연이 ' + r.saved + ' ps 줄지만, buffer와 부하 변화로 ' + extra + ' ps가 더 걸립니다. ') +
        (r.delta < 0 ? text('The signal arrives ' + -r.delta + ' ps earlier.', '결국 신호가 ' + -r.delta + ' ps 일찍 도착합니다.') :
          r.delta > 0 ? text('The signal arrives ' + r.delta + ' ps later.', '결국 신호가 ' + r.delta + ' ps 늦게 도착합니다.') :
            text('The arrival time is unchanged.', '두 효과가 상쇄되어 도착 시각이 그대로입니다.'));
    });
  });

  global.ArticleLabs.register('ispd-corners', ctx => {
    const { text, el } = ctx;
    settings(ctx, {
      vt: ['NAND on the path', '경로상의 NAND', vtChoice('RVT')],
      required: ['Hold limit (ps)', 'Hold 기준 시각 (ps)', { min: 70, max: 90, step: 1, value: 75 }]
    }, ({ vt, required }) => {
      const rows = corners(vt, required);
      const worst = rows.reduce((a, b) => a.slack < b.slack ? a : b);
      const misses = rows.filter(r => r.slack < 0).map(r => r.name);
      const other = vt === 'RVT' ? 'LVT' : 'RVT';
      const x = t => 18 + (t - 68) * 10.2;
      const { chart, path, label, rect, dot } = drawing(ctx, 262, text(
        vt + ' arrivals at F/D with a hold limit of ' + required + ' ps. ',
        'F/D에서 ' + vt + '를 쓸 때 도착 시각입니다. Hold 기준 시각은 ' + required + ' ps입니다. ') +
        rows.map(r => r.name + ': ' + r.arrival + ' ps, slack ' + signed(r.slack) + ' ps').join('. '));
      rows.forEach(({ name, arrival, rvt, lvt, slack }, i) => {
        const top = 32 + i * 73, color = resultInk(slack);
        label(8, top - 13, name, 'start', ink, 700);
        label(48, top - 13, arrival + ' ps', 'start');
        label(311, top - 13, 'Hold ' + signed(slack) + ' ps', 'end', color, 700);
        rect(18, top - 3, x(required) - 18, 35, 'var(--ic-late)', .09);
        for (let t = 70; t <= 95; t += 5) {
          path('M' + x(t) + ' ' + (top - 3) + 'v35', muted, 1, { opacity: .24 });
        }
        const edge = t => 'M18 ' + (top + 26) + 'H' + x(t) + 'v-24H304';
        path(edge(other === 'RVT' ? rvt : lvt), muted, 2, { 'stroke-dasharray': '4 3' });
        path(edge(arrival), wireInk, 2.7);
        path('M' + x(required) + ' ' + (top - 6) + 'v41', ink, 1.6, { 'stroke-dasharray': '4 3' });
        dot(x(arrival), top + 14, color);
      });
      for (let t = 70; t <= 95; t += 5) label(x(t), 232, t, 'middle', muted);
      label(160, 253, text('Time from launch (ps)', 'Launch 이후 시간 (ps)'));
      ctx.view.replaceChildren(
        el('div', { class: 'ic-key' }, [
          el('span', { class: 'ic-solid' }, vt),
          el('span', { class: 'ic-dashed' }, other),
          el('span', { class: 'ic-limit' }, 'Hold: ' + required + ' ps')
        ]),
        chart,
        el('div', { class: 'ic-note' }, text(
          'LVT advances the edge by 2.12 ps at BC, 3.50 ps at TC (assumed) and 5.34 ps at WC. All other delays stay fixed.',
          'RVT를 LVT로 바꾸면 BC에서는 2.12 ps, WC에서는 5.34 ps 일찍 도착합니다. TC에서는 3.50 ps 빨라진다고 가정합니다. 다른 구간의 지연은 그대로입니다.'))
      );
      const outcome = misses.length ? text(
        'Hold fails at ' + misses.join(', ') + '. ', misses.join(', ') + '에서 hold 위반이 생깁니다. ') :
        text('All three corners meet hold. ', '세 corner 모두 hold를 만족합니다. ');
      ctx.status.textContent = outcome + text(
        'At ' + worst.name + ' the signal arrives first, leaving the least slack: ',
        '신호가 가장 일찍 도착하는 ' + worst.name + '의 hold slack이 가장 작습니다. ') +
        worst.arrival + ' − ' + required + ' = ' + signed(worst.slack) + ' ps. ' +
        (vt === 'LVT' ? text('An earlier edge leaves less time to keep the old value.', '신호가 일찍 바뀐 만큼 이전 값을 유지하는 시간도 줄었습니다.') :
          text('Switch to LVT to see what happens to that margin.', 'LVT로 바꾸면 이 여유가 어떻게 달라지는지 확인해 보세요.'));
    });
  });

  // A shared NAND. Both branches start at the same net; logic on the upper
  // branch is abstracted, and no branch length purports to be a delay.
  function nand(ctx, vt, r) {
    const { text } = ctx;
    const { chart, path, label, dot, add } = drawing(ctx, 96, text(
      'A falls with B high. The rising output of NAND U feeds S through logic and H directly.',
      'B가 1일 때 A가 0으로 바뀌면 NAND U의 출력이 1이 됩니다. 신호는 logic을 거쳐 S로, 다른 갈래에서는 H로 곧장 전달됩니다.'));
    const gate = vt === 'RVT' ? wireInk : cellInk;
    label(36, 40, 'A ↓', 'end');
    label(36, 64, 'B=1', 'end');
    path('M40 35H58M40 59H58', ink, 2);
    path('M58 24H86a23 23 0 0 1 0 46H58Z', gate, 2.3);
    label(81, 52, 'U', 'middle', gate, 750);
    label(81, 89, vt, 'middle', gate, 700);
    add('circle', { cx: 114, cy: 47, r: 5, stroke: gate, 'stroke-width': 2.3, fill: 'none' });
    path('M119 47H160', ink, 2);
    label(138, 38, 'Y ↑');
    path('M160 47V19H186M241 19H273', resultInk(r.setup), 2.5);
    path('M160 47V77H273', resultInk(r.hold), 2.5);
    add('circle', { cx: 160, cy: 47, r: 3.6, fill: ink });
    add('rect', { x: 186, y: 5, width: 55, height: 28, stroke: muted, 'stroke-width': 1.5, fill: 'none' });
    label(213.5, 24, 'logic');
    for (const [y, pin, slack] of [[19, 'S/D', r.setup], [77, 'H/D', r.hold]]) {
      dot(273, y, resultInk(slack));
      label(317, y + 5, pin, 'end', resultInk(slack), 700);
    }
    return chart;
  }

  function checks(ctx, initialHold, otherTns, r) {
    const { chart, path, label, rect, dot } = drawing(ctx, 211,
      'S: WC setup ' + signed(r.setup) + ' ps. H: BC hold ' + signed(r.hold) + ' ps. BC hold TNS ' + signed(r.tns) + ' ps.');
    const x = slack => 174 + 35 * slack;
    function track(start, end, y, before, now, color) {
      path('M' + start + ' ' + y + 'H' + end, muted, 3, { opacity: .24 });
      path('M' + before + ' ' + y + 'H' + now, color, 4);
      rect(before - 1.1, y - 8, 2.2, 16, ink);
      dot(now, y, color);
    }
    for (const [y, title, before, slack] of [[35, 'S / WC setup', -4, r.setup], [86, 'H / BC hold', initialHold, r.hold]]) {
      label(7, y - 18, title, 'start', ink, 650);
      label(313, y - 18, signed(slack) + ' ps', 'end', resultInk(slack), 700);
      rect(x(-4.5), y - 9, x(0) - x(-4.5), 18, 'var(--ic-late)', .09);
      path('M174 ' + (y - 11) + 'v22', muted, 1.5, { 'stroke-dasharray': '3 2' });
      track(x(-4.5), x(3.5), y, x(before), x(slack), resultInk(slack));
    }
    for (let t = -4; t <= 3; t++) label(x(t), 112, signed(t), 'middle', muted);
    path('M7 123H313', muted, 1, { opacity: .35 });
    label(7, 145, 'BC hold TNS', 'start', ink, 650);
    label(313, 145, signed(r.tns) + ' ps', 'end', resultInk(-r.excess), 700);
    // Two disjoint windows of equal scale show shortfalls near 900 and 1,000 ps.
    const magnitude = v => v < 950 ? 35 + 50 * (v - 900) : 230 + 50 * (v - 1000);
    rect(230, 158, 75, 18, 'var(--ic-late)', .1);
    path('M230 154v26', ink, 1.6, { 'stroke-dasharray': '3 2' });
    const left = -otherTns === 900;
    track(left ? 15 : 155, left ? 115 : 305, 167, magnitude(-otherTns), magnitude(-r.tns), resultInk(-r.excess));
    path(left ? 'M155 167H305' : 'M15 167H115', muted, 3, { opacity: .24 });
    path('M126 174l8-14M136 174l8-14', muted, 1.6);
    for (const t of [900, 901, 999, 1000, 1001]) label(magnitude(t), 193, t, 'middle', t === 1000 ? ink : muted);
    return chart;
  }

  global.ArticleLabs.register('ispd-vt-trial', ctx => {
    const { text, el } = ctx;
    settings(ctx, {
      vt: ['NAND U', 'NAND U', vtChoice('LVT')],
      hold: ['Initial H slack (ps)', '교체 전 H 여유 (ps)', { min: 1, max: 3, step: .01, value: 1 }],
      others: ['BC hold TNS without H', 'H를 뺀 BC hold TNS', pick('-900', [['-900', '−900 ps'], ['-999.5', '−999.50 ps']])]
    }, ({ vt, hold, others }) => {
      const otherTns = Number(others);
      const r = trial(vt, hold, otherTns);
      ctx.view.replaceChildren(
        nand(ctx, vt, r),
        el('div', { class: 'ic-key' }, [
          el('span', { class: 'ic-start' }, text('Before (RVT)', '교체 전 (RVT)')),
          el('span', { class: 'ic-point' }, text('Selected: ', '선택: ') + vt)
        ]),
        checks(ctx, hold, otherTns, r),
        el('div', { class: 'ic-note' }, text(
          'The bottom axis shows |TNS| in ps with a gap. The dashed line marks 1,000 ps. BC hold WNS stays at −8 ps, inside the 10 ps limit.',
          '아래 눈금은 |TNS| (ps)입니다. 중간 구간은 생략했고, 점선은 허용치인 1,000 ps입니다. BC hold WNS는 −8 ps 그대로여서 10 ps를 넘지 않습니다.'))
      );
      const headroom = ps2(1000 + otherTns);
      const budget = text(
        'The other endpoints leave ' + headroom + ' ps before |TNS| reaches its limit. ',
        'H를 제외하면 |TNS|가 허용치에 도달하기까지 ' + headroom + ' ps의 여유가 있습니다. ');
      if (vt === 'RVT') {
        ctx.status.textContent = text(
          'S misses setup by 4 ps. H has ' + hold + ' ps of hold slack. LVT would reduce it by 2.12 ps. ',
          'S에서는 setup에 4 ps가 모자랍니다. H의 hold 여유는 ' + hold + ' ps입니다. LVT로 바꾸면 이 여유가 2.12 ps 줄어듭니다. ') + budget;
      } else if (!r.violation) {
        ctx.status.textContent = text(
          'S meets setup. H still meets hold: ' + hold + ' − 2.12 = ' + r.hold + ' ps. BC hold TNS stays at ' + signed(otherTns) + ' ps. Check the other paths and scenes.',
          'S는 setup을 만족합니다. H의 hold slack도 ' + hold + ' − 2.12 = ' + r.hold + ' ps로 음수가 아니므로 BC hold TNS는 ' + signed(otherTns) + ' ps 그대로입니다. 다른 경로와 scene도 확인해야 합니다.');
      } else {
        ctx.status.textContent = text(
          'S meets setup, but H now misses hold by ' + -r.hold + ' ps. ',
          'S는 setup을 만족하지만 H에서는 hold에 ' + -r.hold + ' ps가 모자랍니다. ') +
          (r.rollback ? text(
            '|TNS| exceeds 1,000 ps by ' + r.excess + ' ps. The hold penalty rises, so this trial rule rolls back the swap.',
            '|TNS|가 1,000 ps를 ' + r.excess + ' ps만큼 초과해 hold 감점이 늘어납니다. 이 실험의 기준대로라면 교체를 취소합니다.') :
            text('The shortfall rises to ' + -r.tns + ' ps, still within 1,000 ps. No extra hold penalty here. Continue the other checks.',
              '위반 폭의 합은 ' + -r.tns + ' ps로 늘었지만 1,000 ps 이내라 이 scene의 hold 감점은 그대로입니다. 다른 조건도 확인해야 합니다.'));
      }
    });
  });
})(typeof globalThis !== 'undefined' ? globalThis : this);
