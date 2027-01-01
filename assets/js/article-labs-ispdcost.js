(function (global) {
  'use strict';

  // All slacks, tolerances and epsilon here are in ps, including TNS.
  function timing(slacks) {
    const clipped = slacks.map(s => Math.min(s, 0));
    return { slacks, wns: Math.min(...clipped), tns: clipped.reduce((a, b) => a + b, 0) };
  }
  function holdBudget(count) {
    const relief = 100 / count;
    const result = timing(Array.from({ length: 50 }, (_, i) => -12 + (i < count ? relief : 0)));
    const cost = (x, tolerance) => Math.max(0, -x - tolerance) / (tolerance + .001) / 3;
    return { ...result, relief, penalty: cost(result.wns, 10) + cost(result.tns, 1000) };
  }
  function editRank(middle) {
    const base = timing([-40, middle, -5]);
    function apply(changes) {
      const after = timing(base.slacks.map((s, i) => s + changes[i]));
      const dw = after.wns - base.wns, dt = after.tns - base.tns;
      // The hand calculation in §10 omits epsilon. Both denominators are nonzero.
      return { ...after, dw, dt, gain: (dw / -base.wns + dt / -base.tns) / 3 };
    }
    return { base, a: apply([20, 0, 0]), b: apply([8, 8, 8]) };
  }
  function runtime(count, seconds, routing, gain) {
    // AES public reference times in seconds. Flow includes all tool time.
    const toolRate = .05 / 83.357, flowRate = .05 / 255.5233;
    const tool = count * seconds, flow = tool + routing;
    const toolCost = tool * toolRate, flowCost = flow * flowRate;
    return { tool, flow, toolCost, flowCost, net: gain - toolCost - flowCost,
      breakEven: (gain - routing * flowRate) / (toolRate + flowRate) };
  }

  function setupComparison({ base, a, b }, text) {
    const w = a.dw - b.dw, t = b.dt - a.dt;
    if (w < 0) return text(
      `B gains ${-w} ps more on WNS and ${t} ps more on TNS.`,
      `B를 적용하면 A보다 WNS는 ${-w} ps, TNS는 ${t} ps 더 좋아집니다.`);
    if (w === 0) return text(
      `The WNS gains tie. B wins by gaining ${t} ps more on TNS.`,
      `WNS 개선 폭은 같습니다. TNS를 ${t} ps 더 개선한 B가 유리합니다.`);
    const difference = `(${w}/${-base.wns} − ${t}/${-base.tns}) / 3 ≈ ${(a.gain - b.gain).toFixed(5)}`;
    return text(
      `A gains ${w} ps more on WNS. B gains ${t} ps more on TNS. Relative to the original deficits, ${w}/${-base.wns} exceeds ${t}/${-base.tns}. With the scene weight, A leads by ${difference} points.`,
      `WNS는 A가 ${w} ps, TNS는 B가 ${t} ps 더 개선합니다. 원래 부족했던 시간을 기준으로 비교하면 WNS에서 A가 앞선 비율(${w}/${-base.wns})이 TNS에서 B가 앞선 비율(${t}/${-base.tns})보다 큽니다. Scene 가중치까지 반영하면 A가 ${difference}점 앞섭니다.`);
  }

  function runtimeLabels(r) {
    const total = (r.toolCost + r.flowCost).toFixed(5);
    const tool = r.toolCost.toFixed(5), flow = r.flowCost.toFixed(5);
    return { total, tool, flow, breakEven: r.breakEven.toFixed(2),
      roundedApart: (Number(tool) + Number(flow)).toFixed(5) !== total };
  }

  if (typeof module === 'object' && module.exports) module.exports = {
    holdBudget, editRank, setupComparison, runtime, runtimeLabels
  };
  if (!global.ArticleLabs) return;

  const signed = n => (n > 0 ? '+' : '') + String(n).replace('-', '−');
  const points = n => (n > 0 ? '+' : '') + n.toFixed(5).replace('-', '−');
  const pct = x => (100 * x) + '%';

  // Sliders and presets share one source of truth, including reset and URL restore.
  function experiment(ctx, specs, presets, draw) {
    ctx.root.classList.add('ispd-cost');
    const controls = specs.map(([name, en, ko, min, max, value, step = 1]) => {
      const input = ctx.control(en, ko, { min, max, step, value });
      input.setAttribute('data-ispd-control', name);
      return input;
    });
    const read = () => Object.fromEntries(controls.map((field, i) => [specs[i][0], Number(field.value)]));
    const buttons = presets.map(([name, label, values]) => {
      const button = ctx.button(label, label, () => {
        controls.forEach((input, i) => { input.value = values[i]; });
        render();
      });
      button.setAttribute('data-ispd-preset', name);
      return button;
    });
    function render() {
      const values = controls.map(c => Number(c.value));
      buttons.forEach((button, i) => button.setAttribute('aria-pressed',
        String(presets[i][2].every((v, j) => v === values[j]))));
      draw(...values);
      // Preserve the explanation when the shared link control posts a notice.
      ctx.view.append(ctx.el('p', { class: 'al-status ispd-reading', role: 'status' }, ctx.status.textContent));
      ctx.status.textContent = '';
    }
    ctx.onChange(render);
    ctx.stateLink(ctx.root.dataset.articleLab, {
      read, write(state) {
        if (!state || typeof state !== 'object' || Array.isArray(state) ||
            Object.keys(state).length !== specs.length ||
            !specs.every(([name, , , min, max, , step = 1]) => {
              const v = state[name], index = (v - min) / step;
              return Number.isFinite(v) && v >= min && v <= max && Math.abs(index - Math.round(index)) < 1e-9;
            })) return false;
        controls.forEach((input, i) => { input.value = state[specs[i][0]]; });
        render();
      }
    });
  }

  function heading(ctx, label, value) {
    return ctx.el('div', { class: 'ic-heading' }, [label, ctx.el('strong', {}, value)]);
  }
  function ticks(ctx, values) {
    return ctx.el('div', { class: 'ic-ticks', 'aria-hidden': 'true' },
      values.map(value => ctx.el('span', {}, value)));
  }
  function explanation(ctx, en, ko) {
    // Keep the explanation visible even when copying settings replaces the status text.
    return ctx.el('div', { class: 'ic-explain' }, ctx.text(en, ko));
  }

  global.ArticleLabs.register('ispd-hold-budget', ctx => {
    const { text, el, svg } = ctx;
    const wns = ctx.metric('Hold WNS', 'Hold WNS'), tns = ctx.metric('Hold TNS', 'Hold TNS');
    const penalty = ctx.metric('Penalty (× 1/3)', '감점 (× 1/3)');
    const counts = [10, 20, 25, 50];
    const allocation = n => n + ' × ' + ctx.format(100 / n, 2) + ' ps';
    experiment(ctx, [['count', 'Endpoints to improve', '개선할 endpoint 수', 10, 50, 10]],
      counts.map(n => ['n' + n, allocation(n), [n]]), n => {
        const r = holdBudget(n);
        wns.textContent = signed(r.wns) + ' ps';
        tns.textContent = signed(Math.round(r.tns)) + ' ps';
        penalty.textContent = r.penalty.toFixed(5);
        const chart = svg('svg', { width: '100%', height: 144, 'aria-hidden': 'true' });
        const y = v => 132 - 10 * v;
        r.slacks.forEach((slack, i) => {
          const bar = (lo, hi, cls) => chart.append(svg('rect', { x: pct((i + .11) / 50),
            y: y(hi), width: '1.56%', height: 10 * (hi - lo), class: cls }));
          if (slack > -12) bar(-slack, 12, 'ic-track');
          bar(0, Math.min(10, -slack), 'ic-blue');
          if (slack < -10) bar(10, -slack, 'ic-loss');
        });
        chart.append(svg('line', { x1: 0, x2: '100%', y1: y(10), y2: y(10), class: 'ic-threshold' }));
        const axis = el('div', { class: 'ic-vertical', 'aria-hidden': 'true' },
          [12, 10, 5, 0].map(v => el('span', { style: 'top:' + y(v) + 'px' }, v)));
        const each = ctx.format(r.relief, 2);
        const exact = Math.abs(Number(each) - r.relief) < 1e-9;
        const description = text(
          `Each endpoint starts 12 ps short. The first ${n} gain ${exact ? '' : 'about '}${each} ps each. The dashed line marks the 10 ps WNS allowance.`,
          `처음에는 50곳 모두 hold slack이 −12 ps입니다. 왼쪽부터 ${n}곳의 slack을 ${exact ? '' : '약 '}${each} ps씩 늘렸습니다. 점선은 WNS 감점 기준인 10 ps입니다.`);
        ctx.view.replaceChildren(
          heading(ctx, text('Hold deficit (ps)', 'Hold 부족분 (ps)'), allocation(n)),
          el('div', { class: 'ic-hold' }, [axis, chart,
            el('div', { class: 'ic-endpoints' }, [
              el('div', { class: 'ic-index', 'aria-hidden': 'true' },
                [1, 10, 20, 30, 40, 50].map(i => el('span', { style: 'left:' + pct((i - .5) / 50) }, i))),
              'Endpoint'
            ])]),
          el('div', { class: 'ic-key' }, [
            el('span', { class: 'ic-relief' }, text('Recovered', '개선분')),
            el('span', { class: 'ic-remaining' }, text('Up to 10 ps', '10 ps 이내')),
            el('span', { class: 'ic-excess' }, text('Above 10 ps', '10 ps 초과분'))
          ]),
          el('div', {}, description),
          explanation(ctx,
            'In every split, TNS rises from −600 to −500 ps, within the 1,000 ps allowance.',
            '어떻게 나눠도 TNS는 −600 ps에서 −500 ps로 바뀝니다. 두 값 모두 감점 기준인 −1,000 ps보다 높습니다.'));
        ctx.status.textContent = n < 50 ? text(
          `${50 - n} endpoints still miss by 12 ps. Improving just the first ${n} leaves the worst deficit and the ${r.penalty.toFixed(5)}-point penalty unchanged.`,
          `나머지 ${50 - n}곳은 여전히 12 ps가 부족합니다. WNS가 그대로라서 감점도 ${r.penalty.toFixed(5)}점으로 달라지지 않습니다.`) : text(
          'All 50 now miss by exactly 10 ps. The contest deducts no points, but all 50 still fail hold.',
          '50곳 모두 10 ps씩 부족합니다. 대회 점수는 깎이지 않지만 hold를 만족하는 곳은 하나도 없습니다.');
      });
  });

  global.ArticleLabs.register('ispd-edit-rank', ctx => {
    const { text, el, svg } = ctx;
    const gainA = ctx.metric('A: setup gain', 'A: setup 점수');
    const gainB = ctx.metric('B: setup gain', 'B: setup 점수');
    const winner = ctx.metric('Higher gain', '더 유리한 선택');

    // Common horizontal scale for every row, −40 ps to +5 ps.
    function panel(name, base, after) {
      const x = s => pct((s + 40) / 45);
      const rows = after.slacks.map((s, i) => {
        const start = base.slacks[i];
        const chart = svg('svg', { width: '100%', height: 26, 'aria-hidden': 'true' });
        chart.append(svg('rect', { x: x(start), y: 8, width: pct(-start / 45), height: 10, class: 'ic-track' }),
          svg('rect', { x: x(start), y: 8, width: pct((Math.min(s, 0) - start) / 45), height: 10, class: 'ic-blue' }),
          svg('line', { x1: x(0), x2: x(0), y1: 0, y2: 26, class: 'ic-zero' }));
        if (s > 0) chart.append(svg('line', { x1: x(0), x2: x(s), y1: 13, y2: 13, class: 'ic-spare' }));
        if (s === after.wns) {
          const marker = svg('g', { transform: 'translate(-4 0)' });
          marker.append(svg('rect', { x: x(s), y: 9, width: 8, height: 8, class: 'ic-loss' }));
          chart.append(marker);
        } else {
          chart.append(svg('circle', { cx: x(s), cy: 13, r: 4, class: 'ic-dot' }));
        }
        return el('div', { class: 'ic-row' }, [
          el('span', {}, 'D' + (i + 1)), el('span', {}, signed(start)), chart,
          el('span', { class: s === after.wns ? 'ic-worst' : '' }, signed(s))
        ]);
      });
      return el('div', { class: 'ic-panel' }, [
        heading(ctx, name, 'WNS ' + signed(after.wns) + ' ps'),
        ...rows,
        el('div', { class: 'ic-totals' }, [
          el('span', {}, 'ΔWNS ' + signed(after.dw) + ' ps'),
          el('span', {}, 'ΔTNS ' + signed(after.dt) + ' ps')
        ]),
        el('div', { class: 'ic-equation' },
          `(${after.dw}/${-base.wns} + ${after.dt}/${-base.tns}) / 3 ≈ ${after.gain.toFixed(5)}`)
      ]);
    }
    experiment(ctx, [['middle', 'Initial D2 slack (ps)', 'D2의 초기 slack (ps)', -40, -10, -38]],
      [['near', 'D2 = −38 ps', [-38]], ['cross', 'D2 = −31 ps', [-31]], ['far', 'D2 = −15 ps', [-15]]], middle => {
        const { base, a, b } = editRank(middle);
        const best = a.gain > b.gain ? 'A' : 'B';
        gainA.textContent = points(a.gain);
        gainB.textContent = points(b.gain);
        winner.textContent = best;
        ctx.view.replaceChildren(
          heading(ctx, text('Slack before → after (ps)', '수정 전 → 수정 후 slack (ps)'), 'TNS₀ ' + signed(base.tns) + ' ps'),
          el('div', { class: 'ic-key' }, [
            el('span', { class: 'ic-remaining' }, text('TNS gain', 'TNS 개선분')),
            el('span', { class: 'ic-excess' }, 'WNS'),
            el('span', { class: 'ic-limit' }, '0 ps')
          ]),
          panel(text('A: +20 ps on D1', 'A: D1만 +20 ps'), base, a),
          panel(text('B: +8 ps each', 'B: 각각 +8 ps'), base, b),
          explanation(ctx,
            'B moves D3 from −5 to +3 ps. Only 5 ps count toward TNS, so B gains 8 + 8 + 5 = 21 ps.',
            'B에서는 D3의 slack이 −5 ps에서 +3 ps가 됩니다. 0 ps를 넘는 3 ps는 빼고 계산하므로 TNS는 8 + 8 + 5 = 21 ps만큼 좋아집니다.'));
        const reason = middle === -40 ? text(
          'D1 and D2 start tied. A fixes half of D1’s deficit but leaves D2 at −40 ps, so WNS does not change.',
          '처음에 D1과 D2의 slack은 모두 −40 ps입니다. A는 D1만 개선하므로 D2가 그대로 남아 WNS가 바뀌지 않습니다.') : middle < -20 ? text(
          `With A, D2 sets WNS at ${signed(middle)} ps. The 20 ps saved on D1 improves WNS by only ${a.dw} ps.`,
          `A를 적용하면 D2의 slack(${signed(middle)} ps)이 WNS가 됩니다. D1에서 20 ps를 줄여도 WNS는 ${a.dw} ps만큼만 좋아집니다.`) : text(
          (middle === -20 ? 'D1 and D2 tie at −20 ps after A.' : 'D1 still sets WNS at −20 ps after A.') + ' A gains the full 20 ps of WNS.',
          (middle === -20 ? 'A를 적용하면 D1과 D2의 slack이 모두 −20 ps입니다.' : 'A를 적용해도 D1의 slack이 −20 ps로 가장 낮습니다.') + ' WNS도 20 ps만큼 좋아집니다.');
        ctx.status.textContent = reason + ' ' + setupComparison({ base, a, b }, text);
      });
  });

  global.ArticleLabs.register('ispd-runtime', ctx => {
    const { text, svg, el } = ctx;
    const net = ctx.metric('ΔQ', 'ΔQ');
    const threshold = ctx.metric('Break-even Δtool', '손익분기점 Δtool');

    function split(first, second, max, labels, limit) {
      const chart = svg('svg', { width: '100%', height: 42, 'aria-hidden': 'true' });
      chart.append(svg('rect', { x: 0, y: 10, width: '100%', height: 22, class: 'ic-track' }),
        svg('rect', { x: 0, y: 10, width: pct(first / max), height: 22, class: 'ic-blue' }),
        svg('rect', { x: pct(first / max), y: 10, width: pct(second / max), height: 22,
          class: limit === undefined ? 'ic-route' : 'ic-gold' }));
      if (limit !== undefined) {
        const x = pct(limit / max);
        chart.append(svg('line', { x1: x, x2: x, y1: 1, y2: 41, class: 'ic-underlay' }),
          svg('line', { x1: x, x2: x, y1: 1, y2: 41, class: 'ic-zero' }));
      }
      return el('div', { class: 'ic-scale' }, [chart, ticks(ctx, labels)]);
    }

    experiment(ctx, [
      ['count', 'Extra updates', '추가 계산 횟수', 1, 5, 2],
      ['seconds', 'Seconds per update', '한 번에 걸리는 시간 (s)', 1, 6, 5],
      ['routing', 'Extra routing time (s)', '추가 routing 시간 (s)', 0, 10, 0],
      ['gain', 'Total assumed ΔQ₀', '예상 ΔQ₀ (전체)', .005, .020, .010, .001]
    ], [
      ['two', '2 × 5 s', [2, 5, 0, .010]],
      ['three', '3 × 5 s', [3, 5, 0, .010]],
      ['route', '2 × 5 s + 5 s routing', [2, 5, 5, .010]]
    ], (count, seconds, routing, gain) => {
      const r = runtime(count, seconds, routing, gain);
      const labels = runtimeLabels(r);
      net.textContent = points(r.net);
      threshold.textContent = labels.breakEven + ' s';
      ctx.view.replaceChildren(
        el('div', {}, text(
          `Suppose ${count} extra timing update${count === 1 ? '' : 's'} on AES improve${count === 1 ? 's' : ''} Q₀ by ${gain.toFixed(3)} in total, not per update.`,
          `AES에서 timing을 ${count}번 더 계산한 덕분에 Q₀가 총 ${gain.toFixed(3)}점 올랐다고 가정합니다. 횟수를 바꿔도 예상 이득은 그대로입니다.`)),
        el('div', { class: 'ic-panel' }, [
          heading(ctx, text('Extra flow time', '늘어난 flow 시간'), r.flow + ' s'),
          split(r.tool, routing, 40, [0, 10, 20, 30, '40 s']),
          el('div', { class: 'ic-key' }, [
            el('span', { class: 'ic-remaining' }, 'Tool: ' + count + ' × ' + seconds + ' s'),
            el('span', { class: 'ic-routing' }, 'Routing: ' + routing + ' s')
          ])
        ]),
        el('div', { class: 'ic-panel' }, [
          heading(ctx, text('Extra cost (points)', '추가 감점'), labels.total),
          split(r.toolCost, r.flowCost, .030, [0, '0.010', '0.020', '0.030'], gain),
          el('div', { class: 'ic-key' }, [
            el('span', { class: 'ic-remaining' }, 'Tool: ' + labels.tool),
            el('span', { class: 'ic-amber' }, 'Flow: ' + labels.flow),
            el('span', { class: 'ic-limit' }, 'ΔQ₀: ' + gain.toFixed(3))
          ]),
          labels.roundedApart ? explanation(ctx,
            'Adding the two rounded costs gives a difference of 0.00001 points. The total uses unrounded values.',
            '두 항목을 더한 뒤 반올림하므로 화면에 표시된 두 값을 더한 결과와 0.00001점 차이가 납니다.') : null
        ]),
        explanation(ctx, routing ?
          `Tool time rises by ${r.tool} s. Flow includes the tool and ${routing} s of extra routing, so the flow term uses ${r.flow} s.` :
          `The extra ${r.tool} s count twice: once against the tool reference (83.357 s) and once against the flow reference (255.5233 s).`,
          routing ?
          `Tool 실행 시간은 ${r.tool}초 늘었습니다. Flow에는 tool 실행 시간과 routing에 더 걸린 ${routing}초가 모두 들어가므로 ${r.flow}초를 기준으로 감점을 계산합니다.` :
          `Tool과 flow가 모두 ${r.tool}초씩 더 걸립니다. Tool은 83.357초, flow는 255.5233초가 기준이어서 같은 시간이라도 감점이 다릅니다.`));
      ctx.status.textContent = r.net > 0 ? text(
        `An extra ${r.tool} s of tool time is below the ${labels.breakEven} s break-even point. After both time charges, the gain is ${r.net.toFixed(5)} points.`,
        `Tool 실행 시간이 ${r.tool}초 늘어도 손익분기점인 ${labels.breakEven}초에는 못 미칩니다. 시간에 따른 감점을 모두 빼도 ${r.net.toFixed(5)}점이 남습니다.`) : text(
        `The tool takes ${r.tool} extra seconds, above the ${labels.breakEven} s break-even point. The score drops by ${(-r.net).toFixed(5)} points.`,
        `Tool 실행 시간이 ${r.tool}초 늘어 손익분기점인 ${labels.breakEven}초를 넘습니다. 점수는 오히려 ${(-r.net).toFixed(5)}점 떨어집니다.`);
    });
  });
})(typeof globalThis !== 'undefined' ? globalThis : this);
