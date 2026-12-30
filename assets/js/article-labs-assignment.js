/* Small, deterministic assignment experiments. */
(function () {
  'use strict';

  // Tenths keep both the comparison and the verdict exact at the tie.
  function board(b, beta) {
    const points = [[2, 8], [10, b]];
    function plan(person) {
      const alpha = person === 'B' ? 'A' : 'B';
      const a = points[0][alpha === 'A' ? 0 : 1];
      const p = points[1][person === 'A' ? 0 : 1];
      return { alpha, beta: person, a, p, total: a + p };
    }
    const current = plan(beta), swapped = plan(current.alpha);
    const advantage = points.map(([a, b]) => b - a);
    return { points, current, swapped, advantage, gain: swapped.total - current.total };
  }
  function scores(b) {
    const { current, swapped } = board(b, 'A');
    return [current.total, swapped.total];
  }

  function trackCosts(tick) {
    // One tick represents λ = 1/60, so 6λ moves A by exactly one tenth.
    const straight = 2 * Math.abs(40 - tick), cross = 2 * Math.abs(60 - tick);
    return {
      predicted: [tick / 10, (100 - tick) / 10],
      straight: straight / 10, cross: cross / 10,
      best: straight === cross ? 'tie' : straight < cross ? 'straight' : 'cross'
    };
  }

  // Record the alternating tree before and after each potential update.
  // Re-scanning the whole frontier makes the chosen edges explicit for n=3.
  function trace(cost) {
    const u = cost.map(row => Math.min(...row)), v = cost.map(() => 0);
    const match = cost.map(() => -1), frames = [];
    const slack = (i, j) => cost[i][j] - u[i] - v[j];
    for (let root = 0; root < cost.length; root++) {
      const S = [root], T = [], parent = [];
      function emit(event, extra = {}) {
        frames.push({
          event, root, S: S.slice(), T: T.slice(), match: match.slice(),
          u: u.slice(), v: v.slice(), bound: u.concat(v).reduce((a, b) => a + b, 0),
          reduced: cost.map((row, i) => row.map((_, j) => slack(i, j))),
          ...extra
        });
      }
      emit('start');
      for (;;) {
        let delta = Infinity, col, row;
        for (let j = 0; j < cost.length; j++) {
          if (T.includes(j)) continue;
          for (const i of S) {
            if (slack(i, j) < delta) {
              delta = slack(i, j);
              col = j;
              row = i;
            }
          }
        }
        if (delta) {
          for (const i of S) u[i] += delta;
          for (const j of T) v[j] -= delta;
          const fresh = [];
          for (const i of S) {
            for (let j = 0; j < cost.length; j++) {
              if (!T.includes(j) && slack(i, j) === 0) fresh.push([i, j]);
            }
          }
          emit('price', { delta, fresh });
        }
        parent[col] = row;
        const owner = match.indexOf(col);
        if (owner >= 0) {
          S.push(owner);
          T.push(col);
          emit('grow', { row, col, owner });
          continue;
        }
        const path = [];
        for (let j = col; j >= 0; j = match[parent[j]]) path.push([parent[j], j]);
        path.reverse();
        emit('path', { path, col });
        for (const [i, j] of path) match[i] = j;
        S.length = T.length = 0;
        emit('augment', { path, total: match.reduce((sum, j, i) => sum + (j < 0 ? 0 : cost[i][j]), 0) });
        break;
      }
    }
    return frames;
  }

  const matrix = change => [[4, 1, 3], [2, 0, 5], [change ? 1 : 3, 2, 2]];
  function proof(d) {
    const cost = matrix(false), match = [1, 0, 2];
    const u = [1 + d, d, 2], v = [0, 0 - d, 0];
    const reduced = cost.map((row, i) => row.map((c, j) => c - u[i] - v[j]));
    const D = u.concat(v).reduce((sum, value) => sum + value, 0);
    const sum = table => match.reduce((s, j, i) => s + table[i][j], 0);
    const slack = sum(reduced);
    const valid = reduced.every(row => row.every(r => r >= 0));
    return { u, v, reduced, D, slack, match, total: sum(cost), valid, certified: valid && slack === 0 };
  }
  if (typeof module === 'object' && module.exports) module.exports = { trace, matrix, board, scores, trackCosts, proof };
  if (typeof window === 'undefined') return;

  const register = window.ArticleLabs.register;
  const names = 'ABC', fixed = n => (n / 10).toFixed(1);
  const edge = ([i, j]) => `${names[i]}–${j + 1}`;

  register('assignment-board', ctx => {
    const { el, text: t } = ctx;
    let beta = 'B';
    const label = t('Give β to', 'β 담당자');
    const buttons = ['A', 'B'].map(name =>
      ctx.button(name, name, () => { beta = name; render(); }));
    ctx.ui.append(el('div', { class: 'as-choice', role: 'group', 'aria-label': label }, [
      el('span', {}, label), el('div', { class: 'as-options' }, buttons)
    ]));
    const alpha = el('output', { class: 'as-owner', 'aria-label': t('Assigned to α', 'α 담당자') });
    ctx.ui.append(el('div', { class: 'as-auto' }, [
      el('span', {}, t('α goes to', 'α 담당자')), alpha
    ]));
    const slider = ctx.control('B’s score on β', 'B의 β 점수', {
      type: 'range', min: 1, max: 2, step: 0.1, value: 1.4
    });
    function scoreTable({ points, current, advantage }) {
      const header = [t('Task', '업무'), 'A', 'B', 'B − A'];
      const tasks = [t('Maintenance', '유지보수'), t('New project', '새 프로젝트')];
      const rows = points.map((row, i) => {
        const assigned = i === 0 ? current.alpha : current.beta;
        const cells = row.map((value, j) => {
          const chosen = assigned === names[j];
          return el('td', { class: chosen ? 'as-chosen' : '' }, [
            chosen ? el('span', { class: 'al-sr-only' }, t('Selected: ', '선택한 점수: ')) : null,
            el('span', { class: 'as-value' }, fixed(value))
          ]);
        });
        return el('tr', {}, [
          el('th', { scope: 'row' }, [
            el('strong', {}, i === 0 ? 'α' : 'β'), ' ', el('span', {}, tasks[i])
          ]),
          ...cells,
          el('td', { class: 'as-advantage' }, (advantage[i] ? '+' : '') + fixed(advantage[i]))
        ]);
      });
      return el('table', { class: 'as-scores article-example-table', 'aria-label': t('Scores by task and person', '업무별 A와 B의 점수') }, [
        el('thead', {}, el('tr', {}, header.map(label => el('th', { scope: 'col' }, label)))),
        el('tbody', {}, rows)
      ]);
    }
    function summary(plan, selected) {
      return el('div', { class: 'as-plan' + (selected ? ' as-pick' : '') }, [
        el('span', { class: 'as-label' }, selected ? t('Selected', '현재 배정') : t('Swapped', '맞바꾼 뒤')),
        el('span', { class: 'as-pairs' }, `α → ${plan.alpha}  ·  β → ${plan.beta}`),
        el('span', { class: 'as-sum' }, [
          `${fixed(plan.a)} + ${fixed(plan.p)} = `, el('strong', {}, fixed(plan.total))
        ])
      ]);
    }
    function render() {
      const model = board(Math.round(10 * Number(slider.value)), beta);
      buttons.forEach(b => b.setAttribute('aria-pressed', String(beta === b.textContent)));
      const { current, swapped, gain, advantage } = model;
      alpha.textContent = current.alpha;
      ctx.view.replaceChildren(scoreTable(model), el('div', { class: 'as-plans' }, [
        summary(current, true), summary(swapped, false)
      ]));
      const a = fixed(advantage[0]), p = fixed(advantage[1]), amount = fixed(Math.abs(gain));
      if (!gain) {
        ctx.status.textContent = t(`B leads by ${a} on both tasks. Either assignment scores ${fixed(current.total)}.`,
          `두 업무 모두 B의 점수가 A보다 ${a}점씩 높습니다. 누가 프로젝트를 맡든 총점은 ${fixed(current.total)}점입니다.`);
        return;
      }
      const trade = !advantage[1]
        ? t('Both people score equally on the project, so only maintenance matters.',
          '두 사람의 프로젝트 점수가 같아서 업무를 맞바꿔도 유지보수 점수만 달라집니다.')
        : current.beta === 'B'
          ? t(`Swapping gains ${a} on maintenance but loses ${p} on the project.`,
            `업무를 맞바꾸면 유지보수 점수는 ${a}점 오르고 프로젝트 점수는 ${p}점 떨어집니다.`)
          : t(`Swapping gains ${p} on the project but loses ${a} on maintenance.`,
            `업무를 맞바꾸면 프로젝트 점수는 ${p}점 오르고 유지보수 점수는 ${a}점 떨어집니다.`);
      ctx.status.textContent = trade + ' ' + (gain > 0
        ? t(`The swap raises the total by ${amount}.`, `총점은 지금보다 ${amount}점 올라갑니다.`)
        : t(`The swap lowers the total by ${amount}.`, `총점은 지금보다 ${amount}점 떨어집니다.`));
    }
    ctx.onReset(() => { beta = 'B'; });
    ctx.onChange(render);
    ctx.checkpointState({
      read: () => ({ beta }),
      write(state) {
        if (!state || !['A', 'B'].includes(state.beta)) return false;
        beta = state.beta;
        render();
      }
    });
  });

  const signed = x => String(x).replace('-', '−');
  function slackGrid(el, f, rows, cols, outline = []) {
    const marker = (name, tag, value, active) => el('div', { class: 'as-head' + (active ? ' as-reached' : '') },
      [el('strong', {}, name), el('span', {}, `${tag}=${signed(value)}`)]);
    const grid = el('div', { class: 'as-grid' }, el('div', { class: 'as-head' }, 'rᵢⱼ'));
    f.v.forEach((v, j) => grid.append(marker(j + 1, 'v', v, cols.includes(j))));
    f.reduced.forEach((row, i) => {
      grid.append(marker(names[i], 'u', f.u[i], rows.includes(i)));
      row.forEach((r, j) => {
        const matched = f.match[i] === j;
        const highlighted = outline.some(([a, b]) => i === a && j === b);
        const type = r < 0 ? ' as-negative' : matched ? ' as-match' : r === 0 ? ' as-zero' : '';
        grid.append(el('div', { class: 'as-cell' + type + (highlighted ? ' as-new' : '') }, [
          el('span', { class: 'al-sr-only' }, `${edge([i, j])}: `),
          (matched ? '✓ ' : '') + signed(r)
        ]));
      });
    });
    return grid;
  }

  // The second segment starts at D. When slack is negative it points BACK
  // to the plan's unchanged original cost. The cost axis never rescales.
  function balanceChart(svg, f) {
    const plot = svg('svg', { viewBox: '0 0 300 72', class: 'as-meter', 'aria-hidden': 'true' });
    const x = value => 12 + value * 46;
    const blue = 'var(--as-blue)', red = 'var(--as-red)';
    const color = f.valid ? blue : red;
    for (let j = 0; j <= 6; j++) {
      plot.append(svg('line', { x1: x(j), x2: x(j), y1: 6, y2: 51,
        stroke: j === f.total ? 'currentColor' : 'var(--al-line)',
        'stroke-dasharray': j === f.total ? '3 2' : 'none' }));
      plot.append(svg('text', { x: x(j), y: 66, 'text-anchor': 'middle',
        'font-weight': j === f.total ? 750 : 400, fill: 'currentColor' }, j));
    }
    plot.append(svg('rect', { x: x(0), y: 11, width: x(f.D) - x(0), height: 13, rx: 2, fill: color }));
    plot.append(svg('line', { x1: x(f.D), x2: x(f.D), y1: 19, y2: 39, stroke: color, 'stroke-width': 2 }));
    if (f.slack === 0) {
      plot.append(svg('circle', { cx: x(f.total), cy: 39, r: 5, fill: color }));
    } else {
      const end = x(f.total), base = end - Math.sign(f.slack) * 9;
      const arrow = f.valid ? 'var(--as-amber)' : red;
      plot.append(svg('line', { x1: x(f.D), x2: base, y1: 39, y2: 39, stroke: arrow, 'stroke-width': 4 }));
      plot.append(svg('path', { d: `M${end},39 L${base},32 V46 Z`, fill: arrow }));
    }
    return plot;
  }

  register('assignment-proof', ctx => {
    const { el, svg, text: t } = ctx;
    const slider = ctx.control('Potential change d', 'Potential 조정 폭 d', { type: 'range', min: 0, max: 3, step: .5, value: 0 });
    const tag = ctx.metric('Sum of potentials D', 'Potential의 합 D');
    const slack = ctx.metric('Selected slack sum', '선택한 칸의 slack 합');
    const cost = ctx.metric('Plan cost', '배정 비용');
    ctx.onChange(() => {
      const f = proof(Number(slider.value));
      tag.textContent = String(f.D);
      slack.textContent = signed(f.slack);
      cost.textContent = String(f.total);
      const label = !f.valid ? t('Not a lower bound', 'Lower bound가 아닙니다')
        : f.certified ? t('Optimality proved', '최적 배정입니다')
          : t('Valid lower bound', 'Lower bound로 쓸 수 있습니다');
      const labelClass = !f.valid ? 'as-invalid' : 'as-valid';
      const verdict = !f.valid
        ? t(`Slack is negative at A–3 and B–1. We have a plan costing 5, so we cannot claim every plan costs at least ${f.D}. Try a smaller d.`,
          `A–3과 B–1의 slack이 음수가 됐습니다. 비용이 5인 배정을 이미 찾았으니 최소 비용이 ${f.D} 이상일 수는 없겠죠. d를 줄여 보세요.`)
        : f.certified
          ? t('Every slack is nonnegative, and all three checked entries are zero. Every plan costs at least 5. This one costs exactly 5.',
            '모든 칸에서 slack이 0 이상이고, 선택한 세 칸에서는 모두 0입니다. 어떻게 배정해도 적어도 5가 드는데, 지금 배정한 대로 하면 정확히 5가 듭니다.')
          : t('Of the three checked entries, only B–1 has positive slack. Increase d. Can you make that slack zero without making any other entry negative?',
            '선택한 세 칸 중 B–1에서만 slack이 0보다 큽니다. d를 올려 B–1의 slack을 0으로 만들어 보세요. 다른 칸의 slack이 음수가 되지는 않나요?');
      const balance = `${f.D} ${f.slack < 0 ? '−' : '+'} ${Math.abs(f.slack)} = ${f.total}`;
      ctx.view.replaceChildren(
        el('div', { class: 'as-line' }, [el('strong', {}, 'Slack'), el('span', {}, '✓ A–2, B–1, C–3')]),
        slackGrid(el, f, [0, 1], [1]),
        el('div', { class: 'as-line ' + labelClass }, [el('strong', {}, `D = 3 + d = ${f.D}`), el('strong', {}, label)]),
        balanceChart(svg, f),
        el('div', { class: 'as-line' }, [
          el('span', {}, t('Bar: D · Arrow: slack sum 2 − d', '막대: D · 화살표: slack 합 2 − d')),
          el('strong', {}, balance)
        ])
      );
      ctx.status.textContent = verdict;
    });
  });

  function explain(t, f) {
    const col = f.col + 1;
    switch (f.event) {
      case 'start':
        return t(`Start at row ${names[f.root]}. Look for a zero in that row.`,
          `업무 ${names[f.root]}를 맡길 차례입니다. 이 행에서 slack이 0인 칸을 찾아보세요.`);
      case 'grow':
        return t(`${names[f.row]} can use column ${col}, but ${names[f.owner]} already holds it. Add ${names[f.owner]} to the search.`,
          `${names[f.row]}행에서 slack이 0인 칸을 따라가면 ${col}번이 나옵니다. 그런데 이미 ${names[f.owner]}를 맡고 있네요. 다른 사람에게 넘길 수 있는지 ${names[f.owner]}행에서도 0을 찾아봅니다.`);
      case 'price': {
        const add = f.S.map(i => names[i]).join(', '), subtract = f.T.map(j => j + 1).join(', ');
        const op = t(`Raise u for ${add} and lower v for column ${subtract} by Δ.`,
          `방문한 행(${add})의 u에 각각 Δ를 더하고 ${subtract}열의 v에서 Δ를 뺍니다.`);
        const fresh = f.fresh.map(edge).join(', ');
        return t(`Minimum slack Δ = ${f.delta}. ${op} New zeros: ${fresh}.`,
          `아직 방문하지 않은 열로 가는 후보 중 가장 작은 slack은 Δ = ${f.delta}입니다. ${op} 그러면 ${fresh}에서도 slack이 0이 됩니다.`);
      }
      case 'path': {
        const path = f.path.map(([i, j]) => `${names[i]} → ${j + 1}`).join(' → ');
        return f.path.length === 1
          ? t(`Column ${col} is free. The outlined zero gives a direct link: ${path}.`,
            `${col}번은 아직 맡은 업무가 없습니다. 테두리를 두른 칸의 slack이 0이니 바로 배정할 수 있습니다(${path}).`)
          : t(`Column ${col} is free. Follow ${path}. Replace the ${f.path.length - 1} checked pairs on this path with the ${f.path.length} outlined pairs.`,
            `${col}번은 아직 맡은 업무가 없습니다. ${path} 경로에서 ✓로 표시한 기존 배정 ${f.path.length - 1}개를 취소하고 테두리를 두른 ${f.path.length}쌍을 새로 배정합니다.`);
      }
      case 'augment': {
        if (!f.match.includes(-1)) {
          const terms = f.match.map((j, i) => edge([i, j])).join(', ');
          return t(`${terms}. The original costs sum to ${f.total}, exactly the lower bound. No assignment can cost less.`,
          `최종 배정은 ${terms}입니다. 원래 비용표에서 세 칸을 더하면 ${f.total}입니다. 이 값이 lower bound와 같으므로 이보다 비용을 더 줄일 수는 없습니다.`);
        }
        const added = f.path.map(edge).join(', ');
        return t(`Match ${added}. Each selected entry is still zero.`,
          `이번에 배정한 쌍은 ${added}입니다. 지금까지 선택한 칸은 모두 slack이 0입니다.`);
      }
    }
  }

  register('assignment-trace', ctx => {
    const { el, text: t } = ctx;
    const states = [trace(matrix(false)), trace(matrix(true))];
    const changed = ctx.control('Change C–1: 3 → 1', 'C–1 비용: 3 → 1', { type: 'checkbox', value: false });
    let pos = 0;
    const back = ctx.button('Previous', '이전', () => { pos--; render(); });
    const next = ctx.button('Next', '다음', () => { pos++; render(); });
    const step = ctx.metric('Step', '단계'), count = ctx.metric('Matches', '배정한 업무 수');
    const bound = ctx.metric('Lower bound', 'Lower bound');
    function render() {
      const frames = states[+changed.checked];
      pos = Math.max(0, Math.min(pos, frames.length - 1));
      const f = frames[pos];
      back.disabled = pos === 0;
      next.disabled = pos === frames.length - 1;
      step.textContent = `${pos + 1} / ${frames.length}`;
      count.textContent = `${f.match.filter(j => j >= 0).length} / 3`;
      bound.textContent = String(f.bound);
      const outline = f.event === 'price' ? f.fresh : f.event === 'path' ? f.path : [];
      const grid = slackGrid(el, f, f.S, f.T, outline);
      const rows = f.S.map(i => names[i]).join(', '), cols = f.T.map(j => j + 1).join(', ');
      const sets = el('div', { class: 'as-sets' }, [
        el('span', {}, `S = ${rows ? '{' + rows + '}' : '∅'}`),
        el('span', {}, `T = ${cols ? '{' + cols + '}' : '∅'}`)
      ]);
      ctx.view.replaceChildren(el('div', { class: 'as-line' }, [
        el('strong', {}, t('Reduced costs', 'Reduced cost')),
        el('span', {}, t('✓ matched', '✓ 배정한 쌍'))
      ]), grid, sets);
      ctx.status.textContent = explain(t, f);
    }
    ctx.onReset(() => { pos = 0; });
    ctx.onChange(render);
    ctx.checkpointState({
      read: () => ({ pos, change: changed.checked }),
      write: state => {
        if (!state || typeof state.change !== 'boolean' || !Number.isInteger(state.pos) ||
            state.pos < 0 || state.pos >= states[+state.change].length) return false;
        changed.checked = state.change;
        pos = state.pos;
        render();
      }
    });
  });

  register('assignment-tracks', ctx => {
    const { el, svg, text: t } = ctx;
    const weight = ctx.control('Motion weight λ', '직전 이동량에 곱할 λ', { type: 'range', min: 0, max: 1, step: 1 / 60, value: 0 });
    ctx.button('Set λ = 5/6', 'λ = 5/6으로 설정', () => { weight.value = String(5 / 6); render(); });
    const prediction = ctx.metric('Predicted A, B', '예상 위치 (A, B)');
    const straight = ctx.metric('A → 4, B → 6', 'A → 4, B → 6'), cross = ctx.metric('A → 6, B → 4', 'A → 6, B → 4');
    function render() {
      const s = trackCosts(Math.round(60 * Number(weight.value)));
      prediction.textContent = s.predicted.map(x => x.toFixed(1)).join(', ');
      straight.textContent = s.straight.toFixed(1);
      cross.textContent = s.cross.toFixed(1);
      const verdict = s.best === 'tie' ? t('Both predictions land at 5. The two assignments tie.',
        '두 세포의 예상 위치가 모두 5입니다. 어느 점을 A와 짝지어도 총비용이 같습니다.')
        : s.best === 'straight' ? t('A → 4 and B → 6 give the smaller total error.', 'A → 4, B → 6으로 짝지으면 반대의 경우보다 총비용이 적게 듭니다.')
          : t('A → 6 and B → 4 give the smaller total error.', 'A → 6, B → 4로 짝지으면 반대의 경우보다 총비용이 적게 듭니다.');
      const view = svg('svg', { viewBox: '0 0 300 212', class: 'as-plot', role: 'img',
        'aria-label': t('Positions and links. Predictions A, B: ', '세포의 위치와 이동 경로. A, B의 예상 위치: ') + prediction.textContent + '. ' + verdict });
      const x = p => 30 + p * 24;
      const line = (a, y1, b, y2, stroke, width = 1, dash = '') =>
        view.append(svg('line', { x1: x(a), y1, x2: x(b), y2, stroke, 'stroke-width': width, 'stroke-dasharray': dash || 'none' }));
      const label = (xx, y, value) =>
        view.append(svg('text', { x: xx, y, 'text-anchor': 'middle', fill: 'currentColor' }, value));
      const dot = (p, y, color) => view.append(svg('circle', { cx: x(p), cy: y, r: 5.5, fill: color }));
      const blue = 'var(--as-blue)', amber = 'var(--as-amber)', grid = 'var(--al-line)';
      for (const y of [30, 106, 167, 198]) line(0, y, 10, y, grid);
      for (const p of [4, 6]) {
        line(p, 136, p, 209, 'var(--al-muted)', 1.2, '3 3');
        label(x(p), 127, p);
      }
      label(x(0), 16, 'A · 0');
      label(x(10), 16, 'B · 10');
      label(150, 34, 't');
      label(265, 100, 't + 1');
      for (const pair of s.best === 'tie' ? [[4, 6], [6, 4]] : [s.best === 'cross' ? [6, 4] : [4, 6]]) {
        line(0, 30, pair[0], 106, blue, 2.6, s.best === 'tie' ? '5 4' : '');
        line(10, 30, pair[1], 106, amber, 2.6, s.best === 'tie' ? '5 4' : '');
      }
      dot(0, 30, blue);
      dot(10, 30, amber);
      for (const p of [4, 6]) dot(p, 106, 'currentColor');
      for (const [i, y, color] of [[0, 167, blue], [1, 198, amber]]) {
        label(10, y + 5, names[i]);
        line(10 * i, y, s.predicted[i], y, color, 3);
        dot(s.predicted[i], y, color);
      }
      ctx.view.replaceChildren(
        el('strong', {}, t('Minimum-cost links', '총비용이 가장 적게 드는 조합')), view,
        el('div', {}, t('Below: predicted positions (dots) and detections (vertical guides).',
          '아래 두 줄에서 점은 예상 위치를, 세로 점선은 다음 frame에서 검출한 위치를 나타냅니다.'))
      );
      ctx.status.textContent = verdict;
    }
    ctx.onChange(render);
  });
})();
