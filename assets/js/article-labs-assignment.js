/* Small, deterministic assignment experiments. */
(function () {
  'use strict';

  // Tenths keep both the comparison and the verdict exact at the tie.
  function scores(b) {
    return [8 + 10, 2 + b];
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
  if (typeof module === 'object' && module.exports) module.exports = { trace, matrix, scores, trackCosts, proof };
  if (typeof window === 'undefined') return;

  const register = window.ArticleLabs.register;
  const names = 'ABC', fixed = n => (n / 10).toFixed(1);
  const edge = ([i, j]) => `${names[i]}–${j + 1}`;

  register('assignment-board', ctx => {
    const { el, text: t } = ctx;
    const person = ctx.control('Give β to', 'β 담당자', {
      type: 'select', value: 'B', options: [{ value: 'A' }, { value: 'B' }]
    });
    const slider = ctx.control('B’s score on β', 'B가 β를 맡을 때의 점수', {
      type: 'range', min: 1, max: 2, step: 0.1, value: 1.4
    });
    function render() {
      const b = Math.round(10 * Number(slider.value)), selected = person.value === 'A' ? 0 : 1;
      const totals = scores(b);
      const rows = totals.map((sum, i) => {
        const a = i ? 2 : 8, beta = sum - a, yours = selected === i;
        const bar = (task, size) => el('span', { class: 'as-' + task, style: `width:${100 * size / 22}%` });
        return el('div', { class: 'as-option' + (yours ? ' as-pick' : '') }, [
          el('div', { class: 'as-line' }, [
            el('strong', {}, i ? 'α → A   ·   β → B' : 'α → B   ·   β → A'),
            yours ? el('span', { class: 'as-selected' }, t('Your pick', '내 선택')) : el('span', {}, t('If swapped', '바꿀 경우'))
          ]),
          el('div', { class: 'as-bar', 'aria-hidden': 'true' }, [bar('alpha', a), bar('beta', beta)]),
          el('div', { class: 'as-math' }, [
            el('span', { class: 'as-first' }, `α ${fixed(a)}`), ' + ',
            el('span', { class: 'as-second' }, `β ${fixed(beta)}`),
            el('strong', {}, ` = ${fixed(sum)}`)
          ])
        ]);
      });
      const diff = totals[1 - selected] - totals[selected], amount = fixed(Math.abs(diff));
      const verdict = diff === 0 ? t('A tie: swapping tasks changes nothing.', '업무를 맞바꿔도 총점이 같습니다.')
        : diff > 0 ? t(`Swap tasks to gain ${amount}.`, `업무를 맞바꾸면 총점이 ${amount}점 올라갑니다.`)
          : t(`Swapping would cost ${amount}.`, `업무를 맞바꾸면 총점이 ${amount}점 떨어집니다.`);
      ctx.view.replaceChildren(rows[selected], rows[1 - selected]);
      ctx.status.textContent = verdict + ' ' + (b === 10
        ? t('B leads by 0.6 on α. On β the two scores are equal.', 'α에서는 B가 0.6점 앞서지만 β에서는 두 사람의 점수가 같습니다.')
        : t(`B’s advantage is 0.6 on α and ${fixed(b - 10)} on β.`,
          `B가 A보다 α에서는 0.6점, β에서는 ${fixed(b - 10)}점 앞섭니다.`));
    }
    ctx.onChange(render);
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
    const slider = ctx.control('Potential change d', '조정할 값 d', { type: 'range', min: 0, max: 3, step: .5, value: 0 });
    const tag = ctx.metric('Sum of potentials D', 'Potential의 합 D');
    const slack = ctx.metric('Selected slack sum', '선택한 칸의 slack 합');
    const cost = ctx.metric('Plan cost', '배정 비용');
    ctx.onChange(() => {
      const f = proof(Number(slider.value));
      tag.textContent = String(f.D);
      slack.textContent = signed(f.slack);
      cost.textContent = String(f.total);
      const label = !f.valid ? t('Not a lower bound', 'Lower bound가 아닙니다')
        : f.certified ? t('Optimality proved', '최적임을 확인했습니다')
          : t('Valid lower bound', 'Lower bound 조건 충족');
      const labelClass = !f.valid ? 'as-invalid' : 'as-valid';
      const verdict = !f.valid
        ? t(`Slack is negative at A–3 and B–1. We have a plan costing 5, so we cannot claim every plan costs at least ${f.D}. Try a smaller d.`,
          `A–3과 B–1의 slack이 음수입니다. 비용이 5인 배정이 있으니 모든 배정의 비용이 ${f.D} 이상일 수는 없겠죠. d를 줄여 보세요.`)
        : f.certified
          ? t('Every slack is nonnegative, and all three checked entries are zero. Every plan costs at least 5. This one costs exactly 5.',
            '음수인 칸이 없고, 선택한 세 칸의 slack은 모두 0입니다. 어떤 배정이든 비용이 5 이상인데, 이 배정의 비용은 정확히 5입니다.')
          : t('Of the three checked entries, only B–1 has positive slack. Increase d. Can you make that slack zero without making any other entry negative?',
            '선택한 세 칸 중 B–1에서만 추가 비용이 듭니다. 다른 칸의 slack이 음수가 되지 않도록 d를 조절해서 B–1의 slack을 0으로 만들어 보세요.');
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
          `${names[f.root]}행에서 시작합니다. 이 행에서 값이 0인 칸을 찾아보세요.`);
      case 'grow':
        return t(`${names[f.row]} can use column ${col}, but ${names[f.owner]} already holds it. Add ${names[f.owner]} to the search.`,
          `${names[f.row]}행의 ${col}열은 0이지만 이미 ${names[f.owner]}와 연결돼 있습니다. 이제 ${names[f.owner]}행에서도 0을 찾습니다.`);
      case 'price': {
        const add = f.S.map(i => names[i]).join(', '), subtract = f.T.map(j => j + 1).join(', ');
        const op = t(`Raise u for ${add} and lower v for column ${subtract} by Δ.`,
          `${add}행의 u에 Δ를 더하고 ${subtract}열의 v에서 Δ를 뺍니다.`);
        const fresh = f.fresh.map(edge).join(', ');
        return t(`Minimum slack Δ = ${f.delta}. ${op} New zeros: ${fresh}.`,
          `최소 slack은 Δ = ${f.delta}입니다. ${op} 새로 0이 된 칸은 ${fresh}입니다.`);
      }
      case 'path': {
        const path = f.path.map(([i, j]) => `${names[i]} → ${j + 1}`).join(' → ');
        return f.path.length === 1
          ? t(`Column ${col} is free. The outlined zero gives a direct link: ${path}.`,
            `${col}열이 비어 있습니다. 테두리로 표시한 칸의 slack이 0이므로 바로 연결할 수 있습니다: ${path}.`)
          : t(`Column ${col} is free. Follow ${path}. Replace the ${f.path.length - 1} checked pairs on this path with the ${f.path.length} outlined pairs.`,
            `${col}열이 비어 있습니다. ${path} 경로를 따라 기존 연결 ${f.path.length - 1}개를 끊고 테두리로 표시한 ${f.path.length}쌍을 연결합니다.`);
      }
      case 'augment': {
        if (!f.match.includes(-1)) {
          const terms = f.match.map((j, i) => edge([i, j])).join(', ');
          return t(`${terms}. The original costs sum to ${f.total}, exactly the lower bound. No assignment can cost less.`,
          `${terms}. 원래 비용의 합과 lower bound가 모두 ${f.total}입니다. 이보다 비용이 적게 드는 배정은 없습니다.`);
        }
        const added = f.path.map(edge).join(', ');
        return t(`Match ${added}. Each selected entry is still zero.`,
          `${added} 연결을 추가합니다. 선택한 칸은 여전히 모두 0입니다.`);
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
    const step = ctx.metric('Step', '단계'), count = ctx.metric('Matches', '연결 수');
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
        el('span', {}, t('✓ matched', '✓ 선택한 칸'))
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
    const weight = ctx.control('Motion weight λ', '이동량에 곱할 λ', { type: 'range', min: 0, max: 1, step: 1 / 60, value: 0 });
    ctx.button('Set λ = 5/6', 'λ = 5/6으로 설정', () => { weight.value = String(5 / 6); render(); });
    const prediction = ctx.metric('Predicted A, B', '예측 위치 A, B');
    const straight = ctx.metric('A → 4, B → 6', 'A → 4, B → 6'), cross = ctx.metric('A → 6, B → 4', 'A → 6, B → 4');
    function render() {
      const s = trackCosts(Math.round(60 * Number(weight.value)));
      prediction.textContent = s.predicted.map(x => x.toFixed(1)).join(', ');
      straight.textContent = s.straight.toFixed(1);
      cross.textContent = s.cross.toFixed(1);
      const verdict = s.best === 'tie' ? t('Both predictions land at 5. The two assignments tie.',
        '두 세포 모두 예측 위치가 5입니다. 어느 쪽으로 연결해도 총비용이 같습니다.')
        : s.best === 'straight' ? t('A → 4 and B → 6 give the smaller total error.', 'A → 4, B → 6으로 연결하는 쪽이 총비용이 더 작습니다.')
          : t('A → 6 and B → 4 give the smaller total error.', 'A → 6, B → 4로 연결하는 쪽이 총비용이 더 작습니다.');
      const view = svg('svg', { viewBox: '0 0 300 212', class: 'as-plot', role: 'img',
        'aria-label': t('Positions and links. Predictions A, B: ', '위치와 연결. A, B의 예측 위치: ') + prediction.textContent + '. ' + verdict });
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
        el('strong', {}, t('Minimum-cost links', '총비용이 가장 작은 연결')), view,
        el('div', {}, t('Below: predicted positions (dots) and detections (vertical guides).',
          '아래쪽 두 줄에서 점은 예측 위치, 세로 점선은 관측 위치입니다.'))
      );
      ctx.status.textContent = verdict;
    }
    ctx.onChange(render);
  });
})();
