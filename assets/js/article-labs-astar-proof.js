/* Both demonstrations use the same directed roads. Only the cost model used
   to estimate the remainder may change; the search always pays the real cost. */
(function () {
  'use strict';
  const roads = r => ({ S: [['A', 2], ['B', 3]], A: [['G', r]], B: [['C', 1]], C: [['G', 1]], G: [] });
  const actual = roads(9);
  const optimum = ['S', 'B', 'C', 'G'];

  // This graph is acyclic: evaluate successors before their predecessors.
  function estimate(r) {
    if (!Number.isInteger(r) || r < 1 || r > 9) throw new RangeError('r must be 1..9');
    const copy = roads(r), h = { G: 0 };
    for (const u of ['C', 'B', 'A', 'S']) {
      h[u] = Math.min(...copy[u].map(([v, cost]) => cost + h[v]));
    }
    return h;
  }
  const exact = estimate(9);
  function route(parent, v) {
    const path = [];
    for (; v; v = parent[v]) path.push(v);
    return path.reverse();
  }
  function search(h) {
    const frames = [], best = { S: 0 }, parent = {}, expanded = [];
    const pending = [{ node: 'S', g: 0, h: h.S, f: h.S }];
    function snapshot(accepted) {
      // Stable sort preserves insertion order after the two explicit keys.
      pending.sort((a, b) => a.f - b.f || a.h - b.h);
      const queue = pending.filter(item => item.g === best[item.node]);
      const witness = queue.find(item => optimum.includes(item.node) && item.g + exact[item.node] === exact.S);
      frames.push({
        accepted, expanded: [...expanded], best: { ...best }, queue, witness,
        path: best.G === undefined ? [] : route(parent, 'G')
      });
    }
    snapshot(false);
    while (pending.length) {
      const { node: u, g } = pending.shift();
      if (g !== best[u]) continue;
      if (u === 'G') { snapshot(true); break; }
      expanded.push(u);
      for (const [v, cost] of actual[u]) {
        const candidate = g + cost;
        if (candidate < (best[v] ?? Infinity)) {
          best[v] = candidate;
          parent[v] = u;
          pending.push({ node: v, g: candidate, h: h[v], f: candidate + h[v] });
        }
      }
      snapshot(false);
    }
    return frames;
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = { roads, estimate, search };
  if (typeof window === 'undefined' || !window.ArticleLabs) return;
  const register = window.ArticleLabs.register;

  // SVG geometry is shared between the comparison and the proof. Clip arrows
  // to circle boundaries rather than hiding their tips under the node fill.
  const points = { S: [26, 85], A: [148, 43], B: [96, 129], C: [200, 129], G: [270, 85] };
  const label = { SA: [81, 50], AG: [215, 50], SB: [48, 123], BC: [148, 111], CG: [248, 123] };
  function diagram(ctx, { r, prefix, values, highlight, frame }) {
    const { svg, text } = ctx, links = roads(r);
    const alt = Object.entries(links).flatMap(([u, edges]) => edges.map(([v, cost]) => u + '→' + v + ': ' + cost));
    const nodeValues = Object.keys(points).map(u => prefix + '(' + u + ')=' + (values[u] ?? '∞'));
    const routes = frame ? [frame.path.join('→'), optimum.join('→')] : highlight.map(path => [...path].join('→'));
    const summary = alt.concat(nodeValues, routes.filter(Boolean)).join(', ');
    const chart = svg('svg', { viewBox: '0 0 296 172', class: 'ap-map', role: 'img', 'aria-label': summary });
    chart.append(svg('title', {}, summary));
    const chain = frame ? frame.path.join('') : '';
    for (const [u, edges] of Object.entries(links)) for (const [v, cost] of edges) {
      const [x, y] = points[u], [x2, y2] = points[v], [lx, ly] = label[u + v];
      const angle = Math.atan2(y2 - y, x2 - x), length = Math.hypot(x2 - x, y2 - y) - 18;
      const id = u + v;
      let type = '';
      if (frame) {
        if (chain.includes(id)) type = 'ap-found';
        else if (optimum.join('').includes(id)) type = 'ap-benchmark';
      } else if (highlight.some(path => path.includes(id))) type = 'ap-found';
      const line = svg('g', { class: 'ap-road ' + type, transform: 'translate(' + x + ' ' + y + ') rotate(' + angle * 180 / Math.PI + ')' });
      line.append(svg('line', { x1: 17, x2: length - 7, y1: 0, y2: 0 }),
        svg('path', { d: 'M' + length + ',0 l-10,-5 v10 Z' }));
      chart.append(line, svg('text', { x: lx, y: ly, class: 'ap-price' + (id === 'AG' && prefix === 'h' ? ' ap-variable' : '') }, cost));
    }
    for (const [u, [x, y]] of Object.entries(points)) {
      const bottom = u === 'B' || u === 'C';
      const expanded = frame?.expanded.includes(u);
      const pending = frame?.queue.some(item => item.node === u);
      const selected = frame?.accepted ? u === 'G' : frame?.queue[0]?.node === u;
      const status = expanded ? 'ap-done' : selected ? 'ap-next' : pending ? 'ap-wait' : '';
      const node = svg('g', { class: 'ap-junction ' + status });
      if (frame) {
        const state = expanded ? text('Expanded', '처리 완료') : selected ? (frame.accepted ? text('Accepted', '최종 선택') : text('Next', '다음 후보')) : pending ? 'Frontier' : text('Unseen', '발견 전');
        node.append(svg('title', {}, u + ': ' + state));
      }
      node.append(svg('circle', { cx: x, cy: y, r: 16 }),
        svg('text', { x, y: y + 5.5 }, u),
        svg('text', { x, y: bottom ? y + 36 : y - 25, class: 'ap-value' }, prefix + '=' + (values[u] ?? '∞')));
      chart.append(node);
    }
    return chart;
  }
  function priorityStrip(ctx, node, g, h) {
    const { el } = ctx;
    return el('div', { class: 'ap-strip' }, [
      el('b', {}, node),
      el('div', { class: 'ap-track', 'aria-hidden': 'true' }, [
        el('span', { class: 'ap-g', style: 'width:' + g * 100 / 11 + '%' }),
        el('span', { class: 'ap-h', style: 'width:' + h * 100 / 11 + '%' })
      ]),
      el('span', {}, [g + ' + ' + h + ' = ', el('strong', {}, g + h)])
    ]);
  }

  register('astar-relax', ctx => {
    const { el, text } = ctx;
    ctx.root.classList.add('ap-lab', 'ap-relax', 'al-workshop');
    const discount = ctx.control('Cost r for A → G in the copy', 'Heuristic을 구할 때 쓸 A → G 비용 r', { min: 1, max: 9, step: 1, value: 1 });
    ctx.button('Try a tie', '동점 만들기', () => { discount.value = '3'; render(); });
    ctx.button('Exact costs', '실제 비용 적용', () => { discount.value = '9'; render(); });

    function render() {
      const r = Number(discount.value), h = estimate(r);
      const frames = search(h), result = frames[frames.length - 1];
      const bestRoutes = [];
      if (2 + r === h.S) bestRoutes.push('SAG');
      if (5 === h.S) bestRoutes.push('SBCG');
      const explanation = r === 3
        ? text('Both scores are 5. B wins the tie: its h is 2, while A’s is 3.', '두 후보 모두 합이 5입니다. 동점일 때는 h가 더 작은 B를 먼저 꺼냅니다. B는 2, A는 3입니다.')
        : r < 3
          ? text('A looks cheaper. Following it reveals the real price of A → G: 9. B is still worth trying.', 'A를 거치면 더 저렴해 보입니다. 하지만 실제 A → G 비용은 9라서 B를 거치는 경로도 살펴봐야 합니다.')
          : text('B now has the smaller score. A* finds a route of cost 5 before it needs to expand A.', '이제 B의 합이 더 작습니다. A*는 A를 살펴보기 전에 비용이 5인 경로를 찾습니다.');
      ctx.view.replaceChildren(
        el('div', { class: 'ap-pair' }, [
          el('div', {}, [el('strong', {}, text('True remaining cost h*', '실제 남은 최소 비용 h*')),
            diagram(ctx, { r: 9, prefix: 'h*', values: exact, highlight: ['SBCG'] }),
            el('p', {}, 'h*(S) = min(2 + 9, 5) = 5')]),
          el('div', {}, [el('strong', {}, text('Estimate h on the copy', '비용을 바꿔 구한 추정값 h')),
            diagram(ctx, { r, prefix: 'h', values: h, highlight: bestRoutes }),
            el('p', {}, 'h(S) = min(2 + ' + r + ', 5) = ' + h.S)])
        ]),
        el('div', { class: 'ap-compare' }, [
          el('div', { class: 'ap-legend' }, [
            el('strong', {}, text('After S: compare g + h', 'S에서 출발할 때의 g + h')),
            el('span', { class: 'ap-g-key' }, 'g'), el('span', { class: 'ap-h-key' }, 'h')]),
          priorityStrip(ctx, 'A', 2, h.A), priorityStrip(ctx, 'B', 3, h.B)
        ]),
        el('div', { class: 'ap-result' }, [
          el('span', {}, [text('Expanded: ', 'Expansion 순서: '), el('strong', {}, result.expanded.join(', '))]),
          el('span', {}, [text('Route: ', '실제 경로: '), el('strong', {}, result.path.join(' → ') + ' (' + result.best.G + ')')])
        ])
      );
      ctx.status.textContent = explanation;
    }
    ctx.onChange(render);
  });

  function reasoning(text, frame, altered) {
    const last = frame.expanded[frame.expanded.length - 1];
    if (frame.accepted) {
      return altered
        ? text('A* returned 11, not 5. It stopped while B was still waiting with a score of 12.',
          '비용이 5인 경로가 있는데도 A*는 11을 반환했습니다. B의 점수가 12라서 B를 확인하기 전에 탐색이 끝났습니다.')
        : text('G now comes out at cost 5. No cheaper route was left waiting.',
          '최소 비용 5로 G를 꺼냈습니다. 이보다 저렴한 경로는 없습니다.');
    }
    if (last === 'S') return text('A has the smaller score. Taking A out of the queue does not discard B.',
      '점수가 더 작은 A를 꺼내도 B는 여전히 후보로 남습니다.');
    if (last === 'A') return altered
      ? text('B needs only 2 more, not 9. Its score jumps to 12, so G will win with 11.',
        'B에서 G까지 필요한 비용은 2인데 9로 잡았습니다. B의 점수가 12로 올라가서 점수가 11인 G부터 꺼내게 됩니다.')
      : text('G is in the queue at 11. B still has a score of 5, so we must check B first.',
        'G까지 비용이 11인 경로를 찾았습니다. 하지만 B의 점수가 5이므로 B부터 확인해야 합니다.');
    if (last === 'B') return text('B leads to C. C now has the same score of 5 that kept B ahead of G.',
      'B에서 C로 갈 수 있습니다. 이제 C의 점수가 5라서 여전히 G보다 앞섭니다.');
    if (last === 'C') return text('C improves G from 11 to 5. The old entry at 11 is no longer valid. Pop G to finish.',
      'C를 거치면 G까지 드는 비용이 11에서 5로 줄어듭니다. 예전 기록 11은 무시합니다. 이제 G를 꺼내면 끝입니다.');
    return text('Only S is waiting. Its g is already exact: getting to the start costs nothing.',
      '출발점 S만 후보로 들어 있습니다. 출발하기 전이라서 S까지의 비용은 0입니다.');
  }

  register('astar-proof', ctx => {
    const { text, el } = ctx;
    ctx.root.classList.add('ap-lab', 'ap-proof', 'al-workshop');
    const over = ctx.control('Overestimate at B: h(B) = 9', 'B에서 남은 비용을 과대평가하기: h(B) = 9', { type: 'checkbox', value: false });
    const normal = search(estimate(1)), inflated = search({ ...estimate(1), B: 9 });
    let step = 2, frames = normal;
    const setStep = n => { step = Math.min(frames.length - 1, Math.max(0, n)); render(); };
    const start = ctx.button('First', '처음', () => setStep(0));
    const back = ctx.button('Back', '이전', () => setStep(step - 1));
    const next = ctx.button('Next', '다음', () => setStep(step + 1));
    const end = ctx.button('Result', '결과', () => setStep(frames.length - 1));
    function render() {
      const selected = over.checked ? inflated : normal;
      if (frames !== selected) { step = 2; frames = selected; }
      const frame = frames[step];
      start.disabled = back.disabled = step === 0;
      next.disabled = end.disabled = frame.accepted;
      const picked = frame.accepted ? text('Returned G', 'G 선택, 종료') :
        text('Next: ', '다음 후보: ') + frame.queue[0].node;
      const list = ctx.table(['State', 'g', 'h', 'f'], frame.queue.map(item => [item.node, item.g, item.h, item.f]));
      const routeText = frame.path.length ? frame.path.join(' → ') + ' (' + frame.best.G + ')' : text('Not found yet', '아직 찾지 못함');
      const witness = frame.witness;
      const formula = frame.accepted
        ? text('Returned cost: ', '반환 비용: ') + frame.best.G + (frame.best.G === 5 ? ' = C*' : ' > C* = 5')
        : text('On the optimal route: ', '최적 경로 위의 후보: ') + 'f(' + witness.node + ') = ' +
          witness.g + ' + ' + witness.h + ' = ' + witness.f + (witness.f > 5 ? ' > C* = 5' : witness.f === 5 ? ' = C*' : ' < C* = 5');
      const failed = frame.accepted ? frame.best.G > 5 : witness.f > 5;
      const matched = frame.best.G === exact.S;
      ctx.view.replaceChildren(
        el('div', { class: 'ap-result' }, [
          el('span', {}, [text('Expanded: ', 'Expansion 순서: '), el('strong', {}, frame.expanded.join(', ') || '-')]),
          el('strong', { class: 'ap-pick' }, picked)
        ]),
        el('div', { class: 'ap-pair' }, [
          el('div', {}, [
            diagram(ctx, { r: 9, prefix: 'g', values: frame.best, frame }),
            el('div', { class: 'ap-legend' }, [
              frame.path.length > 0 && el('span', { class: 'ap-path-key' }, matched
                ? text('Found the optimal route (5)', '찾은 경로가 최적 경로입니다 (5)')
                : text('Found', '찾은 경로')),
              !matched && el('span', { class: 'ap-best-key' }, text('Optimal (5)', '최적 경로 (5)'))
            ])
          ]),
          el('div', { class: 'ap-queue' + (frame.accepted ? ' ap-stopped' : '') }, [
            el('strong', {}, text('Frontier by priority', 'Priority 순으로 본 frontier')),
            frame.queue.length ? list : el('p', {}, text('No valid entries', '유효한 후보가 없습니다.')),
            el('p', {}, [text('Best route found: ', '현재까지 찾은 최저 비용 경로: '), el('strong', {}, routeText)])
          ])
        ]),
        el('div', { class: 'ap-witness' + (failed ? ' ap-failed' : '') }, formula)
      );
      ctx.status.textContent = reasoning(text, frame, over.checked);
    }
    ctx.onReset(() => { step = 2; });
    ctx.onChange(render);
    ctx.checkpointState({
      read: () => ({ step, over: over.checked }),
      write: state => {
        if (typeof state?.over !== 'boolean') return false;
        const selected = state.over ? inflated : normal;
        if (!Number.isInteger(state.step) || state.step < 0 || state.step >= selected.length) return false;
        over.checked = state.over; frames = selected; step = state.step; render(); return true;
      }
    });
  });
})();
