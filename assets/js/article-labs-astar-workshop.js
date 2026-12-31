/* Small experiments reuse the article's grid search and coding-test engine. */
(function () {
  'use strict';
  const engine = () => typeof module !== 'undefined' && module.exports
    ? require('./article-labs-pathfinding.js') : window.AStarLessonCore;
  function race(smallerH) {
    const grid = {width: 15, height: 15, cells: Array(225).fill(1), start: 0, goal: 224};
    const search = new (engine().Search)(grid);
    // Only S is queued. Change the secondary key before adding neighbors.
    if (!smallerH) search.heap.compare = (a, b) => a.priority - b.priority || a.sequence - b.sequence;
    return search.run();
  }
  function challenge(source, direct, last, estimate) {
    const optimum = Math.min(direct, 1 + last);
    const h = Math.min(last, estimate);
    const graph = {edges: [[[2, direct], [1, 1]], [[2, last]], []], start: 0, goal: 2, h: [optimum, h, 0]};
    const core = engine();
    const score = core.parsePriority(source);
    const result = core.runCodeCase({graph}, {
      priority: source, relaxation: 'candidate < old_g', goalCheck: 'pop'
    });
    if (result.error) throw new Error(result.error);
    return {h, optimum, a: score(1, h), g: score(direct, 0), result};
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {race, challenge};
    return;
  }
  function mount(id, setup) {
    window.ArticleLabs.register(id, ctx => {
      ctx.root.classList.add('al-workshop', 'aw-lab');
      const canvas = (w, h, label) => ctx.svg('svg', {viewBox: '0 0 ' + w + ' ' + h,
        class: 'aw-scene', role: 'img', 'aria-label': label});
      const label = (x, y, s, cls = '') => ctx.svg('text', {x, y, class: cls, 'text-anchor': 'middle'}, String(s));
      setup(ctx, canvas, label);
    });
  }
  mount('astar-mud', (ctx, canvas, label) => {
    const {text, svg} = ctx;
    const pick = ctx.control('Your route', '내 경로', {type: 'select', value: 'across', options: [
      {value:'across', en:'Straight', ko:'직진'}, {value:'around', en:'Around', ko:'위로 우회'}
    ]});
    const cost = ctx.control('Cost per mud tile', '진흙 한 칸 비용', {min:1, max:5, step:0.1, value:5});
    const steps = ctx.metric('Your moves', '이동 횟수'), bill = ctx.metric('Your cost', '내 경로 비용');
    const best = ctx.metric('Minimum', '최소 비용');
    ctx.onChange(() => {
      const c = +cost.value, direct = (3 * Math.round(c * 10) + 10) / 10, straight = pick.value === 'across';
      const field = canvas(300, 188, straight ? text('Straight through the mud','진흙 세 칸을 거쳐 직진') : text('Detour on grass','잔디로 우회'));
      const blocks = new Set([6, 7, 8]);
      for (let i = 0; i < 15; i++) {
        const x = 34 + 58 * (i % 5), y = 30 + 46 * Math.floor(i / 5);
        field.append(svg('rect', {x:x-28, y:y-22, width:56, height:44, rx:2,
          fill: blocks.has(i) ? '#f4cc85' : '#dcece6'}));
      }
      field.append(svg('path', {d: straight ? 'M34 86 H266' : 'M34 86 H49 V40 H281 V86 H266', class:'aw-path'}));
      for (let i = 0; i < 15; i++) {
        field.append(label(34 + 58 * (i % 5), 30 + 46 * Math.floor(i / 5),
          i === 5 ? 'S' : i === 9 ? 'G' : blocks.has(i) ? c : 1, 'aw-tile'));
      }
      steps.textContent = straight ? 4 : 6;
      bill.textContent = straight ? direct : 6;
      best.textContent = Math.min(direct, 6);
      [direct, 6].forEach((n, i) => {
        const y = 155 + i * 22;
        field.append(label(33, y+4, i ? text('Around','우회') : text('Straight','직진')),
          svg('rect', {x:70, y:y-6, width:n * 11, height:12, fill:i ? 'var(--aw-sea)' : 'var(--aw-clay)'}),
          label(271, y+4, n, 'aw-bold'));
      });
      ctx.view.replaceChildren(field);
      const over = ctx.format(Number(bill.textContent) - Number(best.textContent), 1);
      ctx.status.textContent = over === '0' ? text('Your route is cheapest. Try changing the mud cost.', '가장 싼 경로입니다. 진흙 비용을 바꿔 보세요.')
        : text('The other route saves ' + over + '.', '다른 경로를 택하면 비용이 ' + over + '만큼 줄어듭니다.');
    });
  });
  mount('astar-ties', (ctx, canvas, label) => {
    const {text, svg, el} = ctx;
    const runs = [race(false), race(true)];
    const n = ctx.control('Queue removals', '꺼낸 횟수', {min:0, max:225, step:1, value:29});
    let timer;
    const stop = () => { if (timer) clearInterval(timer); timer = null; play.textContent = text('Play','자동 진행'); };
    const play = ctx.button('Play','자동 진행', () => {
      if (timer) return stop();
      if (typeof setInterval !== "function") return jump(225);
      if (+n.value === 225) n.value = 0;
      play.textContent = text('Pause','일시정지');
      timer = setInterval(() => {
        if (!ctx.root.isConnected) return stop();
        n.value = +n.value + 1;
        n.dispatchEvent(new Event('input', {bubbles:true}));
        if (+n.value === 225) stop();
      }, 70);
    });
    const jump = step => { stop(); n.value = step; render(); };
    ctx.button('Start','처음', () => jump(0));
    ctx.button('Pop 29','29번째', () => jump(29));
    ctx.button('Finish','끝까지', () => jump(225));
    n.addEventListener('input', e => { if (e.isTrusted) stop(); });
    const pair = el('div', {class:'aw-pair'});
    const panels = runs.map((search, i) => {
      const title = i ? text('Smaller h first','작은 h 우선') : 'FIFO';
      const map = canvas(150, 150, title + ' (S → G)');
      const squares = search.g.map((_, j) => {
        const tile = svg('rect',{x:10*(j%15), y:10*Math.floor(j/15),width:9.5,height:9.5});
        map.append(tile);
        return tile;
      });
      const line = svg('polyline', {points:search.path.map(j => (5+10*(j%15))+','+(5+10*Math.floor(j/15))).join(' '),
        fill:'none',stroke:'#f59635','stroke-width':3});
      const count = el('strong');
      map.append(line, label(5,8,'S','aw-end'), label(145,148,'G','aw-end'));
      pair.append(el('div', {}, [el('b',{},title), map, count]));
      return {squares, line, count};
    });
    ctx.view.append(pair, el('p', {}, text('Blue: expanded. Orange: route once G is popped. Both start at the top left.', '파란 칸은 탐색을 마친 곳입니다. 오른쪽 아래 G를 꺼내면 주황색으로 경로를 표시합니다.')));
    function render() {
      runs.forEach((search,i) => {
        const {squares,line,count} = panels[i];
        const expanded = new Set(search.expandedOrder.slice(0,+n.value));
        const done = +n.value >= search.selectedOrder.length;
        squares.forEach((tile, j) => tile.setAttribute('fill',expanded.has(j) ? '#376b95' : '#dbe6ed'));
        line.setAttribute('visibility',done ? 'visible':'hidden');
        count.textContent = text('Expanded ','Expansion ') + expanded.size + (done ? text(' / cost 28',' / 비용 28'):'');
      });
    }
    ctx.onReset(stop);
    ctx.onChange(render);
  });
  mount('astar-break', (ctx, canvas, label) => {
    const {text, el, svg} = ctx;
    const input = el('input', {type:'text', maxlength:80, value:'g + 1.1*h', spellcheck:'false'});
    ctx.ui.append(el('label', {class:'aw-field'}, [text('Priority','Priority 식'),input]));
    const direct = ctx.control('Direct S → G', '직행 S → G', {min:15,max:35,value:24,step:1});
    const last = ctx.control('Last edge A → G', '마지막 구간 A → G', {min:10,max:30,value:20,step:1});
    const h = ctx.control('Estimate h(A)', '추정값 h(A)', {min:0,max:20,value:20,step:1});
    const first = ctx.metric('Next pop','다음 후보'), bill = ctx.metric('Returned','반환 비용'), optimum = ctx.metric('Minimum','최소 비용');
    ctx.button('Copy rule from test','위 식 가져오기', () => {
      const rule = typeof document !== "undefined" && document.querySelector('#lab-astar-code-test input[placeholder="TODO_PRIORITY"]');
      if (!rule || !rule.value.trim()) { ctx.status.textContent = text('Enter a priority in the test first.', '먼저 위 코드 테스트에 식을 입력하세요.'); return; }
      input.value = rule.value;
      render();
    });
    ctx.button('Use g + h','g + h 적용', () => {input.value='g + h';render();});
    ctx.onReset(() => {input.value='g + 1.1*h';});
    function render() {
      h.max = last.value;
      if (+h.value > +last.value) h.value = last.value;
      let trial;
      try {
        trial = challenge(input.value, +direct.value, +last.value, +h.value);
      } catch (_) {
        for (const metric of [first,bill,optimum]) metric.textContent = '-';
        ctx.view.replaceChildren();
        ctx.status.textContent = text('Use finite arithmetic in g and h, such as g + 1.1*h.', 'g + 1.1*h처럼 g와 h를 사용해 계산할 수 있는 식을 입력하세요.');
        return;
      }
      const failure = trial.result.cost > trial.optimum;
      const via = trial.result.cost !== +direct.value;
      first.textContent = trial.result.expanded === 1 ? 'G' : 'A';
      bill.textContent = trial.result.cost;
      optimum.textContent = trial.optimum;
      const fig = canvas(310,147,'S → A → G: ' + (1 + +last.value) + ', S → G: ' + direct.value);
      for (const [d,active] of [['M30 108 L155 23 L280 108',via],['M30 108 H280',!via]]) {
        fig.append(svg('path',{d,fill:'none',stroke:active ? (failure?'var(--aw-clay)':'var(--aw-sea)'):'var(--al-muted)',
          'stroke-width':active?4:1.5, 'stroke-dasharray':active?'none':'5 3'}));
      }
      for (const [x,y,name] of [[30,108,'S'],[155,23,'A'],[280,108,'G']]) {
        fig.append(svg('circle',{cx:x,cy:y,r:14,fill:'#e1ebf3',stroke:'#375976'}),label(x,y+5,name,'aw-tile'));
      }
      fig.append(label(80,56,1),label(232,56,last.value),label(155,126,direct.value),
        label(155,65,'h(A) = ' + trial.h,'aw-bold'));
      const decision = 'A: ' + ctx.format(trial.a,6) + '   /   G: ' + ctx.format(trial.g,6);
      ctx.view.replaceChildren(fig,el('b',{},'Priority  ' + decision),
        el('p',{},text('Returned path: ','반환 경로: ') + (via?'S → A → G':'S → G')));
      ctx.status.textContent = failure ? text('Counterexample! G was popped while a cheaper route through A was waiting.', '반례를 찾았습니다. A를 거치면 더 싼데도 먼저 G를 꺼내 종료했습니다.')
        : text('Optimal on this input. Try a direct trip just a little more expensive than going via A.', '이 입력에서는 최적 경로입니다. 직행 비용을 A를 거치는 비용보다 조금만 크게 바꿔 보세요.');
    }
    ctx.onChange(render);
  });
})();
