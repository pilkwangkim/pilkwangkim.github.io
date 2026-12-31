(function chipRouting() {
  'use strict';

  const A = 'var(--cr-a)', B = 'var(--cr-b)', warn = 'var(--cr-warn)';
  const ink = 'var(--cr-ink)', fade = 'var(--cr-fade)', rule = 'var(--cr-rule)';
  const paper = 'var(--cr-paper)', tint = 'var(--cr-tint)';
  const seq = (n, f = i => i) => Array.from({length:n}, (_,i) => f(i));
  const sum = xs => xs.reduce((a,b) => a+b, 0);
  const last = xs => xs[xs.length-1];
  const key = (a,b) => a < b ? `${a}:${b}` : `${b}:${a}`;
  const pairs = xs => xs.slice(1).map((v,i) => [xs[i],v]);
  const keys = xs => pairs(xs).map(([a,b]) => key(a,b));
  const xy = (v,w) => [v%w, Math.floor(v/w)];
  const draw = (xs,f) => xs.map(f).join('');
  const line = ([x,y],[u,v],color=rule,width=1,ext='') =>
    `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color}" stroke-width="${width}" ${ext}/>`;
  const path = (pts,color,width=4,dash='') =>
    `<polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="${dash||'none'}"/>`;
  const textAt = ([x,y],s,color=ink,anchor='middle') =>
    `<text x="${x}" y="${y+5}" text-anchor="${anchor}" fill="${color}">${s}</text>`;
  const dot = ([x,y],r,color,ext='') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" ${ext}/>`;
  const rect = (x,y,w,h,color,ext='') =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${color}" ${ext}/>`;
  const diamond = ([x,y],r,c) => `<path d="M${x} ${y-r}l${r} ${r} -${r} ${r} -${r} -${r}z" fill="${c}"/>`;
  const legend = (...entries) => '<div class="cr-legend">'+draw(entries,([color,label,style='solid'])=>
    `<span style="--color:${color};--kind:${style}">${label}</span>` )+'</div>';
  const tip = msg => `<div class="cr-tip">${msg}</div>`;
  const info = msg => `<div class="cr-info">${msg}</div>`;
  const metrics = (...items) => '<div class="cr-metrics">'+draw(items,([label,v,bad])=>
    `<span>${label}<b class="${bad?'cr-warn':''}">${v}</b></span>`)+'</div>';
  const btn = (id,name,ext='') => `<button type="button" data-do="${id}" ${ext}>${name}</button>`;
  const row = (...items) => `<div class="cr-strip">${items.join('')}</div>`;
  const disabled = off => off?'disabled':'';
  const fmt = x => Number(x.toFixed(3));

  // Undirected unit-grid topology. Edge costs and forbidden moves are supplied separately.
  function grid(w,h,depth=1) {
    const edges=[], adj=seq(w*h*depth,()=>[]);
    function add(u,v) {
      edges.push([u,v]);
      adj[u].push(v); adj[v].push(u);
    }
    for(let i=0;i<adj.length;i++) {
      if(i%w<w-1) add(i,i+1);
      if(Math.floor(i/w)%h<h-1) add(i,i+w);
      if(i+w*h<adj.length) add(i,i+w*h);
    }
    return {adj,edges};
  }

  // Dijkstra is A* with h = 0. Linear extract-min makes ties deterministic on small boards.
  function shortest(adj,s,t,cost) {
    const n=adj.length,d=Array(n).fill(Infinity),done=[],prev=[];
    d[s]=0;
    while(true) {
      let u=-1;
      for(let i=0;i<n;i++) if(!done[i] && d[i]<(u<0?Infinity:d[u])) u=i;
      if(u<0) return {route:[],cost:Infinity};
      if(u===t) {
        const route=[t];
        while(u!==s) route.push(u=prev[u]);
        return {route:route.reverse(),cost:d[t]};
      }
      done[u]=true;
      for(const v of adj[u]) {
        const alt=d[u]+cost(u,v,key(u,v));
        if(alt<d[v]) { d[v]=alt; prev[v]=u; }
      }
    }
  }

  // Each queue entry owns its reservations. An expansion never blocks a sibling.
  function jointTrace(adj, nets, forget, broken) {
    const neighbors = u => adj[u].filter(v => !(broken && key(u,v)===key(8,9)));
    const distance = nets.map(net => {
      const d = [], q = [last(net)];
      d[q[0]]=0;
      for (const u of q) for (const v of neighbors(u)) {
        if (d[v]===undefined) { d[v]=d[u]+1; q.push(v); }
      }
      return d;
    });
    const frontier=[], best=new Map(), trace=[];
    const byScore=(a,b)=>a.f-b.f || a.ticket-b.ticket;
    let ticket=0;
    function enqueue(routes, used) {
      const i=routes.findIndex((r,j)=>last(r)!==last(nets[j]));
      const v=last(routes[i<0?1:i]);
      const h=sum(routes.map((r,j)=>distance[j][last(r)])), g=used.size;
      // The faulty key still checks edge legality; only duplicate detection differs.
      const id=[i,v,forget?'':[...used].sort().join('|')].join('/');
      if (best.has(id) && best.get(id)<=g) return best.get(id);
      best.set(id,g);
      frontier.push({i,v,routes,used,g,h,id,f:g+h,ticket:ticket++});
      return null;
    }
    enqueue(nets.map(r=>[r[0]]),new Set());
    while (frontier.length) {
      frontier.sort(byScore);
      const s=frontier.shift();
      if (s.g!==best.get(s.id)) continue;
      const moves=[], rejected=[];
      if (s.i>=0) for (const v of neighbors(s.v)) {
        const edge=key(s.v,v);
        if (s.used.has(edge)) continue;
        const routes=s.routes.map((r,i)=>i===s.i?[...r,v]:r);
        const previous=enqueue(routes,new Set(s.used).add(edge));
        if (previous===null) moves.push(v);
        else rejected.push({v,previous});
      }
      const pending=frontier.filter(x=>best.get(x.id)===x.g).sort(byScore);
      trace.push({...s,moves,rejected,pending});
      if (s.i<0) break;
    }
    return trace;
  }

  function mount(root,idx) {
    const ko=root.lang==='ko', tr=(en,kr)=>ko?kr:en;
    const lab=+root.dataset.cr;
    const hatchId='cr-hatch-'+idx;
    const hatch=`url(#${hatchId})`;
    const hatchDef=`<defs><pattern id="${hatchId}" width="8" height="8" patternUnits="userSpaceOnUse">
          <path d="M-1 1L1 -1M0 8L8 0M7 9L9 7" stroke="${fade}" stroke-width="1.7"/>
        </pattern></defs>`;
    const svg=(w,h,label,content) =>
      `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}">${content.includes(hatch)?hatchDef:''}${content}</svg>`;
    const slider=(id,label,min,max,step=1,unit='') =>
      `<label>${label}<output data-read="${id}" data-unit="${unit}"></output><input type="range" data-set="${id}" min="${min}" max="${max}" step="${step}" aria-label="${label}"></label>`;
    const select=(id,label,names,wide=false) =>
      `<label class="${wide?'cr-wide':''}">${label}<select data-set="${id}">${draw(names,(v,i)=>`<option value="${i}">${v}</option>`)}</select></label>`;
    function build(title,defaults,controls,view,act=()=>{}) {
      let state;
      root.innerHTML=`<div class="cr-head"><span><em>Lab 0${idx+1}</em>${title}</span>${btn('reset',tr('Reset','초기화'))}</div>
        <div class="cr-layout"><div class="cr-controls">${controls}</div><div class="cr-result" aria-live="polite"></div></div>`;
      const panel=root.querySelector('.cr-result');
      const field=id=>root.querySelector(`[data-set="${id}"]`);
      function render() {
        const focus=panel.contains(document.activeElement) && document.activeElement.dataset.do;
        panel.innerHTML=view(state,field);
        for(const input of root.querySelectorAll('[data-set]')) input.value=state[input.dataset.set];
        for(const out of root.querySelectorAll('[data-read]')) out.textContent=state[out.dataset.read]+out.dataset.unit;
        if(focus) (panel.querySelector(`[data-do="${focus}"]`)||panel.querySelector('button'))?.focus({preventScroll:true});
      }
      function dispatch(action,value) {
        if(action==='reset') state=defaults();
        act(state,action,value,dispatch);
        render();
      }
      root.addEventListener('input',e=>{
        const name=e.target.dataset.set;
        if(!name) return;
        state[name]=+e.target.value;
        dispatch(name);
      });
      root.addEventListener('click',e=>{
        const hit=e.target.closest('[data-do],[data-touch]');
        if(hit) dispatch(hit.dataset.do||hit.dataset.touch);
      });
      dispatch('reset');
    }

    if(lab===1||lab===4||lab===9) {
      // The single cycle has just two choices per net. The bottom terminals are not adjacent.
      const xyBoard=[[0,2],[1,2],[2,2],[3,2],[4,2],[5,2],[1,1],[1,0],[2,0],[3,0],[4,0],[4,1],
        [2,4],[2,3],[3,3],[3,4]].map(([x,y])=>[40+56*x,24+56*y]);
      const straight=[[0,1,2,3,4,5],[12,13,2,3,14,15]];
      const around=[[0,1,6,7,8,9,10,11,4,5],[12,13,2,1,6,7,8,9,10,11,4,3,14,15]];
      const nodes=['A₁','X','U','V','Y','A₂','L','P','Q','R','S','T','B₁','a','b','B₂'];
      const edges=[...pairs(straight[0]),...pairs(around[0].slice(1,-1)),...pairs([12,13,2]),...pairs([3,14,15])];
      const adj=seq(nodes.length,()=>[]);
      for(const [a,b] of edges) { adj[a].push(b); adj[b].push(a); }
      const complete=(route,i)=>last(route)===last(straight[i]);
      function board(routes,choices=[],reachable=[],frame=null) {
        const [a,b]=routes.map(keys);
        const common=a.filter(k=>b.includes(k));
        let body=draw(edges,([u,v])=>line(xyBoard[u],xyBoard[v],fade,2));
        if(frame?.broken) {
          const [x,y]=xyBoard[8];
          body+=rect(x+6,y-3,44,6,paper)+line([x+21,y-7],[x+35,y+7],warn,3)
            +line([x+21,y+7],[x+35,y-7],warn,3);
        }
        body+=draw(routes,(route,i)=>route.length>1?path(route.map(v=>xyBoard[v]),i?B:A,6):'');
        if(frame?.previous) {
          const [x,y]=xyBoard[frame.v];
          body+=path(frame.previous.map(v=>xyBoard[v]),ink,3,'5 5')
            +line([x+2,y],[x+51,y],warn,3,'stroke-dasharray="4 4"')
            +line([x+20,y-8],[x+36,y+8],warn,3)+line([x+20,y+8],[x+36,y-8],warn,3);
        }
        body+=draw(common,k=>{
          const [u,v]=k.split(':').map(n=>xyBoard[n]);
          return line(u,v,warn,10)+line(u,v,paper,3,'stroke-dasharray="4 5"');
        });
        body+=draw(xyBoard,(p,i)=>{
          const [x,y]=p;
          if(i===0||i===5) return dot(p,10,A)+textAt([x+(i===0?-16:16),y],nodes[i],A,i===0?'end':'start');
          if(i===12||i===15) return diamond(p,12,B)+textAt([x,y+32],nodes[i],B);
          const junction=i<=4||!!frame;
          return dot(p,junction?12:4,paper,`stroke="${ink}" stroke-width="1.4"`)
            +(junction?textAt(p,nodes[i]):'');
        });
        if(reachable.length) {
          body+=draw(reachable,i=>dot(xyBoard[i],21,'none',`stroke="${B}" stroke-width="2" stroke-dasharray="4 3"`));
        }
        if(frame) {
          body+=dot(xyBoard[frame.v],17,'none',`stroke="${frame.i===0?A:B}" stroke-width="2.5"`);
          body+=draw(frame.moves,v=>dot(xyBoard[v],16,'none',`stroke="${ink}" stroke-width="1.8" stroke-dasharray="3 3"`));
        }
        body+=draw(choices,([u,v])=>dot(xyBoard[v],16,'none',`stroke="${A}" stroke-width="2" stroke-dasharray="3 3"`)
          +line(xyBoard[u],xyBoard[v],'transparent',28,`data-touch="next${v}"`)+dot(xyBoard[v],20,'transparent',`data-touch="next${v}"`));
        return [svg(360,293,frame?.description||tr('Two nets and one upper bypass','A와 B의 경로와 위쪽 우회로'),body),common.length];
      }

      if(lab===9) {
        const trials=[[false,false],[true,false],[false,true]].map(
          ([forget,broken])=>jointTrace(adj,straight,forget,broken));
        const atU=trace=>trace.filter(s=>s.i===1 && s.v===2);
        const first=tr('First visit to U','B가 처음 U에 도착');
        const second=tr('Second visit to U','B가 다시 U에 도착');
        build(tr('One queue for both wires','두 배선을 한 번에 찾는 A*'),
          ()=>({trial:0,turn:trials[0].indexOf(atU(trials[0])[0])+1}),
          select('trial',tr('Search and map','탐색 조건'),[
            tr('Keep used edges','사용한 구간까지 기록'),
            tr('Merge by tip (bug)','위치만 비교 (오류)'),
            tr('Cut Q-R, keep edges','Q-R 차단 후 구간 기록')
          ],true)+
          slider('turn',tr('Queue pop','꺼낸 순서'),1,trials[0].length)+
          row(btn('prev',tr('Back','이전')),btn('next',tr('Next','다음')),btn('finish',tr('Outcome','결과 보기')))+
          row(btn('first',first),btn('second',second)),
          (state,field)=>{
            const trail=trials[state.trial], s=trail[state.turn-1];
            field('turn').max=trail.length;
            for(const [action,off] of Object.entries({
              prev:state.turn===1, next:s===last(trail), second:atU(trail).length<2,
              finish:s===last(trail)
            })) root.querySelector('[data-do="'+action+'"]').disabled=off;
            const reject=s.rejected[0], broken=state.trial===2, done=s.i<0;
            const previous=reject && trail.find(t=>t.i===s.i && t.v===reject.v && t.g===reject.previous);
            const current=done?tr('Both connected','두 배선 완성'):(s.i?'B':'A')+' @ '+nodes[s.v];
            const pending=done?tr('Done','완료'):s.pending.length;
            const description=s.routes.map((r,i)=>(i?'B: ':'A: ')+r.map(v=>nodes[v]).join(' → ')).join('; ');
            const [map]=board(s.routes,[],[],{...s,broken,description,previous:previous?.routes[s.i]});
            const msg=done?
              tr('The goal came out of the queue. A takes 9 steps, B takes 5. No edge is shared.',
                '두 배선을 모두 이은 후보를 꺼냈습니다. A는 9칸, B는 5칸이고 겹치는 구간은 없습니다.'):
              previous?
              tr('One more step from R would reach S in 6. The dashed route also took 6 but used U-V. Discarding the tie loses the only solution.',
                'R에서 한 칸 더 가면 S까지 6칸입니다. 점선 경로도 6칸이지만 U-V를 이미 썼습니다. 동점이라고 새 후보를 버리면 유일한 답을 놓칩니다.'):
              !s.pending.length?
              tr('No candidate remains. With Q-R missing, both nets would need U-V.',
                '모든 후보를 확인했습니다. Q-R이 끊겨 있어서 A와 B 모두 U-V를 지나야 합니다.'):
              s.i===1 && s.v===2?
              (s.moves.length?
                tr('A went around. B can use U-V and reach B₂ in three more steps.',
                   'A가 위로 돌아간 덕분에 B는 U-V를 지나 세 칸만 더 가면 B₂에 도착합니다.'):
                tr('A took both exits from U. Press Next: the queue still holds the turn at X.',
                   'U 양쪽을 A가 모두 차지했습니다. ‘다음’을 누르면 X에서 위로 꺾었던 후보가 나옵니다.')):
              s.i===0 && s.v===6?
              tr('This is the other choice at X. Its score was higher, but it stayed in the queue.',
                'X에서 위로 간 후보입니다. 점수가 더 높아도 버리지 않고 queue에 남겨 뒀습니다.'):
              s.i===1 && s.v===12?
              tr('A is complete in this candidate only. Start B at no extra cost.',
                '지금 꺼낸 후보에서만 A의 경로가 정해졌습니다. B₁에서 새로 시작할 때는 비용이 들지 않습니다.'):
              !s.moves.length?
              tr('No unused exit here. The next candidate may follow a different path.',
                '여기서 더 갈 수 없습니다. 다른 경로로 온 후보가 아직 남아 있습니다.'):
              tr('The solid ring marks the tip. Dotted rings show the next steps added to the queue.',
                '실선으로 둘러싼 점이 지금 위치입니다. 점선으로 표시한 곳까지 한 칸씩 더 간 후보들을 queue에 넣었습니다.');
            return map+metrics([tr('Current','현재'),current],
              [tr('g + h = f','g + h = f'),s.g+' + '+s.h+' = '+s.f],
              [tr('Still queued','남은 후보'),pending,!pending])+tip(msg)+
              (done||!s.pending.length?'':info(tr('Next in queue: ','다음 후보: ')+s.pending.map(t=>
                (t.i===-1?tr('Goal','목표'):(t.i?'B':'A')+'@'+nodes[t.v])+' (f='+t.f+')').join(', ')));
          },(s,id)=>{
            const trail=trials[s.trial], visits=atU(trail);
            if(id==='first'||id==='second') s.turn=trail.indexOf(visits[+(id==='second')])+1;
            if(id==='prev') s.turn--;
            if(id==='next') s.turn++;
            if(id==='finish'||id==='trial') s.turn=trail.length;
          });
        return;
      }

      if(lab===1) {
        const empty=()=>[[0],[12]];
        function next(s) {
          const route=s.routes[s.net],u=last(route);
          if(complete(route,s.net)) return [];
          const blocked=keys(s.routes[1-s.net]);
          return adj[u].filter(v=>!route.includes(v)&&!blocked.includes(key(u,v))).map(v=>[u,v]);
        }
        build(tr('Which pair goes first?','어느 쪽부터 연결할까요?'),()=>({routes:empty(),net:0,mode:'manual'}),
          row(btn('a',tr('A first','A 먼저')),btn('b',tr('B first','B 먼저')),btn('both',tr('Independent paths','각각 최단 경로 찾기')))+
          select('net',tr('Draw by hand','직접 연결'),['A','B'])+
          row(btn('undo',tr('Undo edge','한 칸 취소')),btn('clear',tr('Erase net','선택한 net 지우기')))+
          info(tr('Tap a blue dotted node or choose a step below the map. Each edge can carry one net.',
            '파란 점선으로 둘러싼 점을 누르거나 그림 아래에서 방향을 고르세요. 한 구간에는 배선이 한 가닥만 지나갈 수 있습니다.')),
          s=>{
            const choices=next(s);
            const done=s.routes.map(complete);
            const [map,over]=board(s.routes,choices,s.mode==='a'?[12,13,2]:[]);
            const nextButtons=choices.map(([u,v])=>{
              const [x,y]=xyBoard[u],[a,b]=xyBoard[v];
              const label=x<a?tr('Right','오른쪽'):x>a?tr('Left','왼쪽'):y<b?tr('Down','아래'):tr('Up','위');
              return btn('next'+v,label+(v<6||v===15?' '+nodes[v]:''));
            });
            const detail=over?tr('Both selected paths use the striped edge. Erase A and try a detour.','빨간색으로 표시한 구간에서 두 경로가 겹칩니다. A를 지우고 위쪽 길로 다시 연결해 보세요.'):
              done.every(Boolean)?tr('Both pairs are connected. The two paths share no edges.','두 쌍을 모두 연결했습니다. 겹치는 구간도 없습니다.'):
              s.mode==='a'?tr('Orange rings mark the nodes B₁ can reach. A already occupies both exits from U.','B₁에서 갈 수 있는 곳을 주황색 점선으로 표시했습니다. U에서는 양쪽 길을 이미 A가 쓰고 있어 더 갈 수 없습니다.'):
              done[s.net]?tr('Choose the other net to continue.','이제 다른 net을 선택해 연결해 보세요.'):
              choices.length?tr('Choose a step for ','다음 칸을 골라 주세요. 선택한 net: ')+(s.net?'B':'A'):
              tr('No unused edge ahead. Undo a step or erase a net.','더 갈 수 있는 길이 없습니다. 한 칸 되돌리거나 배선을 지워 보세요.');
            return map+(nextButtons.length?row(...nextButtons):'')+tip(detail)+metrics(
              [tr('A length','A 길이'),s.routes[0].length-1],[tr('B length','B 길이'),s.routes[1].length-1],
              [tr('Connected','연결 완료'),`${done.filter(Boolean).length} / 2`],
              [tr('Shared edges','겹친 edge'),over,over]);
          },(s,id)=>{
            s.mode=id;
            if(['a','b','both'].includes(id)) {
              s.routes=empty(); s.net=id==='a'?1:0;
              const used=new Set();
              for(const i of id==='b'?[1,0]:[0,1]) {
                const r=shortest(adj,straight[i][0],last(straight[i]),(u,v,k)=>used.has(k)?Infinity:1).route;
                if(r.length) s.routes[i]=r;
                if(id!=='both') for(const k of keys(r)) used.add(k);
              }
            }
            if(id.startsWith('next')) {
              const v=+id.slice(4);
              if(next(s).some(pair=>pair[1]===v)) s.routes[s.net].push(v);
            }
            if(id==='undo'&&s.routes[s.net].length>1) s.routes[s.net].pop();
            if(id==='clear') s.routes[s.net]=[straight[s.net][0]];
          });
      } else {
        build(tr('A toll on U-V','U-V에 추가 비용을 매기면?'),()=>({p:0,ties:0}),
          slider('p',tr('Extra cost p','추가 비용 p'),0,12,.5)+
          select('ties',tr('When costs tie','비용이 같을 때'),[tr('Via U-V','U-V 경유'),tr('Detour','우회')])+
          info(tr('Each net chooses independently. Check p = 4, 5, 8 and 9.','A와 B는 서로의 경로와 상관없이 각자 비용이 가장 적게 드는 길을 고릅니다. p를 4, 5, 8, 9로 바꿔 보세요.')),
          s=>{
            const costs=straight.map((r,i)=>[r.length-1+s.p,around[i].length-1]);
            const picks=costs.map(([d,l])=>d<l?0:d>l?1:s.ties);
            const routes=picks.map((det,i)=>(det?around:straight)[i]);
            const [map,over]=board(routes);
            const costPlot=svg(360,106,tr('Costs via U-V versus the detour','U-V를 지날 때와 우회할 때의 비용 비교'),
              draw(costs,(cs,i)=>draw(cs,(c,j)=>{
                const y=13+53*i+23*j,col=i?B:A;
                return textAt([5,y],`${i?'B':'A'} ${j?tr('detour','우회'):'U-V'}`,ink,'start')+
                  rect(85,y-5,c*13,10,j===picks[i]?col:'none',`stroke="${col}" stroke-width="1.5"`)+textAt([95+c*13,y],c,col,'start');
              })));
            return map+costPlot+metrics([tr('Wirelength','총길이'),sum(routes.map(r=>r.length-1))],
              [tr('Priced total','비용 합계'),sum(costs.map(cs=>Math.min(...cs)))],['Overflow',over,over])+
              tip((s.p===4||s.p===8?tr('Tie. Try the other rule. ','한쪽 net에서 두 경로의 비용이 같습니다. 선택 기준을 바꿔 보세요. '):'')+
                (over===7?tr('Both take the upper bypass.','두 net이 모두 위쪽 우회로를 택했습니다.'):
                over?tr('Both take U-V.','두 net이 모두 U-V를 지납니다.'):tr('Only A detours.','A만 우회합니다.')));
          });
      }
    }

    if(lab===2) {
      const w=9,h=7,n=w*h,net=grid(w,h,2),src=w*3,dst=src+8;
      const pos=v=>[24+39*(v%w),20+39*Math.floor((v%n)/w)];
      const names=[tr('Both layers','두 층 겹쳐 보기'),'M1','M2'];
      build(tr('Go around or change layers?','돌아갈까요, 층을 바꿀까요?'),
        ()=>({via:1,layers:1,preferred:0,block:1,display:0}),
        slider('via',tr('Cost per via','Via 하나당 비용'),0,6,.5)+
        select('layers',tr('Available','사용할 층'),['M1','M1 + M2'])+
        select('preferred',tr('Step costs','이동 비용'),[tr('Unit steps','방향 무관 1'),tr('M1 ↔, M2 ↕','M1 ↔, M2 ↕'),tr('M1 ↕, M2 ↔','M1 ↕, M2 ↔')])+
        select('block',tr('Block M1','M1 장애물'),[tr('None','없음'),tr('3 rows','3행'),tr('5 rows','5행')])+
        select('display',tr('Show','표시할 층'),names)+
        info(tr('With arrow settings, a step along the arrow costs 1. A perpendicular step costs 2.','이동 비용에서 화살표를 고르면 그 방향으로는 한 칸에 1, 수직 방향으로는 2가 듭니다.')),
        (s,field)=>{
          if(!s.layers) s.display=1;
          field('display').disabled=field('via').disabled=!s.layers;
          const blocked=v=>s.block&&v<n&&Math.abs(v%w-4)<=1&&Math.abs(Math.floor(v/w)-3)<=s.block;
          const edgeCost=(a,b)=>{
            if(blocked(a)||blocked(b)||(!s.layers&&(a>=n||b>=n))) return Infinity;
            const d=Math.abs(a-b);
            if(d===n) return s.via;
            const nonPreferred=(a<n)===(d===w);
            return 1+(s.preferred && nonPreferred===(s.preferred===1)?1:0);
          };
          const {route,cost}=shortest(net.adj,src,dst,edgeCost);
          // Cheapest straight crossing with two vias. If M2 charges double
          // horizontally, minimize its span: four steps over three blocked
          // columns, or one step when M1 is clear. Otherwise use all of M2.
          const m1=shortest(net.adj,src,dst,(a,b)=>b<n?edgeCost(a,b):Infinity).cost;
          const across=8+(s.preferred===1?(s.block?4:1):0)+2*s.via;
          const comparison=s.layers?svg(360,54,tr('Cost on M1 versus a straight crossing with two vias','M1에만 배선할 때와 via 두 개로 M2를 거쳐 직진할 때의 비용 비교'),
            draw([m1,across],(value,i)=>{
              const y=14+i*26, chosen=cost===value, color=i?B:A;
              return textAt([5,y],i?tr('Two vias','Via 두 개'):tr('M1 only','M1만 사용'),ink,'start')+
                rect(89,y-5,value*9,10,chosen?color:'none',`stroke="${color}" stroke-width="1.5"`)+
                textAt([98+value*9,y],value,color,'start');
            })):'';
          const steps=pairs(route),vias=steps.filter(([a,b])=>Math.abs(a-b)===n);
          const show=layer=>!s.display||s.display===layer;
          const gridLines=draw(seq(w),x=>line(pos(x),pos(x+w*6)))+draw(seq(h),y=>line(pos(y*w),pos(y*w+8)));
          const body=gridLines+(show(1)&&s.block?rect(123,119-39*s.block,114,36+78*s.block,hatch,`stroke="${fade}"`):'')+
            draw(steps,([a,b])=>Math.abs(a-b)===n||!show(a<n?1:2)?'':line(pos(a),pos(b),a<n?A:B,6,
              'stroke-linecap="round"'+(a>=n?' stroke-dasharray="8 8"':'')))+
            (show(1)?draw([src,dst],v=>dot(pos(v),13,A)):'')+
            draw(vias,([v])=>{
              const [x,y]=pos(v);
              return rect(x-7,y-7,14,14,paper,`stroke="${ink}" stroke-width="2.5"`)+rect(x-3,y-3,6,6,ink);
            });
          return svg(360,271,tr('Two-layer route with square vias','배선 경로와 정사각형으로 표시한 via 위치'),body)+
            legend([A,'M1'],[B,'M2','dashed'],[ink,'Via'])+comparison+
            metrics([tr('Planar steps','평면 이동'),steps.length-vias.length],['Via',vias.length],[tr('Cost','총비용'),cost])+
            tip((s.layers&&s.display?tr('Totals include both layers. ','두 층을 합산한 값입니다. '):'')+
              (s.layers&&m1===across?tr('Both routes cost the same. ','두 경로의 비용이 같습니다. '):'')+
              (vias.length?tr('Each square marks a change of layer.','정사각형은 층을 바꾸는 지점입니다.'):
              s.display===2?tr('No M2 segments. Select M1 to see the route.','M2에는 배선이 없습니다. M1을 선택하면 경로를 볼 수 있습니다.'):tr('The entire route is on M1.','M1만 이용합니다.')));
        },(s,id)=>{ if(id==='layers') s.display=0; });
    }

    if(lab===3) {
      const w=7,h=5,n=w*h,{adj}=grid(w,h);
      const pos=v=>[36+(v%w)*48,22+(h-1-Math.floor(v/w))*48];
      const distance=(u,v)=>Math.abs(u%w-v%w)+Math.abs(Math.floor(u/w)-Math.floor(v/w));
      function branches(pins,star,horizontal) {
        const used=[pins[0]],edges=new Set();
        let weight=0;
        while(used.length<pins.length) {
          let best=Infinity,start,end;
          for(const u of star?[pins[0]]:used) for(const v of pins) {
            if(!used.includes(v)&&distance(u,v)<best) {start=u; end=v; best=distance(u,v);}
          }
          used.push(end); weight+=best;
          // Cost is the abstract pair sum. Count a shared physical edge only once.
          while(start!==end) {
            const dy=Math.floor(end/w)-Math.floor(start/w);
            const dx=end%w-start%w;
            const next=start+((horizontal?dx!==0:dy===0)?Math.sign(dx):Math.sign(dy)*w);
            edges.add(key(start,next)); start=next;
          }
        }
        return {edges,weight};
      }

      // D[mask][v] connects terminals in mask and v. Split at a branch, then
      // propagate that cost along unit edges to every possible root.
      function exact(pins) {
        const full=(1<<pins.length)-1;
        const D=[],pred=[];
        for(let mask=1;mask<=full;mask++) {
          const d=D[mask]=Array(n).fill(Infinity), p=pred[mask]=Array(n).fill(0);
          if((mask&(mask-1))===0) d[pins[Math.log2(mask)]]=0;
          for(let left=(mask-1)&mask;left;left=(left-1)&mask) {
            const right=mask^left;
            if(left>right) continue;
            for(let v=0;v<n;v++) {
              const value=D[left][v]+D[right][v];
              if(value<d[v]) { d[v]=value; p[v]=-left; }
            }
          }
          const done=[];
          for(let k=0;k<n;k++) {
            let u=-1;
            for(let v=0;v<n;v++) if(!done[v]&&(u<0||d[v]<d[u])) u=v;
            done[u]=true;
            for(const v of adj[u]) if(d[u]+1<d[v]) {d[v]=d[u]+1; p[v]=u+1;}
          }
        }
        const edges=new Set();
        function trace(mask,v) {
          const prev=pred[mask][v];
          if(prev<0) { trace(-prev,v); trace(mask^(-prev),v); }
          if(prev>0) { edges.add(key(v,prev-1)); trace(mask,prev-1); }
        }
        trace(full,pins[0]);
        return {edges,weight:D[full][pins[0]]};
      }
      const initial=[0,4,23,20,28,32];
      const names=[tr('From A','A에서 각각 연결'),'Manhattan MST','Steiner'];
      const letters='ABCDEF';
      build(tr('Move a pin, reroute the tree','Pin을 옮기면 배선은 어떻게 달라질까요?'),
        ()=>({count:3,pins:initial.slice(),pin:2,x:2,y:3,which:2,first:0,collision:false}),
        row(btn('corners',tr('Four corners','꼭짓점 네 곳에 배치')))+
        slider('count',tr('Pin count','Pin 개수'),3,6)+select('pin',tr('Move pin','옮길 pin'),letters.split(''))+
        slider('x','x',0,w-1)+slider('y','y',0,h-1)+select('which',tr('Draw','그릴 경로'),names,true)+
        select('first',tr('L bends: A and MST','먼저 갈 방향 (A에서 각각 연결, MST)'),[tr('Vertical first','세로 먼저'),tr('Horizontal first','가로 먼저')],true)+
        info(tr('Tap a grid point for the selected pin, or use x and y.','옮길 pin을 고른 뒤 격자에서 원하는 곳을 누르거나 x와 y를 조절하세요.')),
        (s,field)=>{
          const pins=s.pins.slice(0,s.count);
          [...field('pin').options].forEach((opt,i)=>opt.disabled=i>=s.count);
          const methods=[branches(pins,true,s.first),branches(pins,false,s.first),exact(pins)];
          const {edges}=methods[s.which];
          const span=vs=>Math.max(...vs)-Math.min(...vs);
          const xx=pins.map(v=>pos(v)[0]),yy=pins.map(v=>pos(v)[1]);
          const hpwl=(span(xx)+span(yy))/48;
          const degree=Array(n).fill(0);
          const wiring=draw([...edges],k=>{
            const [a,b]=k.split(':').map(Number); degree[a]++; degree[b]++;
            return line(pos(a),pos(b),A,6,'stroke-linecap="round"');
          });
          const content=draw(seq(w),x=>line(pos(x),pos(4*w+x))+textAt([pos(x)[0],238],x))+
            draw(seq(h),y=>line(pos(y*w),pos(y*w+w-1))+textAt([10,pos(y*w)[1]],y))+
            rect(Math.min(...xx),Math.min(...yy),span(xx),span(yy),'none',`stroke="${fade}" stroke-width="2" stroke-dasharray="5 4"`)+wiring+
            draw(seq(n),v=>!pins.includes(v)&&degree[v]>2?diamond(pos(v),8,B):'')+
            draw(pins,(v,i)=>(s.pin===i?dot(pos(v),16,'none',`stroke="${B}" stroke-width="2"`):'')+
              dot(pos(v),12,A)+textAt(pos(v),letters[i],paper))+
            draw(seq(n),v=>dot(pos(v),22,'transparent',`data-touch="pos${v}"`));
          return svg(360,254,tr('Grid with pins and shared branches','Pin과 배선 분기점이 표시된 격자'),content)+
            (s.collision?tip(tr('Another pin is already there. Choose an empty point.','그 자리에는 이미 다른 pin이 있습니다. 빈 곳을 골라 주세요.')):'')+
            metrics(['HPWL',hpwl],[tr('Drawn edges','표시된 edge 수'),edges.size])+
            draw(methods,({edges:e,weight},i)=>`<div class="cr-comparison"><b>${names[i]}</b><span>${i===2?tr('Minimum ','최소 길이 '):tr('Pair sum ','거리 합 ')}${weight} / ${tr('Union ','중복 제외 ')}${e.size}</span></div>`)+
            info(tr('Dashed box: pin bounds. Diamonds: branch points outside the pin set. The pair sum counts repeated segments.','점선은 모든 pin을 둘러싼 가장 작은 직사각형입니다. Pin이 없는 곳에서 배선이 갈라지면 마름모로 표시합니다. 거리 합을 구할 때는 겹치는 구간도 경로마다 따로 셉니다.'));
        },(s,id)=>{
          if(id==='corners') Object.assign(s,{pins:[0,4,21,25,28,32],count:4,pin:2,which:2});
          if(id==='first'&&s.which===2) s.which=1;
          if(id==='count'&&s.pin>=s.count) s.pin=s.count-1;
          s.collision=false;
          if(id==='x'||id==='y'||id.startsWith('pos')) {
            let v=id.startsWith('pos')?+id.slice(3):s.y*w+s.x;
            if(id==='x'||id==='y') {
              const idx=id==='x'?0:1,axis=xy(v,w)[idx],delta=axis-xy(s.pins[s.pin],w)[idx];
              if(Math.abs(delta)===1) {
                // Arrow-key moves can skip occupied cells without stacking two pins.
                let p=axis;
                while(s.pins.slice(0,s.count).includes(v)&&p+delta>=0&&p+delta<(idx?h:w)) {
                  p+=delta; v+=delta*(idx?w:1);
                }
              }
            }
            const old=s.pins.indexOf(v);
            if(old>=0&&old<s.count&&old!==s.pin) s.collision=true;
            else {
              if(old>=s.count) s.pins[old]=s.pins[s.pin];
              s.pins[s.pin]=v;
            }
          }
          [s.x,s.y]=xy(s.pins[s.pin],w);
        });
    }

    if(lab===5) {
      const w=11,h=7,{adj,edges}=grid(w,h), limit=18;
      const pos=v=>[30+(v%w)*30,17+Math.floor(v/w)*30];
      const letters='ABCDEF',colors=[A,B,'#228572','#9765c7','#b38412','#65788f'];
      const methods=[tr('Independent','각각 최단 경로'),tr('Hard capacity','순서대로 자리 확보'),tr('Present cost','현재 비용만 반영'),tr('Present + history','현재 + 누적 비용')];
      const setup=()=>({method:3,count:4,cap:1,placement:0,order:0,block:2,alpha:1,beta:1,mode:0});
      const blocked=(v,s)=>s.block&&Math.abs(v%w-5)<=1&&Math.abs(Math.floor(v/w)-3)<s.block;
      const terminals=s=>seq(s.count,i=>[[3,2,4,1,5,0][i]*w,
        [[3,2,4,1,5,0],[3,4,2,5,1,6],[6,5,4,3,2,1]][s.placement][i]*w+10]);
      function sweep(s,initial) {
        const nets=terminals(s);
        const order=seq(nets.length);
        if(s.order) order.reverse();
        const {routes,use,history}=s;
        const update=(r,d)=>keys(r).forEach(k=>use.set(k,(use.get(k)||0)+d));
        for(const i of order) {
          update(routes[i],-1);
          routes[i]=shortest(adj,...nets[i],(a,b,k)=>{
            if(blocked(a,s)||blocked(b,s)) return Infinity;
            const excess=Math.max(0,(use.get(k)||0)+1-s.cap);
            if(s.method===1&&excess) return Infinity;
            if(initial||s.method<2) return 1;
            return 1+s.alpha*excess+(s.method===3?s.beta*(history.get(k)||0):0);
          }).route;
          update(routes[i],1);
        }
        let overflow=0;
        for(const [k,n] of use) if(n>s.cap) {
          overflow+=n-s.cap;
          history.set(k,(history.get(k)||0)+n-s.cap);
        }
        const missing=routes.filter(r=>!r.length).length;
        s.samples.push({overflow,missing,length:sum(routes.map(r=>Math.max(0,r.length-1)))});
      }
      const finished=s=>s.method<2||s.samples.length>limit||(!last(s.samples).overflow&&!last(s.samples).missing);
      function picture(s) {
        const tracks=new Map(),nets=terminals(s);
        s.routes.forEach((r,i)=>keys(r).forEach(k=>{
          if(!tracks.has(k)) tracks.set(k,[]);
          tracks.get(k).push(i);
        }));
        let body=draw(edges,([a,b])=>blocked(a,s)||blocked(b,s)?'':line(pos(a),pos(b)))+
          (s.block?rect(136,123-s.block*30,88,60*s.block-32,hatch,`stroke="${fade}"`):'');
        // Keep each route continuous when a shared edge splits into branches.
        // The central span of each edge shows the distinct nets using it.
        if(!s.mode) body+=draw(s.routes,(r,i)=>{
          if(!r.length) return '';
          const pts=[pos(r[0])];
          let horizontal=null;
          for(const [a,b] of pairs(r)) {
            const users=tracks.get(key(a,b));
            const shift=(users.indexOf(i)-(users.length-1)/2)*3.6;
            const [x,y]=pos(a),[u,v]=pos(b);
            const dx=Math.sign(u-x),dy=Math.sign(v-y);
            const ox=dx?0:shift,oy=dy?0:shift;
            const prev=last(pts);
            if(horizontal!==null&&horizontal!==!!dx) {
              pts.push(dx?[prev[0],y+oy]:[x+ox,prev[1]]);
            }
            horizontal=!!dx;
            pts.push([x+ox+dx*10,y+oy+dy*10],[u+ox-dx*10,v+oy-dy*10]);
          }
          pts.push(pos(last(r)));
          return path(pts,colors[i],3.3);
        });
        for(const [a,b] of edges) {
          const k=key(a,b),users=tracks.get(k)||[];
          if(!users.length) continue;
          const over=users.length-s.cap;
          if(s.mode===1) body+=line(pos(a),pos(b),over>0?warn:users.length===s.cap?A:fade,over>0?8:4);
          else if(s.mode>=2) {
            if(!users.includes(s.mode-2)) continue;
            body+=line(pos(a),pos(b),colors[s.mode-2],5,'stroke-linecap="round"');
          }
          if(over>0) {
            const [x,y]=pos(a);
            body+=diamond([x+(b-a===1?15:0),y+(b-a===w?15:0)],6,warn);
          }
        }
        body+=draw(nets,([a,b],i)=>draw([a,b],(v,j)=>{
          const [x,y]=pos(v),color=s.mode>=2&&s.mode-2!==i?fade:colors[i];
          return dot([x,y],6,s.routes[i].length?color:paper,`stroke="${color}" stroke-width="2"`)+textAt([x+(j?18:-18),y],letters[i],color);
        }));
        return svg(360,214,tr('Nets crossing the grid around a central blockage','중앙 장애물 양쪽의 pin과 경로'),body);
      }
      function historyChart(s) {
        const plot=(label,k,y,top,color)=>{
          const pts=s.samples.map((a,i)=>[52+i*16,y+46-46*a[k]/top]);
          return textAt([4,y-20],label,ink,'start')+
            textAt([43,y],top,ink,'end')+textAt([43,y+46],0,ink,'end')+
            line([52,y],[340,y])+line([52,y+46],[340,y+46],fade)+
            path(pts,color,2)+draw(pts,p=>dot(p,3,color));
        };
        return svg(360,211,tr('Overflow and length by sweep','반복 횟수에 따른 overflow와 총길이'),
          plot('Overflow','overflow',36,Math.max(10,...s.samples.map(r=>r.overflow)),warn)+
          plot(tr('Routed length','연결한 배선의 총길이'),'length',126,Math.max(110,...s.samples.map(r=>r.length)),A)+
          draw([0,6,12,18],i=>textAt([52+i*16,193],i))+textAt([3,193],tr('Pass','회차'),ink,'start'));
      }
      let timer=null;
      function stop() { clearInterval(timer); timer=null; }
      build(tr('Rip up and reroute','다시 배선하면 혼잡이 줄어들까요?'),setup,
        select('method',tr('Routing method','배선 방식'),methods,true)+
        slider('count',tr('Nets','Net 수'),2,6)+slider('cap',tr('Capacity','Edge당 용량'),1,3)+
        select('placement',tr('Right pins','오른쪽 pin'),[tr('Aligned','같은 높이'),tr('Mirrored','위아래 반전'),tr('Offset','아래로 이동')])+
        select('order',tr('Order','배선 순서'),[tr('A first','A 먼저'),tr('Reverse','역순')])+
        select('block',tr('Blockage','장애물'),[tr('None','없음'),'3 × 1','3 × 3','3 × 5'])+
        select('mode',tr('Show','화면'),[tr('Routes','경로'),tr('Congestion','혼잡도'),...letters.split('').map(name=>'Net '+name)])+
        slider('alpha',tr('Present α','현재 α'),0,8,.5)+slider('beta',tr('History β','누적 β'),0,4,.5)+
        row(btn('step',tr('Step','한 단계')),btn('run',tr('Run','실행')),btn('back',tr('Rewind','처음부터'))),
        (s,field)=>{
          field('alpha').disabled=s.method<2;
          field('beta').disabled=s.method!==3;
          field('order').disabled=!s.method;
          [...field('mode').options].forEach((opt,i)=>opt.disabled=i>=2+s.count);
          const control=id=>root.querySelector(`[data-do="${id}"]`);
          control('step').disabled=finished(s)||!!timer;
          control('run').disabled=finished(s);
          control('run').textContent=timer?tr('Pause','일시 정지'):tr('Run','실행');
          const {overflow,length,missing}=last(s.samples);
          return picture(s)+(s.mode===1?legend([fade,tr('Spare','여유')],[A,tr('Full','가득 참')],[warn,tr('Over','초과')]):'')+
            (s.mode>=2?info(tr('Only this path is shown. Totals include all nets.','선택한 net의 경로만 표시합니다. 아래 수치는 전체 net을 기준으로 계산합니다.')):'')+
            info(tr('Diamonds mark overloaded edges. Open circles mark unrouted pins.','용량을 초과한 구간은 마름모로, 연결하지 못한 pin은 빈 원으로 표시합니다.'))+
            metrics([tr('Pass','회차'),s.samples.length-1],['Overflow',overflow,overflow],[tr('Unrouted','미연결'),missing,missing],[tr('Length','연결한 길이'),length])+
            (s.method>=2?historyChart(s):'')+
            tip(missing?tr('A missing route contributes no demand or length. Zero overflow alone does not mean success.','연결하지 못한 net은 배선 길이와 구간별 demand를 계산할 때 제외합니다. 그래서 overflow가 0이어도 연결되지 않은 net이 있을 수 있습니다.'):
              !overflow?tr('All nets fit the edge capacities.','모든 net을 연결했고, 용량을 초과한 구간도 없습니다.'):
              s.method<2?tr('Now try rerouting with a penalty.','배선 방식을 바꿔 혼잡한 구간에 추가 비용을 매겨 보세요.'):
              finished(s)?tr('The sweep limit was reached. This does not prove infeasibility.','정해진 횟수만큼 다시 배선했지만 여전히 용량을 초과한 구간이 있습니다. 아직 해가 없다고 단정할 수는 없습니다.'):
              tr('Pass 0 ignores congestion. Each step reroutes all nets in order, then adds excess demand to history.','0회차에는 각 net의 최단 경로를 따로 찾습니다. 그다음부터는 매번 모든 net을 차례로 다시 연결한 뒤 구간별 초과량을 누적합니다.'));
        },(s,id,_,dispatch)=>{
          if(id==='run') {
            if(timer) stop();
            else timer=setInterval(()=>dispatch('step'),420);
          } else if(id==='step') {
            if(!finished(s)) sweep(s,false);
            if(finished(s)) stop();
          } else if(id!=='mode') {
            stop();
            if(s.mode>=2+s.count) s.mode=0;
            // Reprice the same pass instead of presenting an unchanged initial map.
            const replay=(id==='alpha'||id==='beta'||(id==='order'&&s.method>=2))?Math.max(1,s.samples.length-1):0;
            Object.assign(s,{samples:[],history:new Map(),use:new Map(),routes:seq(s.count,()=>[])});
            sweep(s,true);
            for(let i=0;i<replay&&!finished(s);i++) sweep(s,false);
          }
        });
    }

    if(lab===6) {
      const w=7,h=5,net=grid(w,h),pos=v=>[28+50*(v%w),25+50*Math.floor(v/w)];
      const endpoints=[[0,6],[8,11],[14,20],[24,27],[28,32]];
      build(tr('Find a cut that proves failure','어느 경계에서 자리가 부족할까요?'),
        ()=>({cut:3,block:3,closed:2,count:4,column:7}),
        slider('cut',tr('Cut after column','이 열 오른쪽에 cut'),1,w-1)+
        slider('block',tr('Block after column','이 열 오른쪽에 장애물'),1,w-1)+
        slider('closed',tr('Blocked crossings','막힌 구간 수'),0,h)+slider('count',tr('Nets','Net 수'),2,5)+
        slider('column',tr('Right pin of A: column','A 오른쪽 pin의 열'),2,w)+
        info(tr('Tap between columns to move the cut. Each unblocked crossing has capacity 1.','열 사이를 눌러 cut을 옮겨 보세요. 막히지 않은 구간마다 배선 한 가닥이 지나갈 수 있습니다.')),
        s=>{
          const blockedRows=[2,1,3,0,4].slice(0,s.closed);
          const crossing=(u,v)=>u%w<s.cut&&v%w>=s.cut;
          const pairs=[[0,s.column-1],...endpoints.slice(1,s.count)];
          const required=pairs.filter(([u,v])=>crossing(u,v)).length;
          const x=3+s.cut*50, available=h-(s.cut===s.block?s.closed:0);
          const body=line([x,7],[x,241],B,2.5,'stroke-dasharray="6 4"')+
            draw(net.edges,([u,v])=>{
              if(v===u+1&&u%w===s.block-1&&blockedRows.includes(Math.floor(u/w))) {
                return rect(pos(u)[0]+15,pos(u)[1]-10,20,20,hatch,`stroke="${fade}"`);
              }
              return crossing(u,v)?line(pos(u),pos(v),A,4):line(pos(u),pos(v),fade,1.5);
            })+
            draw(pairs,([u,v],i)=>draw([u,v],n=>{
              const col=crossing(u,v)?A:fade;
              return dot(pos(n),13,col)+textAt(pos(n),'ABCDE'[i],paper);
            }))+draw(seq(w),i=>textAt([28+i*50,254],i+1))+
            draw(seq(w-1),i=>rect(31+i*50,2,44,237,'transparent',`data-touch="cut${i+1}"`));
          return svg(360,270,tr('Vertical cut and available crossings','세로로 그은 cut과 그 경계를 건널 수 있는 구간'),body)+
            legend([B,'Cut','dashed'],[A,tr('Must cross / usable edge','건너야 하는 net / 건널 수 있는 구간')])+
            metrics([tr('Must cross','필요한 자리'),required],['Capacity',available],[tr('Shortfall','부족한 자리'),Math.max(0,required-available),required>available])+
            tip(required>available?tr('This cut rules out any complete routing.','이 경계를 건널 자리가 모자랍니다. 어떤 경로를 택해도 모든 net을 연결할 수 없습니다.'):
              tr('This cut does not rule out a solution. Try another column.','이 경계에는 자리가 충분합니다. 다른 경계에서도 그런지 확인해 보세요.'));
        },(s,id)=>{ if(id.startsWith('cut')&&id.length>3) s.cut=+id.slice(3); });
    }

    if(lab===7) {
      build(tr('Does the via fit?','이 자리에 via를 놓을 수 있을까요?'),
        ()=>({w:6,offset:0,e:2,space:3,d:7}),
        slider('w',tr('M2 width w','M2 폭 w'),2,10)+
        slider('offset',tr('Pin offset ↓','Pin 위치 ↓'),-4,4)+
        slider('e',tr('Enclosure e','Enclosure e'),1,3)+
        slider('space',tr('Spacing s','최소 간격 s'),1,5)+
        slider('d',tr('Neighbor distance d','이웃 배선까지 d'),5,10)+
        info(tr('One square cut (side 2), one M1 pin (side 8). d is measured from the M2 centerline to the near edge of the upper wire. All lengths use the same arbitrary unit.',
          'Via cut과 M1 pin은 모두 정사각형입니다. 한 변의 길이는 각각 2와 8입니다. d는 M2 중심선에서 위쪽 배선의 아랫변까지의 거리입니다. 길이는 모두 같은 단위로 잽니다.')),
        s=>{
          const x=180,y=152,u=10,halfW=u*s.w/2,top=y-u*s.d,halfBox=u*(1+s.e);
          const pinTop=y+u*(s.offset-4),m1=3-Math.abs(s.offset),m2=s.w/2-1,gap=s.d-s.w/2;
          const fail=m1<s.e||m2<s.e||gap<s.space;
          const boxColor=m1<s.e||m2<s.e?warn:ink,spaceColor=gap<s.space?warn:fade;
          const body=rect(16,top-30,328,30,B,'fill-opacity=".22"')+
            rect(16,top-30,328,30,'none',`stroke="${B}" stroke-width="1.8"`)+
            textAt([26,top-15],tr('Other M2 net','다른 net의 M2'),ink,'start')+
            rect(16,top,328,s.space*u,hatch,`stroke="${spaceColor}" stroke-dasharray="4 3"`)+
            rect(x-40,pinTop,80,80,A,`fill-opacity=".45" stroke="${A}" stroke-width="2"`)+
            rect(16,y-halfW,328,2*halfW,B,`fill-opacity=".32" stroke="${B}" stroke-width="2"`)+
            line([102,y],[258,y],B,1,'stroke-dasharray="5 4"')+
            rect(x-halfBox,y-halfBox,2*halfBox,2*halfBox,'none',`stroke="${boxColor}" stroke-width="3" stroke-dasharray="7 4"`)+
            rect(x-10,y-10,20,20,ink)+line([x-8,y-8],[x+8,y+8],paper,1.5)+line([x+8,y-8],[x-8,y+8],paper,1.5)+
            line([268,top],[268,y-halfW],spaceColor,2)+draw([top,y-halfW],v=>line([261,v],[275,v],spaceColor,2))+
            rect(279,(top+y-halfW)/2-10,57,20,paper)+textAt([307,(top+y-halfW)/2],`g=${gap}`,gap<s.space?warn:ink)+
            textAt([65,y],`w=${s.w}`)+textAt([290,y],`d=${s.d}`)+
            line([105,235],[x-40,pinTop+73],A,1.5)+textAt([97,239],'M1 pin',A,'end');
          const check=(val,min)=>`${val} ${val<min?'<':'≥'} ${min}`;
          return svg(360,265,tr('Pin, via and upper metal spacing','M1 pin과 via의 위치, 위쪽 배선과의 간격'),body)+
            legend([A,'M1'],[B,'M2'],[boxColor,tr('Via + enclosure','Via와 enclosure'),'dashed'])+
            info(tr('Hatching excludes other M2 wires. Both metals must cover the dashed square. Each margin is measured from the via cut to the nearest metal edge.',
              '빗금 친 곳에는 다른 M2 배선을 놓을 수 없습니다. M1과 M2가 각각 점선 사각형 전체를 덮어야 합니다. 여유 폭은 via cut 둘레에서 metal이 가장 적게 남은 쪽을 기준으로 잽니다. 음수면 cut이 metal 밖으로 튀어나옵니다.'))+
            metrics([tr('M1 margin','M1 여유 폭'),check(m1,s.e),m1<s.e],[tr('M2 margin','M2 여유 폭'),check(m2,s.e),m2<s.e],['Gap g ≥ s',check(gap,s.space),gap<s.space])+
            tip(!fail?tr('This location passes all three checks.','세 조건을 모두 만족합니다.'):
              [m1<s.e?tr('The M1 pin misses part of the enclosure.','M1 pin이 via 주위를 충분히 덮지 못합니다. '):'',
                m2<s.e?tr('M2 is too thin.','M2 폭이 부족합니다. '):'',
                gap<s.space?tr('The neighboring wire is too close.','위쪽 배선과의 간격이 부족합니다.'):''].filter(Boolean).join(' '));
        });
    }

    if(lab===8) {
      const rd=100,c=.2,segments=20,dt=.02,windowPs=60;
      function response(length,r,via,load) {
        const capacitance=length*c,resistance=length*r;
        const elmore=((rd+via)*(load+capacitance)+resistance*(load+capacitance/2)+via*load)/1000;
        // 20 symmetric π sections; the end via, when present, precedes CL.
        // G in fF/ps, R in ohms. Backward Euler with a tridiagonal solve.
        const n=segments+1+(via>0?1:0);
        const C=seq(n,i=>i>segments?0:(i===0||i===segments ? .5 : 1)*capacitance/segments);
        C[n-1]+=load;
        const g=seq(n,i=>1000/(i===0?rd+via:i>segments?via:resistance/segments));
        const diag=C.map((cv,i)=>cv/dt+g[i]+(g[i+1]||0));
        const V=Array(n).fill(0),rhs=V.slice(),ratio=V.slice(),wave=[[0,0]];
        for(let i=1;i<n;i++) {
          ratio[i]=g[i]/diag[i-1];
          diag[i]-=ratio[i]*g[i];
        }
        let half;
        for(let k=1;k<=windowPs/dt;k++) {
          for(let i=0;i<n;i++) rhs[i]=V[i]*C[i]/dt+(i===0?g[0]:ratio[i]*rhs[i-1]);
          const before=last(V);
          for(let i=n-1;i>=0;i--) V[i]=(rhs[i]+(i<n-1?g[i+1]*V[i+1]:0))/diag[i];
          if(before<.5&&last(V)>=.5) half=dt*(k-1+(.5-before)/(last(V)-before));
          if(k%10===0) wave.push([k*dt,last(V)]);
        }
        return {wave,elmore,half,resistance,capacitance};
      }
      // Solve tau_B = tau_A for the resistance of each of B's two vias.
      function matchingVia(s) {
        const a=100*c,b=s.length*c;
        const target=rd*(a+s.load)+200*(s.load+a/2);
        return (target-rd*(b+s.load)-s.length*s.r*(s.load+b/2))/(2*s.load+b);
      }
      build(tr('Which signal arrives first?','어느 경로가 더 빠를까요?'),
        ()=>({length:140,r:.5,via:10,load:20}),
        slider('length',tr('Length B','B 길이'),100,180,10,' µm')+
        slider('r','r (B)',.2,3,.1,' Ω/µm')+
        slider('via',tr('Each via (B)','B의 via당 저항'),1,100,.01,' Ω')+
        slider('load',tr('Load, both','공통 부하'),5,60,5,' fF')+
        row(btn('match',tr('Match Elmore delays','Elmore delay 맞추기')))+
        info(tr('A: 100 µm, 2 Ω/µm, no vias. B changes layers at both ends. Both use 0.2 fF/µm and a 100 Ω driver. Via capacitance is ignored.',
          'A는 길이가 100 µm이고 단위 길이당 저항은 2 Ω/µm입니다. A는 via를 쓰지 않고 B는 양 끝에서 한 번씩 층을 바꿉니다. 두 경로 모두 단위 길이당 capacitance는 0.2 fF/µm, driver 저항은 100 Ω입니다. Via의 capacitance는 무시했습니다.')),
        s=>{
          const results=[response(100,2,0,s.load),response(s.length,s.r,s.via,s.load)];
          const target=matchingVia(s),available=target>=1&&target<=100;
          root.querySelector('[data-do="match"]').disabled=!available;
          const delta=results[1].half-results[0].half;
          const X=t=>37+309*t/windowPs,Y=v=>282-134*v;
          const rise=85-(s.length-100);
          const body=path([[80,85],[280,85]],A,s.length===100?7:4)+
            path([[80,85],[80,rise],[280,rise],[280,85]],B,4,'6 6')+
            draw([80,280],x=>rect(x-6,79,12,12,paper,`stroke="${ink}" stroke-width="2"`))+
            textAt([64,85],tr('In','입력'),ink,'end')+textAt([296,85],tr('Out','출력'),ink,'start')+
            textAt([180,109],`A: 100 μm   /   B: ${s.length} μm`)+
            draw([0,.5,1],v=>line([37,Y(v)],[346,Y(v)],v===.5?fade:rule,1,v===.5?'stroke-dasharray="4 4"':'')+textAt([30,Y(v)],v,ink,'end'))+
            draw([0,15,30,45,60],t=>line([X(t),Y(0)],[X(t),Y(1)],rule)+textAt([X(t),300],t))+
            textAt([36,131],tr('Step response (V)','출력 전압 (V)'),ink,'start')+
            textAt([190,321],tr('Time (ps)','시간 (ps)'))+
            path([[X(0),Y(0)],[X(0),Y(1)],[X(windowPs),Y(1)]],fade,2,'2 4')+
            draw(results,({wave,half},i)=>path(wave.map(([t,v])=>[X(t),Y(v)]),i?B:A,3,i?'7 5':'')+
              (half?line([X(half),Y(0)],[X(half),Y(.5)],i?B:A,1.6,'stroke-dasharray="3 3"')+
                (i?diamond([X(half),Y(.5)],6,B):dot([X(half),Y(.5)],4,A)):''));
          return svg(360,334,tr('Alternative routes and load voltage after a 1 V step','두 경로와 입력 전압이 1 V로 바뀐 뒤 부하에 걸리는 전압'),body)+
            legend([fade,tr('Input','입력'),'dotted'],[A,'A'],[B,'B','dashed'])+
            draw(results,({elmore,half,resistance,capacitance},i)=>`<div class="cr-comparison"><b>${i?'B':'A'}</b><span>${fmt(resistance+(i?s.via*2:0))} Ω / ${fmt(capacitance)} fF</span><span>Elmore ${elmore.toFixed(2)} ps</span><span>t₅₀ ${half?half.toFixed(2):'>'+windowPs} ps</span></div>`)+
            (!available?tip(tr('The Elmore delays cannot match for any via resistance from 1 to 100 Ω.','Via 저항을 1 Ω에서 100 Ω까지 조절해도 두 경로의 Elmore delay가 같아지지 않습니다.')):
             Math.abs(target-s.via)<.0051?tip(tr('Via resistance rounded to 0.01 Ω. Compare the 50% crossing times: ','Via 저항은 0.01 Ω 단위로 반올림했습니다. 두 출력 전압이 각각 0.5 V에 도달하는 시각을 비교해 보세요. ')+
             `<span class="cr-delta">t₅₀(B) − t₅₀(A) = ${delta.toFixed(3)} ps</span>`):'')+
            info(tr('R excludes the driver and includes the two vias on B. C is wire only. Markers: 50% crossings from a 20-section RC ladder (0.02 ps steps).',
              'R을 계산할 때는 driver 저항을 제외하고, B에는 양쪽 via의 저항을 더했습니다. C는 배선 자체의 capacitance입니다. 배선을 20개 구간으로 나눠 0.02 ps 간격으로 출력 전압을 계산하고, 0.5 V에 도달한 지점을 표시했습니다.'));
        },(s,id)=>{ if(id==='match') s.via=Number(matchingVia(s).toFixed(2)); });
    }
  }

  document.querySelectorAll('.cr-lab[data-cr]').forEach(mount);
})();
