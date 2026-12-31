/* One byte-addressed, cold, demand-only model for all Cache Memory labs.
 * A miss fills one line unless a store bypasses the cache. A dirty
 * eviction writes one line. No final flush.
 * Scalar accesses never cross line boundaries. Traffic counts payload bytes. */
(() => {
  'use strict';
  const seq = (n, fn) => Array.from({length: n}, (_, i) => fn(i));
  const repeat = (n, fn) => seq(n, fn).join('');
  const pct = n => +(100 * n).toFixed(2) + '%';
  const num = n => n.toLocaleString('en-US');
  const hex = (n, k = 2) => n.toString(16).toUpperCase().padStart(k, '0');
  const letter = n => String.fromCharCode(65 + n);
  const generator = () => {
    let seed = 17;
    return n => {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      return Math.floor(seed * n / 2**32);
    };
  };

  // Slot positions are physical: LRU hits update age without reordering the ways.
  class Cache {
    constructor({capacity = 128, line = 16, ways = 1, back = true, allocate = true,
                 policy = 'LRU', initial = null} = {}) {
      const count = capacity / (line * ways);
      if (![count, line, ways].every(x => Number.isInteger(x) && x > 0))
        throw RangeError('Each set must contain a whole number of lines');
      this.sets = seq(count, () => seq(ways, () => null));
      this.line = line;
      this.policy = policy;
      this.back = back;
      this.allocate = allocate;
      this.random = generator();
      // Only byte-value demonstrations need a backing store. Other labs only
      // track the identity, age and dirty state of each resident block.
      this.initial = initial;
      this.memory = new Map();
      this.count = this.misses = this.readBytes = this.writtenBytes = 0;
    }
    lower(a) { return this.memory.get(a) ?? this.initial(a); }
    decode(a) {
      const block = Math.floor(a / this.line);
      return {block, index: block % this.sets.length, tag: Math.floor(block / this.sets.length), offset: a % this.line};
    }
    access(a, value, choose, size = 1) {
      const {block, index, tag, offset} = this.decode(a);
      if (offset + size > this.line) throw RangeError('Split a spanning access before simulation');
      const set = this.sets[index], write = value !== undefined;
      let way = set.findIndex(v => v?.block === block);
      const hit = way >= 0;
      const bypass = write && !hit && !this.allocate;
      const stamp = ++this.count;
      if (!hit) this.misses++;
      let evicted = null;
      if (!hit && !bypass) {
        way = set.indexOf(null);
        if (way < 0) {
          if (choose) way = choose(set);
          else if (this.policy === 'Random') way = this.random(set.length);
          else {
            const age = this.policy === 'FIFO' ? 'born' : 'last';
            way = set.reduce((k, v, i) => v[age] < set[k][age] ? i : k, 0);
          }
          evicted = set[way];
          if (evicted.dirty) {
            this.writtenBytes += this.line;
            if (this.initial) evicted.data.forEach((v, i) => this.memory.set(evicted.block * this.line + i, v));
          }
        }
        this.readBytes += this.line;
        const data = this.initial && seq(this.line, i => this.lower(block * this.line + i));
        set[way] = {block, tag, born:stamp, last:stamp, dirty:false, data};
      }
      const slot = set[way];
      if (slot) {
        slot.last = stamp;
        if (write) {
          slot.dirty = this.back;
          if (slot.data) slot.data[offset] = value;
        }
      }
      if (write && (!this.back || bypass)) {
        this.writtenBytes += size;
        if (this.initial) this.memory.set(a, value);
      }
      return {a, block, index, tag, offset, way, hit, evicted, bypass, result:slot?.data?.[offset]};
    }
  }

  function camera(pad, rows = 2, ways = 1, capture = false, capacity = 128, groupSize = 1) {
    const trace = [], cache = new Cache({ways,capacity});
    if (!Number.isInteger(groupSize) || groupSize < 1 || 128 % groupSize)
      throw RangeError('Group size must divide the row width');
    // Within a group, read all its A bytes, then the matching B bytes.
    // A one-byte group is the alternating trace from the first experiment.
    for (let i = 0; i < rows*128; i++) {
      const x = Math.floor(i/(groupSize*rows))*groupSize + i%groupSize;
      const y = Math.floor(i/groupSize)%rows;
      const e = cache.access(x + y * (128 + pad));
      if (capture) {
        e.x = x; e.y = y;
        e.blocks = cache.sets.map(set => set.map(v => v?.block));
        e.misses = cache.misses;
        trace.push(e);
      }
    }
    return {cache,trace};
  }

  // Fixed stream. OPT looks ahead ONLY when eviction is necessary.
  const stream = 'ABCADBACD';
  function replace(policy, picks = []) {
    const cache = new Cache({capacity:3,line:1,ways:3,policy});
    const history = [];
    let p = 0;
    for (let i = 0; i < stream.length; i++) {
      const request = stream[i], slots = cache.sets[0];
      if (policy === 'You' && !slots.includes(null) && !slots.some(v => v.block === request.charCodeAt(0))
          && p === picks.length) break;
      const victim = policy === 'You' ? () => picks[p++] : policy === 'OPT' ? set => {
        const future = set.map(v => stream.indexOf(String.fromCharCode(v.block),i+1));
        const never = future.indexOf(-1);
        return never >= 0 ? never : future.indexOf(Math.max(...future));
      } : null;
      const e = cache.access(request.charCodeAt(0), undefined, victim);
      history.push({hit:e.hit, way:e.way, slots:slots.map(v => v ? String.fromCharCode(v.block) : '')});
    }
    return {history, misses:cache.misses};
  }
  const writes = [[0,10],[0,20],[0,30],[16],[32],[0]];
  function runWrites(back, allocate, ops = writes) {
    const cache = new Cache({capacity:16,back,allocate,initial:() => 0});
    const history = [];
    for (const [a,value] of ops) {
      const read = cache.readBytes, written = cache.writtenBytes;
      const e = cache.access(a,value), line = cache.sets[0][0];
      history.push({...e, value, data:line?.data[0], resident:line?.block, dirty:line?.dirty,
        lower:seq(3,i => cache.lower(i*16)), read:cache.readBytes-read, written:cache.writtenBytes-written,
        total:cache.readBytes + cache.writtenBytes});
    }
    return {history,cache};
  }
  // Source-level trace, not instructions emitted by an optimizing compiler.
  function matrix({n=16, size=4, capacity=256, line=16, ways=2, tile=4,
                   order='row', layout='row'} = {}) {
    const cache = new Cache({capacity,line,ways});
    const area = n*n, multiply = !['row','col'].includes(order);
    const panels = seq(multiply ? 3 : 1, () => ({miss:new Uint16Array(area), refs:0}));
    const first = [];
    function ref(id,r,c,store = false) {
      const i = r*n+c;
      const a = size * (area*id + (layout==='row' ? i : c*n+r));
      const e = cache.access(a,store ? 0 : undefined,undefined,size);
      panels[id].refs++;
      if (!e.hit) panels[id].miss[i]++;
      if (first.length < 32) first.push({id,r,c,a,index:e.index,block:e.block,hit:e.hit,store});
    }
    function mac(i,j,k) {
      ref(0,i,k);
      if (order === 'bt') ref(1,j,k);
      else ref(1,k,j);
      ref(2,i,j);
      ref(2,i,j,true);
    }
    if (!multiply) {
      for (let i=0;i<n;i++) for (let j=0;j<n;j++) {
        if (order==='row') ref(0,i,j);
        else ref(0,j,i);
      }
    } else if (order === 'ikj' || order === 'tile') {
      const t = order === 'ikj' ? n : tile;
      for (let ii=0;ii<n;ii+=t) for (let kk=0;kk<n;kk+=t) for (let jj=0;jj<n;jj+=t)
        for (let i=ii;i<Math.min(n,ii+t);i++) for (let k=kk;k<Math.min(n,kk+t);k++)
          for (let j=jj;j<Math.min(n,jj+t);j++) mac(i,j,k);
    } else {
      for (let i=0;i<n;i++) for (let j=0;j<n;j++) for (let k=0;k<n;k++) mac(i,j,k);
    }
    return {cache,panels,first};
  }
  if (typeof module !== 'undefined' && module.exports)
    module.exports = {Cache, camera, replace, runWrites, matrix};
  if (typeof document === 'undefined') return;
  const button = (key,name,state='') => '<button type="button" data-do="'+key+'" '+state+'>'+name+'</button>';
  const off = b => b ? 'disabled' : '';
  const on = b => 'aria-pressed="'+b+'"';
  const row = (...parts) => '<div class="cm-row">'+parts.join('')+'</div>';
  const group = (...parts) => '<div class="cm-grid">'+parts.join('')+'</div>';
  const note = s => '<div class="cm-note">'+s+'</div>';
  const hint = s => '<div class="cm-hint">'+s+'</div>';
  const caption = s => '<div class="cm-caption">'+s+'</div>';
  const duo = (a,b) => '<div class="cm-duo"><div>'+a+'</div><div>'+b+'</div></div>';
  const stats = (...items) => '<div class="cm-metrics">'+items.map(([name,v]) =>
    '<div>'+name+'<b>'+v+'</b></div>').join('')+'</div>';
  const select = (key,name,val,options) => '<label>'+name+
    '<select data-field="'+key+'">'+options.map(item=>{
      const [k,v]=Array.isArray(item)?item:[item,item];
      return '<option value="'+k+'" '+(val===k?'selected':'')+'>'+v+'</option>';
    }).join('')+'</select></label>';
  const slider = (key,name,val,max) => '<label>'+name+
    '<input data-field="'+key+'" type="range" min="0" max="'+max+'" value="'+val+'"></label>';
  const paper='var(--cm-paper)',ink='var(--cm-ink)',dim='var(--cm-dim)',grid='var(--cm-grid)';
  const blue='var(--cm-blue)',rust='var(--cm-rust)',pale='var(--cm-pale)',tint='var(--cm-tint)';
  const svg = (h,body,w=360) => '<svg aria-hidden="true" viewBox="0 0 '+w+' '+h+'">'+body+'</svg>';
  const box = (x,y,w,h,c,edge='none',stroke=1) =>
    '<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+edge+'" stroke-width="'+stroke+'"/>';
  const path = (d,c=ink,w=1.5) => '<path d="'+d+'" fill="none" stroke="'+c+'" stroke-width="'+w+'"/>';
  const label = (x,y,s,c=ink,align='middle',size=15) =>
    '<text x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="'+align+'" font-weight="600" font-size="'+size+'">'+s+'</text>';
  const gauge = (name,n,total,unit='',selected=false) =>
    '<div class="cm-gauge'+(selected?' cm-focus':'')+'"><span>'+name+'</span><span><i style="width:'+
    100*n/total+'%"></i></span><b>'+num(n)+unit+'</b></div>';
  const kind = hit => hit ? '<b class="cm-hit">Hit</b>' : '<b class="cm-miss">Miss</b>';
  const hitsKey = () => '<div class="cm-key">'+kind(true)+kind(false)+'</div>';

  // Keep range controls mounted while scrubbing, including on touch screens.
  function mount(el,make) {
    const t=(en,ko)=>el.lang==='ko'?ko:en;
    let lab=make(t),timer=null,speed=450;
    el.setAttribute('role','group');
    el.setAttribute('aria-label',lab.title);
    el.innerHTML='<div class="cm-head"><span><b>LAB 0'+el.dataset.cm+'</b>'+lab.title+
      '</span>'+button('reset',t('Reset','초기화'))+'</div><div class="cm-controls"></div>'+
      '<div class="cm-player"></div><div class="cm-stage"></div>';
    const ctl=el.querySelector('.cm-controls'),play=el.querySelector('.cm-player'),stage=el.querySelector('.cm-stage');
    if(lab.length) play.innerHTML=row(
      button('first',t('First','처음')),
      button('back',t('Back','이전')),button('step',t('Step','다음')),
      button('play',''),button('end',t('Last','끝')),
      '<select aria-label="'+t('Speed','재생 속도')+'" data-field="speed">'+
      '<option value="900">½×</option><option value="450" selected>1×</option><option value="112.5">4×</option></select>')+
      '<div class="cm-scrub"><input type="range" data-field="seek" min="1" aria-label="'+
      t('Step','단계')+'"><output></output></div>';
    function stop(){
      clearInterval(timer);timer=null;
      if(lab.length)play.querySelector('[data-do="play"]').textContent=t('Play','재생');
    }
    function draw(focus, settings=false) {
      if (settings) ctl.innerHTML=lab.inputs();
      if (lab.length) {
        const n=lab.length();
        lab.at=Math.max(1,Math.min(n,lab.at));
        if (lab.at===n) stop();
        play.querySelector('[data-do="play"]').textContent=timer?t('Pause','정지'):t('Play','재생');
        for(const k of ['first','back']) play.querySelector('[data-do="'+k+'"]').disabled=lab.at<=1;
        for(const k of ['end','step']) play.querySelector('[data-do="'+k+'"]').disabled=lab.at===n;
        const seek=play.querySelector('input');
        seek.max=n; seek.value=lab.at;
        play.querySelector('output').textContent=lab.at+' / '+n;
      }
      stage.innerHTML=lab.view();
      if (focus && !focus.isConnected) {
        const attr=focus.dataset.do?'data-do':'data-field';
        const next=el.querySelector('['+attr+'="'+focus.getAttribute(attr)+'"]');
        if(next && !next.disabled) next.focus({preventScroll:true});
      }
    }
    function action(node,k,v) {
      const running=timer;
      stop();
      let settings=false;
      if(k==='reset'){
        lab=make(t);settings=true;speed=450;
        if(lab.length) play.querySelector('select').value=speed;
      } else if(k==='speed') speed=+v;
      else if(k==='seek') lab.at=+v;
      else if(k==='first') lab.at=1;
      else if(k==='step') lab.at++;
      // Lab 06 also has a "back" field (write-back vs. write-through).
      else if(k==='back' && node.dataset.do) lab.at--;
      else if(k==='end') lab.at=lab.length();
      else if(k!=='play') settings=lab.change(k,v,node);
      if ((k==='play'&&!running)||(k==='speed'&&running)) {
        if(lab.at===lab.length())lab.at=1;
        timer=setInterval(()=>{lab.at++;draw();},speed);
      }
      draw(node,settings);
    }
    el.addEventListener('click',ev=>{
      const b=ev.target.closest('button[data-do]');
      if(b&&!b.disabled) action(b,b.dataset.do);
    });
    el.addEventListener('input',ev=>{
      const f=ev.target;
      if(f.type==='range')action(f,f.dataset.field,f.value);
    });
    el.addEventListener('change',ev=>{
      const f=ev.target;
      if(f.dataset.add)lab.edit(f.dataset.add,f.value);
      if(f.dataset.field&&f.type!=='range')action(f,f.dataset.field,f.value);
    });
    // Do not replace the branch editor under a pointer while the player runs.
    el.addEventListener('focusin',ev=>{if(ev.target.dataset.add)stop();});
    el.addEventListener('pointerdown',ev=>{if(ev.target.dataset.add)stop();});
    draw(null,true);
  }

  // A column per pixel, a full-height stroke for a miss, a short one for a hit.
  const ribbon=(trace,rows,at)=>svg(28*rows+25,repeat(rows,y=>{
    const top=28*y;
    return label(8,top+18,letter(y),ink,'start')+box(28,top+2,320,21,pale)+
      repeat(128,x=>{
        const i=x*rows+y,hit=trace[i].hit;
        return box(28+x*2.5,top+(hit?14:2),2.5,hit?9:21,hit?blue:rust)+
          (i===at?box(27+x*2.5,top,4.5,25,'none',ink,2):'');
      });
  })+[0,32,64,96,127].map(i=>label(29+2.5*i,28*rows+15,i,dim,'middle',14)).join(''));
  let sweep;
  function padding(t){
    sweep ||= seq(129,p=>camera(p).cache.misses);
    let pad=0;
    const X=i=>43+i*2.32,Y=m=>141-m*.48;
    return {
      title:t('Does adding space help?', '행 사이를 띄우면 miss가 줄어들까요?'),
      inputs:()=>slider('pad','Padding (B)',pad,128)+row(...[0,8,16,128].map(i=>button('p'+i,'+'+i+' B'))),
      change(k,v){pad=k==='pad'?+v:+k.slice(1);return k!=='pad';},
      view(){
        const {cache,trace}=camera(pad,2,1,true);
        const tape=svg(63,box(9,7,128*.89,25,ink)+label(66,25,'A',paper)+
          box(9+128*.89,7,pad*.89,25,pale,grid)+box(9+(128+pad)*.89,7,128*.89,25,dim)+
          label(66+(128+pad)*.89,25,'B',paper)+label(9,52,0,dim,'start')+
          label(9+(128+pad)*.89,52,128+pad)+label(351,52,384,dim,'end'));
        const curve=svg(176,[0,128,256].map(m=>path('M43 '+Y(m)+'H340',grid)+label(35,Y(m)+5,m,dim,'end')).join('')+
          [0,32,64,96,128].map(i=>label(X(i),163,i,dim)).join('')+
          path(sweep.map((m,i)=>(i?'L':'M')+X(i)+' '+Y(m)).join(' '),blue,2.5)+
          path('M'+X(pad)+' 141V'+Y(cache.misses),rust,2)+
          '<circle cx="'+X(pad)+'" cy="'+Y(cache.misses)+'" r="5.5" fill="'+rust+'" stroke="'+paper+'" stroke-width="1.5"/>');
        return stats(['Padding',pad+' B'],['Stride',(128+pad)+' B'],['Miss',cache.misses+' / 256'],['Hit rate',pct(1-cache.misses/256)])+
          duo(caption(t('Rows in memory (byte addresses)','두 행의 시작 주소 (바이트)'))+tape+
            caption(t('Reads by pixel x','열 번호 x에 따른 hit와 miss'))+ribbon(trace,2,-1)+hitsKey(),
            caption(t('Misses vs. padding (B)','Padding (B)에 따른 miss 횟수'))+curve)+
          note(t('B starts at byte '+(128+pad)+'. Only the two input rows count. No padding byte is requested.',
            '두 번째 행 B는 주소 '+(128+pad)+'에서 시작합니다. 프로그램은 두 행의 픽셀만 읽습니다. Padding으로 비워 둔 부분은 건너뜁니다.'));
      }
    };
  }

  function locality(t) {
    const shuffled=seq(64,i=>i), rand=generator();
    for(let i=63;i>0;i--){
      const j=rand(i+1);
      [shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]];
    }
    let mode='Sequential';
    const patterns={Sequential:i=>i,Reverse:i=>63-i,Stride:i=>8*(i%8)+Math.floor(i/8),
      Shuffle:i=>shuffled[i],Repeat:i=>i%8};
    return {
      title:t('First visit, yet a hit?', '처음 읽는 주소인데 왜 hit일까요?'),
      at:16,length:()=>64,
      inputs:()=>group(select('pattern',t('Access pattern','접근 순서'),mode,Object.keys(patterns)))+
        hint(t('64 one-byte reads. Keep four groups of 8 B each. When full, replace the group untouched for longest. Stride visits every eighth byte before starting the next pass.',
          '한 번에 1바이트씩 총 64번 읽습니다. Cache에는 8바이트짜리 묶음이 네 개까지 들어갑니다. 자리가 모자라면 마지막으로 읽은 지 가장 오래된 묶음을 내보냅니다. Stride를 고르면 주소 0, 8, 16, …, 56을 읽은 뒤 1, 9, 17, … 순으로 읽습니다.')),
      change(k,v){mode=v;},
      view(){
        const c=new Cache({capacity:32,line:8,ways:4});
        let before;
        const addresses=seq(64,patterns[mode]),trace=addresses.map((a,i)=>{
          if (i===this.at-1) before=c.sets[0].map(v=>v?.block);
          return c.access(a);
        });
        const past=trace.slice(0,this.at),last=past.at(-1),prev=past.at(-2);
        const earlier=past.slice(0,-1);
        const repeated=earlier.findLastIndex(e=>e.a===last.a);
        const filled=earlier.findLastIndex(e=>!e.hit&&e.block===last.block);
        const evicted=earlier.findLastIndex(e=>e.evicted?.block===last.block);
        const span=(last.block*8)+'…'+(last.block*8+7);
        const reason=last.hit?
          (repeated>=0?
            t('Read '+(repeated+1)+' already used address '+last.a+'. ',
              (repeated+1)+'번째 요청에서도 주소 '+last.a+'의 값을 읽었습니다. '):
            t('This is the first read of address '+last.a+'. ',
              '주소 '+last.a+'의 값을 읽는 건 이번이 처음입니다. '))+
          t('Read '+(filled+1)+' asked for '+earlier[filled].a+' and fetched the whole group '+span+'. It is still here.',
            (filled+1)+'번째 요청에서 주소 '+earlier[filled].a+'의 값을 읽을 때 주소 '+span+'에 있는 값을 함께 가져왔습니다. 그 묶음이 아직 cache에 남아 있습니다.'):
          evicted>=0?
            t('Read '+(filled+1)+' fetched '+span+', but read '+(evicted+1)+' replaced it. Fetch the same 8 bytes again.',
              (filled+1)+'번째 요청에서 주소 '+span+'에 있는 값을 가져왔지만 '+(evicted+1)+'번째 요청에서 그 자리에 다른 묶음을 넣었습니다. 그래서 같은 8바이트를 다시 가져옵니다.'):
            t('No earlier request touched '+span+'. Fetch all 8 bytes for address '+last.a+'.',
              '주소 '+span+' 구간은 아직 읽은 적이 없습니다. 주소 '+last.a+'의 값만 요청해도 이 구간의 8바이트를 모두 가져옵니다.');
        const current=last.hit?blue:rust;
        const X=i=>32+i*5, Y=a=>181-a*2.5;
        const plot=svg(222,[0,16,32,48,63].map(a=>label(23,Y(a)+4,a,dim,'end',14)+path('M32 '+Y(a)+'H347',grid)).join('')+
          path(addresses.map((a,i)=>(i?'L':'M')+X(i)+' '+Y(a)).join(' '),grid,1.5)+
          path(past.map((e,i)=>(i?'L':'M')+X(i)+' '+Y(e.a)).join(' '),blue,1.8)+
          '<circle cx="'+X(this.at-1)+'" cy="'+Y(last.a)+'" fill="'+current+'" stroke="'+paper+'" stroke-width="1.5" r="6"/>'+
          [1,16,32,48,64].map(i=>label(X(i-1),206,i,dim)).join(''));
        const age=a=>past.findLastIndex(e=>e.a===a);
        const gridChart=svg(222,repeat(8,r=>
          '<circle cx="23" cy="'+(r*27+14)+'" r="7" fill="'+(before.includes(r)?ink:paper)+'" stroke="'+dim+'"/>'+
          repeat(8,j=>{
          const x=44+j*39,y=2+r*27,a=r*8+j,i=age(a),here=a===last.a;
          return box(x,y,36,24,here?current:i<0?pale:tint)+label(x+18,y+17,a,here?paper:ink);
        })+(r===last.block?box(41,1+r*27,316,26,'none',current,1.7):'')));
        return duo(caption(t('Byte address vs. read number','읽은 순서와 주소'))+plot,
          caption(t('One row per 8-byte group','8바이트씩 한 줄로 묶은 주소'))+gridChart)+
          hint(t('Solid dot: in cache just before this read. Outline: requested group. Pale blue: previously read addresses. The gray path is still ahead.',
          '표 왼쪽의 ●는 이번 요청 직전에 cache에 있던 묶음을 표시합니다. 테두리는 지금 읽는 묶음을, 옅은 파란색은 앞서 읽은 주소를 나타냅니다. 그래프의 회색 선은 앞으로 읽을 순서입니다.'))+
          stats(['Address',last.a],[t('Distance','이전 주소와의 차이'),prev?Math.abs(prev.a-last.a)+' B':'-'],
            [t('This read','이번 요청'),kind(last.hit)],[t('Misses (all 64)','64회 중 miss'),c.misses])+
          note(reason)+hint(t('So far: '+new Set(past.map(e=>e.a)).size+' distinct addresses, '+past.filter(e=>!e.hit).length+' groups fetched.',
            '지금까지 서로 다른 주소 '+new Set(past.map(e=>e.a)).size+'곳에서 값을 읽었습니다. Cache는 8바이트씩 '+past.filter(e=>!e.hit).length+'번 가져왔습니다.'));
      }
    };
  }

  function decoder(t) {
    let a=37,reads=[];
    const field=i=>i<9?'tag':i<12?'index':'offset';
    return {
      title:t('Which byte comes back?', '이 주소를 읽으면 어떤 값이 나올까요?'),
      inputs:()=>group('<label>'+t('Byte address (0 to 65535)','바이트 주소 (0에서 65535)')+
        '<input type="number" min="0" max="65535" step="1" inputmode="numeric" data-field="address" value="'+a+'"></label>')+
        row(...[37,38,165].map(n=>button('a'+n,n,on(n===a))),button('read','Read'),button('undo',t('Undo','되돌리기'),off(!reads.length)))+
        hint(t('Pick or edit an address, then use Read to fill on a miss. Clicking a bit only previews the lookup.',
          '주소를 선택하거나 입력한 뒤 Read를 누르세요. Miss가 나면 해당 block을 가져옵니다. 아래에서 bit를 누르면 cache는 바뀌지 않고 다음 요청의 결과만 미리 볼 수 있습니다.')),
      change(k,v,node){
        if(k==='address'){
          a=Math.min(65535,Math.max(0,Math.floor(+v||0)));
          node.value=a;
          for(const b of node.closest('.cm-controls').querySelectorAll('[data-do^="a"]'))
            b.setAttribute('aria-pressed',+b.dataset.do.slice(1)===a);
          return false;
        }
        else if(k==='read')reads.push(a);
        else if(k==='undo')a=reads.pop();
        else if(k[0]==='a')a=+k.slice(1);
        else a^=1<<+k.slice(1);
        return true;
      },
      view(){
        const c=new Cache({initial:n=>n%256});
        let latest;
        for(const n of reads)latest=c.access(n);
        const {block,index,tag,offset}=c.decode(a),resident=c.sets[index][0],match=resident?.tag===tag;
        const bits=repeat(16,i=>button('b'+(15-i),(a>>(15-i))&1,'class="cm-'+field(i)+'" aria-label="'+field(i)+' bit '+(15-i)+'" '+on(!!(a&(1<<(15-i))))));
        const bitfield='<div class="cm-bits">'+bits+'</div><div class="cm-fields">'+
          '<b class="cm-tag">Tag '+tag+'</b><b class="cm-index">Index '+index+'</b><b class="cm-offset">+ '+offset+'</b></div>';
        const cache=svg(246,label(30,18,'Index',dim)+label(82,18,'V',dim)+label(139,18,'Tag',dim)+label(251,18,'Byte addresses',dim)+
          repeat(8,i=>{
            const y=i*27+26,slot=c.sets[i][0];
            return box(7,y,345,26,i===index?tint:pale,i===index?blue:paper)+
              label(30,y+19,i,i===index?blue:dim)+label(82,y+19,slot?1:0)+label(139,y+19,slot?slot.tag:'-')+
              label(251,y+19,slot?slot.block*16+' … '+(slot.block*16+15):'-',slot?ink:dim);
          }));
        const out=svg(246,label(180,18,'Block '+block+' : '+(block*16)+' … '+(block*16+15))+
          repeat(16,i=>{
            const x=8+43*(i%8),y=28+39*Math.floor(i/8);
            return box(x,y,40,34,offset===i?rust:pale)+label(x+20,y+23,hex((block*16+i)%256),offset===i?paper:ink);
          })+
          path('M75 142V163H164V178 M285 142V163H196V178',blue,2)+
          label(75,129,'Tag '+tag,blue)+label(285,129,resident?'Tag '+resident.tag:'Invalid',dim)+
          box(103,177,154,35,tint,blue)+label(180,200,resident?tag+(match?' = ':' ≠ ')+resident.tag:'V = 0')+
          label(180,235,match?'HIT  →  0x'+hex(resident.data[offset]):'MISS  →  fill block '+block,match?blue:rust));
        const msg=!latest?t('No read yet. The first Read will miss even when the tag is zero.',
          '아직 cache가 비어 있습니다. 주소의 tag가 0이어도 valid bit가 0이므로 첫 요청은 miss입니다.'):
          t('Last Read','직전에 읽은 주소')+' '+latest.a+': '+kind(latest.hit)+' → 0x'+hex(latest.result)+
          (latest.evicted?t('. Evicted block ','. 내보낸 block: ')+latest.evicted.block:'.');
        return caption('0x'+hex(a,4)+' = '+a)+bitfield+
          duo(caption(t('Cache now','현재 cache'))+cache,
            caption(t('Memory bytes (hex) and next lookup','메모리에 저장된 값(16진수)과 다음 요청의 결과'))+out)+
          hint(t('Each memory byte equals its address modulo 256. Orange marks the requested offset. V = valid bit.',
            '메모리의 각 바이트에는 해당 주소를 256으로 나눈 나머지를 저장했습니다. 주황색 칸은 선택한 주소에 해당합니다. V는 valid bit입니다.'))+
          note(msg+' '+t('Next Read','다음에 읽을 주소')+' '+a+': '+kind(match));
      }
    };
  }

  function conflict(t){
    const config={pad:0,rows:2,ways:1};
    const run=()=>camera(config.pad,config.rows,config.ways,true);
    let result=run();
    return {
      title:t('Which blocks compete for a slot?', '어떤 block이 같은 자리를 두고 경쟁할까요?'),
      at:1,length:()=>result.trace.length,
      inputs:()=>group(select('rows',t('Rows','입력 행 수'),config.rows,[2,3]),
        select('ways','Ways',config.ways,[1,2,4,8]))+
        slider('pad','Padding (B)',config.pad,128)+row(...[0,8,16,128].map(i=>button('p'+i,'+'+i+' B'))),
      change(k,v){
        if(k.startsWith('p') && k!=='pad')config.pad=+k.slice(1);
        else config[k]=+v;
        const end=this.at===result.trace.length;
        result=run();
        if(end)this.at=result.trace.length;
        return k!=='pad';
      },
      view(){
        const {cache,trace}=result,{rows,ways,pad}=config,s=cache.sets.length,e=trace[this.at-1];
        const length=rows*128;
        const state=svg(266,label(26,18,'Set',dim)+label(89,18,'Way',dim)+label(168,18,'Block',dim)+
          label(234,18,'Tag',dim)+label(310,18,'Bytes',dim)+repeat(8,n=>{
            const i=Math.floor(n/ways),w=n%ways,b=e.blocks[i][w],y=26+n*29;
            const focus=e.index===i&&w===e.way,member=e.index===i;
            const fill=focus?(e.hit?blue:rust):member?tint:pale;
            const color=focus?paper:ink;
            return box(4,y,352,27.5,fill)+(w===0?path('M4 '+(y-1)+'H356',grid):'')+
              label(26,y+19,i,color)+label(89,y+19,w,color)+label(168,y+19,b??'-',color)+
              label(234,y+19,b===undefined?'-':Math.floor(b/s),color)+
              label(310,y+19,b===undefined?'-':16*b+'…'+(16*b+15),color,'middle',14);
          }));
        const timeline=svg(148,repeat(6,i=>{
          const pos=Math.max(0,this.at-6)+i;
          const item=trace[pos],y=i*24,future=pos>=this.at;
          return box(4,y,352,23,pos===this.at-1?tint:future?paper:pale)+
            label(14,y+17,letter(item.y)+'['+item.x+']',future?dim:ink,'start')+
            label(123,y+17,item.block+' → S'+item.index,future?dim:ink)+
            (future?label(320,y+17,'?',dim):label(225,y+17,item.evicted?'out '+item.evicted.block:'-',dim)+
            label(320,y+17,item.hit?'Hit':'Miss',item.hit?blue:rust));
        }));
        return stats(['Padding',pad+' B'],['Stride',(128+pad)+' B'],[t('All reads','총 요청 수'),num(length)],
          [t('Total misses','전체 miss'),cache.misses])+
          duo(caption(t('Full run: one mark per pixel','전체 결과: 막대 하나당 픽셀 하나'))+ribbon(trace,rows,this.at-1)+
            caption(t('Read order: block → set','읽는 순서: block → set'))+timeline,
            caption(t('Cache after read','읽은 직후의 cache')+' ('+s+' × '+ways+')')+state)+
          note(letter(e.y)+'['+e.x+'] → '+e.a+' → '+kind(e.hit)+' : '+
            (e.evicted?t('block '+e.block+' replaces '+e.evicted.block,e.evicted.block+'번 block을 내보내고 '+e.block+'번 block을 가져옵니다'):
              e.hit?t('block '+e.block+' is already here',e.block+'번 block이 이미 있습니다'):
              t('block '+e.block+' fills a free slot','빈칸에 '+e.block+'번 block을 저장합니다'))+'. '+
            t('Misses so far: ','누적 miss: ')+e.misses+' ('+num(e.misses*16)+' B)')+
          hint(t('128 B, 16 B lines, LRU. Tall marks are misses. S = set, out = evicted block. Guess the next result (?) before stepping.',
            'Cache 용량은 128 B, line 크기는 16 B입니다. 자리가 없으면 LRU로 교체합니다. 긴 막대는 miss, S는 set, out은 내보낸 block을 뜻합니다. ‘다음’을 누르기 전에 물음표 자리에 hit가 나올지 miss가 나올지 맞혀 보세요.'));
      }
    };
  }

  function game(t) {
    const picks=[];
    let show=false;
    const scores=['FIFO','LRU','Random','OPT'].map(name=>[name,replace(name)]);
    return {
      title:t('You choose the victim','어느 block을 내보낼까요?'),
      inputs:()=>row(button('show',t('Show future','다음 요청 공개'),on(show)),button('undo',t('Undo','한 수 취소'),off(!picks.length))),
      change(k){
        if(k==='show')show=!show;
        else if(k==='undo')picks.pop();
        else picks.push(+k.slice(1));
        return true;
      },
      view(){
        const {history,misses}=replace('You',picks),n=history.length,last=history.at(-1),over=n===stream.length;
        const trace=svg(190,repeat(9,i=>{
          const x=54+i*34;
          const turn=i===n,frame=history[i];
          return box(x,5,32,32,turn?rust:tint)+label(x+16,27,show||i<=n?stream[i]:'?',turn?paper:ink,'middle',19)+
            repeat(3,j=>{
              const y=47+j*33;
              return (i===0?label(22,y+22,j,dim):'')+box(x,y,32,31,frame?.way===j?blue:pale)+
                label(x+16,y+22,frame?.slots[j]||'',frame?.way===j?paper:ink,'middle',18);
            })+(frame?label(x+16,171,frame.hit?'H':'M',frame.hit?blue:rust):'');
        })+label(20,27,'Req',dim)+label(20,171,'H/M',dim,'middle',14));
        const question=over?
          t('Your misses: '+misses+'. '+(misses===scores[3][1].misses?'You matched MIN.':'Undo a choice and try to match MIN.'),
            'Miss는 총 '+misses+'번입니다. '+(misses===scores[3][1].misses?'MIN과 횟수가 같습니다.':'‘한 수 취소’를 눌러 miss 횟수를 더 줄여 보세요.')):
          t('Request '+stream[n]+' misses. Which block should leave?',
            '요청한 '+stream[n]+'가 cache에 없습니다. 어느 block을 내보낼까요?');
        return caption(t('One set, three slots. Hits advance automatically.','한 set에 세 칸이 있습니다. Hit가 나면 자동으로 다음 요청으로 넘어갑니다.'))+
          trace+note(question)+row(...last.slots.map((v,i)=>button('v'+i,t('Evict ','내보내기: ')+v,off(over))))+
          (over?caption(t('Misses for the full sequence','같은 순서로 요청했을 때의 miss 횟수'))+
            [['You',{misses}],...scores].map(([name,s])=>gauge(name==='OPT'?'MIN':name,s.misses,9,'',name==='You')).join('')+
            hint(t('Random uses one repeatable draw sequence (seed 17), not an average.',
              'Random은 여러 번 실행한 평균이 아니라 seed를 17로 고정하고 한 번 실행한 결과입니다.')):
            hint(t('H: hit. M: miss. The score counts a miss only once its replacement is chosen.',
              'H는 hit, M은 miss입니다. 내보낼 block을 고르면 이번 요청도 miss로 셉니다.')));
      }
    };
  }

  function writeLab(t) {
    const ops=writes.slice();
    const draft={rw:'R',addr:'0',val:'10'};
    let back=true,allocate=true;
    const describe=([a,v])=>(v===undefined?'R ':'W ')+letter(a/16)+(v===undefined?'':'='+v);
    return {
      title:t('Where is the latest value?', '새로 쓴 값은 어디에 있을까요?'),
      at:3,length:()=>ops.length,
      inputs:()=>group(select('back',t('Write policy','Write policy'),+back,[[1,'Write-back'],[0,'Write-through']]),
        select('allocate','Write miss',+allocate,[[1,'Write-allocate'],[0,'No-write-allocate']]))+
        hint(t('One 16 B line, initially empty. A, B, C are the first bytes of blocks 0, 1, 2. Memory starts at zero.',
          'Cache에는 16 B짜리 line 하나만 들어갑니다. A, B, C는 각각 block 0, 1, 2의 첫 바이트입니다. 처음에는 cache가 비어 있고 메모리의 값은 모두 0입니다.')),
      edit(k,v){draft[k]=v;},
      change(k,v) {
        if(k==='back')back=!!+v;
        if(k==='allocate')allocate=!!+v;
        if(k==='append'){
          ops.splice(this.at);
          const a=+draft.addr*16;
          ops.push(draft.rw==='R'?[a]:[a,+draft.val]);
          this.at=ops.length;
        }
      },
      view(){
        const runs=[true,false].map(w=>runWrites(w,allocate,ops).history);
        const e=runs[back?0:1][this.at-1];
        const operations=ops.map((op,i)=>'<span class="'+(i===this.at-1?'cm-active':'')+'">'+describe(op)+'</span>').join('');
        // Connect each transfer to its actual block. On a dirty eviction
        // the write-back and the fill have DIFFERENT lower-level endpoints.
        const transfer=i=>{
          const x=67+113*i;
          const up=e.read && e.block===i;
          const down=e.written && (e.evicted?.dirty?e.evicted.block:e.block)===i;
          if(!up&&!down) return '';
          // A bypass store originates at the CPU, not in the resident line.
          if(e.bypass) return label(x,101,'CPU',rust)+
            path('M'+(x-43)+' 90V166m-5 -7l5 7l5 -7',rust,2.5)+
            label(x,138,'Store '+e.written+' B',rust,'middle',14);
          const arrows=(up?path('M'+(x-46)+' 166V76m-5 7l5 -7l5 7',blue,2.5):'')+
            (down?path('M'+(x+46)+' 76V166m-5 -7l5 7l5 -7',rust,2.5):'');
          if(up&&down) return arrows+label(x,114,'Fill '+e.read+' B',blue,'middle',14)+
            label(x,137,'Store '+e.written+' B',rust,'middle',14);
          const mid=x+(up?6:-6),color=up?blue:rust;
          return arrows+label(mid,114,up?'Line fill':e.evicted?.dirty?'Write-back':'Store',color,'middle',14)+
            label(mid,137,(up?e.read:e.written)+' B',color);
        };
        const current=e.resident===undefined?'Empty':letter(e.resident)+' = '+e.data;
        const schematic=svg(244,label(12,22,'Cache',dim,'start')+
          box(12,33,336,42,tint,blue)+label(94,60,current,blue,'middle',19)+
          label(253,60,e.resident===undefined?'-':e.dirty?'Dirty = 1':'Dirty = 0',e.dirty?rust:ink)+
          (e.read||e.written?repeat(3,transfer):label(180,126,'No transfer (0 B)',dim))+
          repeat(3,i=>box(12+113*i,167,110,40,pale,i===e.block?ink:grid)+
            label(67+113*i,193,letter(i)+' = '+e.lower[i],ink,'middle',17))+
          label(12,232,'Lower level',dim,'start'));
        const msg=e.bypass?t('Write miss: the store bypasses the cache.','Cache에 해당 block을 가져오지 않고 다음 단계의 메모리에 바로 씁니다.'):
          e.evicted?.dirty?t('Write back '+letter(e.evicted.block)+' before filling '+letter(e.block)+'.',
            letter(e.evicted.block)+'가 있는 line 전체를 다음 단계의 메모리에 쓴 뒤 '+letter(e.block)+'가 있는 block을 가져옵니다.'):
          e.value===undefined?t('Read '+letter(e.block)+' returns '+e.result+'.',letter(e.block)+'에서 읽은 값은 '+e.result+'입니다.'):
          back?t('The store updates the cached copy and sets the dirty bit.','Cache에 값을 쓰고 dirty bit를 1로 설정합니다.'):
            t('The store also reaches the lower level.','다음 단계의 메모리에도 같은 값을 씁니다.');
        // A fixed denominator keeps cumulative bars from shrinking on a hit.
        const scale=Math.max(...runs.map(h=>h.at(-1).total));
        const comparison=caption(t('Traffic so far (bytes)','누적 전송량 (바이트)'))+
          runs.map((h,i)=>gauge(i?'Write-through':'Write-back',
            h[this.at-1].total,scale,'',back===(i===0))).join('')+
          hint(t('Arrows show this step only. Bars use the selected allocation policy. No flush at the end.',
          '화살표는 이번 요청의 전송량을 나타냅니다. 두 막대는 Write miss 설정을 똑같이 적용했을 때의 누적 전송량을 보여 줍니다. 마지막에 따로 flush하지 않습니다.'));
        return '<div class="cm-ops">'+operations+'</div>'+duo(schematic,comparison)+
          note(describe(ops[this.at-1])+' : '+kind(e.hit)+'. '+msg)+
          caption(t('Branch here: replace the remaining requests','남은 요청을 새 요청으로 바꾸기'))+
          row(...[['rw',['R','W']],['addr',['A','B','C']],['val',[10,20,30,40]]].map(([k,values])=>
            '<select data-add="'+k+'" aria-label="'+({rw:'Read or write',addr:'Address',val:'Write value'})[k]+'">'+
            values.map((v,i)=>{
              const value=String(k==='addr'?i:v);
              return '<option value="'+value+'" '+(draft[k]===value?'selected':'')+'>'+v+'</option>';
            }).join('')+'</select>'),
          button('append',t('Apply','실행'),off(this.at>=24)))+
          hint(t('Only writes use the selected value. Up to 24 requests.','선택한 값은 W일 때만 씁니다. 요청은 모두 합쳐 최대 24개까지 실행할 수 있습니다.'));
      }
    };
  }

  function matrixLab(t){
    const cfg={n:16,size:4,capacity:256,line:16,ways:2,tile:4,order:'row',layout:'row'};
    const scans=[['row',t('Rows first','행 단위')],['col',t('Columns first','열 단위')]];
    const products=[['ijk','ijk'],['ikj','ikj'],['bt','ijk (Bᵀ)'],['tile','Blocked']];
    let multiply=false;
    const bytes=xs=>xs.map(k=>[k,k+' B']);
    function scanStrip(first,ways){
      // The first N requests cover exactly one complete row or column.
      const loads=new Map();
      for(const {index,block} of first.slice(0,cfg.n)){
        if(!loads.has(index)) loads.set(index,new Set());
        loads.get(index).add(block);
      }
      const [set,blocks]=Array.from(loads).sort((a,b)=>b[1].size-a[1].size)[0];
      const count=blocks.size;
      const scope=cfg.order==='row'?t('first row','첫 행'):t('first column','첫 열');
      return caption(t('First 32 reads: byte address above, set below','처음 32번의 요청: 위는 주소, 아래는 set'))+
        '<div class="cm-strip">'+first.map(e=>'<span class="'+(e.hit?'cm-hit':'cm-miss')+'">'+e.a+
          '<small>S'+e.index+'</small></span>').join('')+'</div>'+hitsKey()+
        hint(t('For the '+scope+' alone ('+cfg.n+' reads), S'+set+' needs '+count+' distinct '+(count===1?'block':'blocks')+'. ',
          scope+'을 읽는 동안 S'+set+'에 들어가야 하는 block은 총 '+count+'개입니다. ')+
          (count>ways?
            t('It can hold only '+ways+' at once. The others must be evicted.',
              '한꺼번에 '+ways+'개만 보관할 수 있어 다 읽기 전에 일부를 내보내야 합니다.'):
            t('Even this busiest set can hold all of them together.',
              '이 set에 block이 가장 많이 몰리지만 그래도 한꺼번에 모두 들어갑니다.')));
    }
    function heatmap(panel,id){
      const {n,order,tile}=cfg,d=224/n;
      const paths=['','','',''];
      // Each A, B and C element is loaded once per use; the immediate C
      // store always hits. Use loads only as the per-cell heat denominator.
      const uses=multiply?n:1;
      panel.miss.forEach((m,i)=>{
        const x=8+i%n*d,y=8+Math.floor(i/n)*d;
        paths[!m?0:m===uses?3:m/uses<=.5?1:2]+='M'+x+' '+y+'h'+d+'v'+d+'h-'+d+'Z';
      });
      const fills=paths.map((p,i)=>p?'<path d="'+p+'" fill="'+[pale,rust,rust,rust][i]+'" fill-opacity="'+
        [1,.30,.62,1][i]+'" stroke="'+paper+'" stroke-width=".65"/>':'').join('');
      let bounds='';
      if (order==='tile') for (let i=tile;i<n;i+=tile){
        const z=8+i*d;
        bounds+=path('M'+z+' 8V232 M8 '+z+'H232',ink,1.25);
      }
      const across=order==='row' || id===1&&order!=='ijk' || id===0&&['ijk','bt'].includes(order)
        || id===2&&['ikj','tile'].includes(order);
      const fixed=multiply && ((id===0&&!across)||(id===2&&!across)||(order==='tile'&&tile===1));
      const a=8+d*.5,b=8+d*((order==='tile'?Math.min(n,tile):n)-.5);
      const route=fixed?'':(across?'M'+a+' '+a+'H'+b+'m-5 -4l5 4l-5 4':'M'+a+' '+a+'V'+b+'m-4 -5l4 5l4 -5');
      return svg(240,fills+bounds+(route?path(route,paper,5)+path(route,ink,2):'')+
        '<circle cx="'+a+'" cy="'+a+'" r="3.5" fill="'+ink+'" stroke="'+paper+'" stroke-width="1.5"/>',240);
    }
    function sets({cache}){
      // One segment per physical slot; group by set without changing total width.
      const w=336/cache.sets.length,d=w/cache.sets[0].length;
      return svg(47,cache.sets.map((set,i)=>
        set.map((slot,j)=>box(12+i*w+j*d,6,d,18,slot?dim:pale,paper,.65)).join('')+
        path('M'+(12+i*w)+' 1V29',ink,1.2)).join('')+path('M348 1V29',ink,1.2)+
        label(12,43,'S0',dim,'start',13)+label(348,43,cache.sets.length===1?'':'S'+(cache.sets.length-1),dim,'end',13));
    }
    return {
      title:t('Same work, different traces','읽는 순서를 바꾸면 miss는 얼마나 달라질까요?'),
      inputs:()=>row(button('scan',t('Scan','배열 읽기'),on(!multiply)),
        button('multiply',t('Multiply','행렬 곱셈'),on(multiply)))+
        group(select('order',t('Loop order','반복문 순서'),cfg.order,multiply?products:scans),
          select('layout',t('Storage','저장 순서'),cfg.layout,[['row','Row-major'],['col','Column-major']]),
          select('n','N',cfg.n,[8,16,32]),select('size',t('Element','원소 크기'),cfg.size,bytes([1,2,4,8])),
          select('capacity',t('Capacity','Cache 용량'),cfg.capacity,bytes([128,256,512,1024])),
          select('line','Line',cfg.line,bytes([8,16,32])),select('ways','Ways',cfg.ways,[1,2,4,[-1,t('Full','Full')]]),
          cfg.order==='tile'?select('tile','Tile',cfg.tile,[1,2,4,8]):''),
      change(k,v){
        if(k==='scan'||k==='multiply'){
          if(multiply===(k==='multiply'))return false;
          multiply=k==='multiply';
          cfg.order=multiply?'ijk':'row';
        }else cfg[k]=['order','layout'].includes(k)?v:+v;
        return true;
      },
      view(){
        const ways=cfg.ways<0?cfg.capacity/cfg.line:cfg.ways;
        const all=(multiply?products:scans).map(([id,name])=>({id,name,result:matrix({...cfg,ways,order:id})}));
        const selected=all.find(x=>x.id===cfg.order).result;
        const {cache,panels,first}=selected;
        const bytesPerMatrix=cfg.n*cfg.n*cfg.size;
        const X=i=>61+9*i;
        const Y=a=>180-48*a/bytesPerMatrix;
        const traces=svg(234,
          label(6,17,t('Byte address','바이트 주소'),dim,'start',14)+
          repeat(3,i=>box(56,36+i*48,293,48,i===1?paper:pale)+
            label(47,65+i*48,i===1&&cfg.order==='bt'?'Bᵀ':letter(2-i),ink,'end',14))+
          repeat(4,i=>path('M56 '+Y(i*bytesPerMatrix)+'H349',grid)+
            label(48,Y(i*bytesPerMatrix)+5,num(i*bytesPerMatrix),dim,'end',13))+
          repeat(32,i=>{
            const step=first[i],x=X(i),y=Y(step.a);
            const col=step.hit?blue:rust;
            return (step.store?box(x-3.5,y-3.5,7,7,col):'<circle cx="'+x+'" cy="'+y+'" r="3.5" fill="'+col+'"/>');
          })+[1,8,16,24,32].map(j=>label(X(j-1),201,j,dim,'middle',14)).join('')+
          label(202,228,t('Request number','요청 순서'),dim,'middle',14));
        const maps=panels.map((p,i)=>{
          const name=i===1&&cfg.order==='bt'?'Bᵀ':letter(i);
          return '<div>'+caption(name+' : '+num(p.miss.reduce((a,b)=>a+b,0)))+heatmap(p,i)+'</div>';
        }).join('');
        const head='<div class="cm-maps'+(multiply?' cm-triplet':'')+'">'+maps+'</div>';
        const summary=caption(t('Misses / all references','반복문 순서에 따른 miss 횟수'))+
          all.map(({name,id,result:r})=>gauge(name,r.cache.misses,cache.count,'',id===cfg.order)).join('')+
          caption(t('Cache after the last access','모든 요청을 처리한 뒤의 cache'))+sets(selected)+
          hint(t('Filled slots contain data. Tall ticks separate sets. Sets × ways: '+cache.sets.length+' × '+ways+'. Full puts all '+cache.sets.length*ways+' slots in one set.',
            '데이터가 있는 칸은 색으로, set의 경계는 긴 세로선으로 표시했습니다. 지금은 set '+cache.sets.length+'개에 각각 '+ways+'칸씩 있습니다. Full을 고르면 '+cache.sets.length*ways+'칸이 모두 한 set에 속합니다.'));
        return stats([t('References','접근 횟수'),num(cache.count)],['Miss',num(cache.misses)],
          ['Hit rate',pct(1-cache.misses/cache.count)],[t('Traffic','전송량'),num(cache.readBytes+cache.writtenBytes)+' B'])+
          (multiply?head:'')+duo(multiply?
            caption(t('First 32 requests in time order','처음 32번의 요청과 주소'))+
            traces+hitsKey()+hint(t('Circle: load. Square: store. The first byte of each matrix sits on its lower boundary. Each matrix occupies '+num(bytesPerMatrix)+' bytes.',
              '동그라미는 load, 네모는 store를 나타냅니다. 행렬 하나가 '+num(bytesPerMatrix)+'바이트를 차지합니다. 각 구간의 아래쪽 가로선이 해당 행렬의 시작 주소입니다.')):head,summary)+
          hint(t('Each matrix shows its miss count. Gray: no load missed. ','각 행렬 위에는 miss 횟수를 표시했습니다. 회색 칸은 읽을 때마다 hit가 났습니다. ')+
            (multiply?t('Orange shades: up to half missed, more than half, or all (darkest). Arrows trace the first inner loop. A dot alone means the index stays fixed.',
              'Miss 비율이 절반 이하면 옅은 주황색, 절반을 넘으면 진한 주황색, 전부 miss면 가장 진한 주황색입니다. 화살표는 가장 안쪽 반복문을 처음 실행할 때 원소를 읽는 순서를 보여 줍니다. 화살표 없이 점만 있으면 그동안 같은 원소만 읽는다는 뜻입니다.'):
              t('Orange: miss. The arrow follows the first inner loop.',
                '주황색 칸에서는 miss가 났습니다. 화살표는 첫 행이나 첫 열을 읽는 방향을 나타냅니다.')))+
          (multiply?'':scanStrip(first,ways))+
          note((multiply?t('Per product: load A, B (or Bᵀ), C, then store C. Transpose preparation is excluded. Blocked order: ii kk jj i k j. Write-back, no flush. ',
            '곱셈 한 번마다 A, B(또는 Bᵀ), C를 읽고 결과를 C에 씁니다. Bᵀ를 미리 만드는 비용은 제외했습니다. Blocked의 반복문 순서는 바깥쪽부터 ii kk jj i k j입니다. Write-back을 쓰며 마지막에 flush하지 않습니다. '):'')+
            t('Fills: ','가져온 데이터: ')+num(cache.readBytes)+' B. Write-back: '+num(cache.writtenBytes)+' B.');
      }
    };
  }
  // Two synchronized views of the same pair of 16-byte blocks. The number
  // in each cell is the local request order, never its address or value.
  function groupedReads(t) {
    const run=n=>camera(0,2,1,true,128,n);
    const baseline=run(1);
    let n=16,grouped=run(n);
    function panel(result,at,name) {
      const {cache,trace}=result;
      const e=trace[at-1];
      const start=32*Math.floor((at-1)/32),base=start/2;
      const cells=trace.slice(start,start+32);
      const X=i=>30+20*i;
      const rowNames=label(11,45,'A')+label(11,76,'B')+label(11,109,'R',dim);
      const columns=label(11,16,'x',dim)+[0,4,8,12,15].map(i=>label(X(i)+10,16,base+i,dim,'middle',14)).join('');
      const order=cells.map((cell,i)=>{
        const left=X(cell.x-base),top=24+31*cell.y;
        const color=cell.hit?blue:rust;
        return box(left,top,19.6,28,cell.hit?tint:'var(--cm-warm)')+
          label(left+9.8,top+19,i+1,color,'middle',14)+
          box(left+2,top+23,15.6,cell.hit?1:4,color);
      }).join('');
      const current=box(X(e.x-base)-.7,23+31*e.y,21,30,'none',ink,2.6);
      const pending=new Set();
      for(const cell of cells.slice(0,at-start)){
        if(cell.y===0)pending.add(cell.x);
        else pending.delete(cell.x);
      }
      const saved=repeat(16,i=>box(X(i)+1.5,94,16.5,16.5,pending.has(base+i)?ink:paper,grid));
      const resident='S'+e.index+' : '+letter(e.y)+'['+base+'…'+(base+15)+']';
      const reg=t('Held: ','보관 중: ')+pending.size+' B';
      return '<div class="cm-compare-title"><b>'+name+'</b><span>'+t('Total misses: ','전체 miss: ')+cache.misses+'</span></div>'+
        svg(146,columns+rowNames+order+current+saved+label(29,138,resident,ink,'start')+
          label(348,138,reg,dim,'end'))+
        '<div class="cm-compare-read"><span>'+letter(e.y)+'['+e.x+'] → '+e.a+' : '+kind(e.hit)+'</span>'+
        '<span>'+t('Misses so far: ','누적 miss: ')+e.misses+'</span></div>';
    }
    return {
      title:t('Same pixels, different order','픽셀을 몇 개씩 모아서 읽을까요?'),
      at:2,length:()=>baseline.trace.length,
      inputs:()=>group(select('group',t('Bytes per row before switching','한 행에서 연달아 읽을 픽셀 수'),n,[1,2,4,8,16]))+
        row(...[2,16,17,32].map(i=>button('jump'+i,t('Read ','#')+i)))+
        hint(t('Both runs start empty: 128 B, direct-mapped, 16 B lines, no padding. Only the order changes. Keep A values in registers until their B partners arrive.',
          '두 경우 모두 padding 없이 두 행을 붙여 놓고 빈 cache에서 시작합니다. 128 B direct-mapped cache에는 16 B짜리 line이 8개 있습니다. A에서 읽은 값은 B에서 같은 열의 값을 읽을 때까지 register에 둡니다.')),
      change(k,v){
        if(k==='group'){n=+v;grouped=run(n);}
        else this.at=+k.slice(4);
      },
      view(){
        const start=32*Math.floor((this.at-1)/32);
        const e=grouped.trace[this.at-1];
        const x=e.x;
        // The first B read of a group happens after all n of its A reads.
        const left=16-(x%16)-n;
        const outcome=n===1?
          t('Both orders now match. Every read misses. Within each pair of blocks, A and B keep replacing each other in the same slot.',
            '1바이트씩 읽으면 두 방식의 순서가 같고 매번 miss가 납니다. 각 block 쌍에서 A와 B가 번갈아 같은 칸을 씁니다.'):
          e.y===1&&!e.hit?
          t('B replaces A in slot '+e.index+'. Use the saved A['+x+'] with B['+x+']. ',
            'Cache의 '+e.index+'번 칸에서 A의 block을 빼고 B의 block을 넣습니다. Register에 보관해 둔 A['+x+']와 방금 읽은 B['+x+']의 밝기 차이를 구합니다. ')+
            (left===0?t('No byte in that A block is needed from the cache again.',
              '방금 뺀 block은 이미 끝까지 읽었으므로 다시 가져올 필요가 없습니다.'):
              t('There are '+left+' more A bytes to read in that block, so we will fetch it again.',
                '방금 뺀 A의 block에는 아직 읽지 않은 픽셀이 '+left+'개 남아 있습니다. 나중에 이 block을 다시 가져와야 합니다.')):
          e.y===0?
            t('Keep A['+x+'] in a register. '+(e.hit?'The previous A read left the block in place.':'One fill supplies all 16 bytes, including the next '+(n-1)+' A reads.'),
              'A['+x+']를 register에 보관합니다. '+(e.hit?'바로 앞 픽셀과 같은 block에 있어서 hit입니다.':'16바이트를 함께 가져왔으므로 이어서 A에서 읽을 '+(n-1)+'개도 이미 cache에 있습니다.')):
            t('Use A['+x+'] from a register with B['+x+']. The register space is free again.',
              'Register에 보관한 A['+x+']와 방금 읽은 B['+x+']의 밝기 차이를 구합니다. 이제 이 값을 보관하던 자리는 비워도 됩니다.');
        return caption(t('Reads '+(start+1)+' to '+(start+32)+': order within this pair of blocks',
            (start+1)+'번째부터 '+(start+32)+'번째 요청까지: 두 block을 읽는 순서'))+
          hint(t('Numbers: order from 1 to 32. Outline: current read. R: A bytes still waiting in registers after this step.',
            '숫자 1부터 32는 픽셀을 읽는 순서를, 테두리는 방금 읽은 픽셀을 나타냅니다. R에 색이 칠해져 있으면 해당 열의 A 값이 아직 register에 남아 있다는 뜻입니다.'))+
          hitsKey()+
          duo(panel(baseline,this.at,t('Alternating','번갈아 읽기')),
            panel(grouped,this.at,t('Groups of '+n,n+'개씩 읽기')))+
          note('<b>'+t('Groups of '+n+': ',n+'개씩 읽을 때: ')+'</b>'+outcome)+
          caption(t('Bytes fetched for all 256 reads','256번의 요청으로 가져온 데이터의 총량'))+
          gauge(t('Alternating','번갈아 읽기'),baseline.cache.readBytes,4096,' B')+
          gauge(t('Groups of '+n,n+'개씩 읽기'),grouped.cache.readBytes,4096,' B',true);
      }
    };
  }
  const labs=[padding,locality,decoder,conflict,game,writeLab,matrixLab,groupedReads];
  document.querySelectorAll('.cm-lab[data-cm]').forEach(el=>mount(el,labs[+el.dataset.cm-1]));
})();
