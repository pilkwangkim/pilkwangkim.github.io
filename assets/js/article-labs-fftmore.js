/* Use the same radix-2 calculation for the network and both signal labs. */
(function () {
  'use strict';
  const tau = Math.PI * 2;
  const list = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
  const conjugate = ([x,y]) => [x, -y];
  const real = x => [x, 0];
  const round = x => Number(x.toFixed(3));
  const hann = (i, size) => .5 - .5*Math.cos(tau*i/size);

  function transform(samples) {
    // Rows at stage zero follow the leaf order of even/odd recursion.
    function leaves(indices) {
      if (indices.length === 1) return indices;
      const half = indices.length / 2;
      return leaves(list(half, i => indices[2*i])).concat(leaves(list(half, i => indices[2*i+1])));
    }
    const order = leaves(list(samples.length, i => i));
    const stages = [order.map(i => ({ value: samples[i] }))];
    for (let size = 2; size <= samples.length; size *= 2) {
      const prev = stages[stages.length - 1], next = [], half = size / 2;
      for (let base = 0; base < samples.length; base += size) {
        for (let k = 0; k < half; k++) {
          const pair = [base + k, base + k + half];
          const [a,b] = prev[pair[0]].value, [u,v] = prev[pair[1]].value;
          const t = -tau*k/size;
          const qx = u*Math.cos(t) - v*Math.sin(t), qy = u*Math.sin(t) + v*Math.cos(t);
          next[pair[0]] = { pair, value: [a+qx,b+qy] };
          next[pair[1]] = { pair, value: [a-qx,b-qy] };
        }
      }
      stages.push(next);
    }
    return { order, stages, spectrum: stages.at(-1).map(node => node.value) };
  }

  const integer = (x, lo, hi) => Number.isInteger(x) && x >= lo && x <= hi;
  const options = {
    reconstruct: s => integer(s.phase,-180,180) && s.phase % 15 === 0 &&
      typeof s.slow === 'boolean' && typeof s.fast === 'boolean',
    network: s => ['one','five','two','all'].includes(s.mode) && integer(s.stage,1,3),
    window: s => ['A','B'].includes(s.record) && [16,32,64].includes(s.size) &&
      integer(s.start,0,128-s.size) && s.start % 4 === 0
  };
  const valid = (key,s) => Boolean(s && typeof s === 'object' && !Array.isArray(s) &&
    Object.keys(s).length === (key === 'network' ? 2 : 3) && options[key](s));

  function reconstruct(s) {
    if (!valid('reconstruct',s)) throw new RangeError('Invalid frequency selection');
    const signal = list(32, n => Math.cos(tau*3*n/32) + .5*Math.cos(tau*(7*n/32 + s.phase/360)));
    const { spectrum } = transform(signal.map(real));
    const kept = [...(s.slow ? [3,29] : []), ...(s.fast ? [7,25] : [])];
    const filtered = spectrum.map((z,k) => kept.includes(k) ? conjugate(z) : real(0));
    const restored = transform(filtered).spectrum.map(([x]) => x / 32);
    return { signal, spectrum, kept, restored };
  }

  const samples = [1,2,3,0,0,0,0,0];
  function network(s) {
    if (!valid('network',s)) throw new RangeError('Invalid network view');
    const { order, stages } = transform(samples.map(real));
    // Trace backwards. A second request stops wherever a value is already available.
    function request(j, i, kind) {
      const node = stages[j][i];
      if (node.kind) return;
      node.kind = kind;
      if (j) node.pair.forEach(r => request(j-1,r,kind));
    }
    request(3,1,'base');
    const extra = { one: [], five: [5], two: [2], all: [0,2,3,4,5,6,7] };
    extra[s.mode].forEach(k => request(3,k,'added'));
    const counts = kind => stages.slice(1,s.stage+1).map(row => row.filter(n => n.kind === kind).length);
    return { order, stages, base: counts('base'), added: counts('added') };
  }

  function frames(s) {
    if (!valid('window',s)) throw new RangeError('Invalid analysis window');
    const signal = list(128, n => Math.cos(tau*(n < 64 ? 3 : 7)*n/32));
    if (s.record === 'B') signal.reverse();
    const weights = list(s.size, i => hann(i,s.size));
    const columns = list(1+(128-s.size)/4, col => {
      const block = weights.map((w,i) => real(w * signal[4*col+i]));
      const { spectrum } = transform(block);
      // One-sided magnitude corrected for the Hann sum L/2; do not double DC or Nyquist.
      return spectrum.slice(0,s.size/2+1).map(([a,b],k) =>
        Math.hypot(a,b) * (k === 0 || k === s.size/2 ? 2 : 4) / s.size);
    });
    const selected = columns[s.start/4];
    const peak = selected.indexOf(Math.max(...selected)) * 32/s.size;
    return { signal, columns, selected, peak };
  }

  if (typeof module === 'object' && module.exports) module.exports = { reconstruct, network, frames, valid };
  if (typeof window === 'undefined') return;

  const labs = window.ArticleLabs;
  const blue = 'var(--al-blue)', orange = 'var(--al-gold)', gray = 'var(--al-muted)';
  function complex([re,im]) {
    const x = round(re), y = round(im);
    return !y ? String(x) : !x ? y + 'i' : x + (y < 0 ? ' − ' : ' + ') + Math.abs(y) + 'i';
  }
  function setup(ctx, key, fields, draw) {
    ctx.root.classList.add('fm-lab');
    const read = () => Object.fromEntries(Object.entries(fields).map(([key,el]) => [
      key, el.type === 'checkbox' ? el.checked : el.type === 'range' || key === 'size' ? Number(el.value) : el.value
    ]));
    function render() {
      if (fields.start) {
        fields.start.max = String(128 - Number(fields.size.value));
        fields.start.dispatchEvent(new Event('change'));
      }
      draw(read());
    }
    ctx.onChange(render);
    ctx.stateLink('fft-' + key, { read, write(s) {
      if (!valid(key,s)) return false;
      if (fields.start) fields.start.max = String(128 - s.size);
      for (const [name,el] of Object.entries(fields)) {
        if (el.type === 'checkbox') el.checked = s[name];
        else el.value = String(s[name]);
      }
      render();
    } });
  }

  function canvas(ctx, h, label) {
    const root = ctx.svg('svg', { viewBox: '0 0 380 ' + h, role:'img', 'aria-label':label });
    function add(tag, attrs, value) {
      const e = ctx.svg(tag, attrs, value);
      root.append(e);
      return e;
    }
    function note(x,y,value,anchor='middle',fill='currentColor') {
      return add('text', {x,y,fill,'text-anchor':anchor}, value);
    }
    function line(x1,y1,x2,y2,stroke=gray,width=1,opacity=.35) {
      return add('line', {x1,y1,x2,y2,stroke,'stroke-width':width,opacity});
    }
    function trace(points,stroke,width,dash='none') {
      add('polyline', { points:points.map(p => p.join(',')).join(' '), fill:'none',
        stroke, 'stroke-width':width, 'stroke-dasharray':dash, 'stroke-linejoin':'round' });
    }
    return {root,add,note,line,trace};
  }
  function legend(ctx, entries) {
    return ctx.el('div',{class:'fm-legend'},entries.map(([symbol,ink,label]) =>
      ctx.el('span',{},[ctx.el('b',{style:'color:'+ink},symbol+' '),label])));
  }

  labs.register('fft-reconstruct', ctx => {
    const {control,metric,text,view,status} = ctx;
    const slow = control('Keep 3 Hz','3 Hz 유지',{type:'checkbox',value:true});
    const fast = control('Keep 7 Hz','7 Hz 유지',{type:'checkbox',value:false});
    const phase = control('7 Hz phase (°)','7 Hz phase (°)',{min:-180,max:180,step:15,value:0});
    const pos = metric('Input X[7]','입력 X[7]'), neg = metric('Input X[25]','입력 X[25]');
    setup(ctx,'reconstruct',{slow,fast,phase},s => {
      const { signal,spectrum,kept,restored } = reconstruct(s);
      pos.textContent = complex(spectrum[7]);
      neg.textContent = complex(spectrum[25]);
      const c = canvas(ctx,330,text('Input bins and reconstructed samples','입력의 DFT와 선택한 bin으로 복원한 파형'));
      const x = n => 32 + n*10.65, y = v => 224 - v*45;
      c.note(8,17,'|X[k]|','start');
      c.note(370,17,'k = 0 … 31','end',gray);
      for (const v of [0,8,16]) {
        c.note(22,111-v*4.55,v,'end',gray);
        c.line(29,106-v*4.55,366,106-v*4.55);
      }
      spectrum.forEach((z,k) => {
        c.line(x(k),106,x(k),110,gray,1,.7);
        const height = 4.55 * Math.hypot(...z);
        if (height < .001) return;
        const keep = kept.includes(k);
        c.add('rect',{x:x(k)-4,y:106-height,width:8,height,fill:keep ? blue : 'none',
          stroke:keep ? blue : gray,'stroke-width':1.4,'stroke-dasharray':keep ? 'none' : '3 2'});
        c.note(x(k),127,k,'middle',keep ? blue : gray);
      });
      for (const v of [-1,0,1]) {
        c.note(22,y(v)+5,v,'end',gray);
        c.line(30,y(v),366,y(v),gray,1,v ? .3 : .65);
      }
      for (const n of [0,8,16,24,31]) c.note(x(n),316,n);
      c.note(9,146,'x[n]','start');
      c.note(370,146,text('Sample n','측정 순서 n'),'end',gray);
      c.trace(signal.map((a,n) => [x(n),y(a)]),orange,3.5,'5 3');
      c.trace(restored.map((a,n) => [x(n),y(a)]),blue,2);
      restored.forEach((a,n) => c.add('circle',{cx:x(n),cy:y(a),r:2.7,fill:blue}));
      view.replaceChildren(legend(ctx,[['▮',blue,text('Kept','유지')],['▯',gray,text('Set to zero','제거')],
        ['┄',orange,text('Input','입력')],['●',blue,text('Reconstruction','복원 결과')]]),c.root);
      status.textContent = s.slow && s.fast
        ? text('Both pairs are present. All 32 dots match the original, even when the 7 Hz phase changes.',
          '두 쌍을 모두 남겼습니다. 7 Hz의 phase를 바꿔도 복원한 32개 값이 입력과 모두 일치합니다.')
        : s.slow ? text('Bins 3 and 29 recover the 3 Hz wave. Change the 7 Hz phase: only the dashed input moves.',
          '3번과 29번 bin만 남기면 3 Hz 진동만 보입니다. 7 Hz의 phase를 바꾸면 점선으로 그린 입력만 달라집니다.')
        : s.fast ? text('Bins 7 and 25 recover the 7 Hz wave. At '+s.phase+'°, its first sample is '+round(restored[0])+'. The phase shifts the peaks, not the bar heights.',
          '7번과 25번 bin으로 복원한 7 Hz 진동의 첫 값은 '+round(restored[0])+'입니다. phase를 바꾸면 봉우리의 위치가 바뀌어도 두 막대의 높이는 그대로입니다.')
        : text('All bins are zero. Every reconstructed sample is zero.', '모든 bin을 0으로 바꿨으니 복원한 값도 모두 0입니다.');
    });
  });

  labs.register('fft-network', ctx => {
    const {control,metric,text,view,status} = ctx;
    const mode = control('Target bins','구할 값',{type:'select',value:'one',options:[
      {value:'one',en:'X[1] only',ko:'X[1]만'},
      {value:'five',en:'Add X[5]',ko:'X[5] 추가'},
      {value:'two',en:'Add X[2]',ko:'X[2] 추가'},
      {value:'all',en:'All eight',ko:'전체 8개'}
    ]});
    const stage = control('Through stage','계산 단계',{min:1,max:3,value:3});
    const count = metric('Additions + subtractions','덧셈과 뺄셈 횟수');
    const extra = metric('Extra beyond X[1]','추가 계산 횟수');
    const total = values => values.reduce((a,b) => a+b,0);
    setup(ctx,'network',{mode,stage},s => {
      const {order,stages,base,added} = network(s);
      const sizes = base.map((x,i) => x + added[i]);
      count.textContent = total(sizes);
      extra.textContent = '+' + total(added);
      const c = canvas(ctx,315,text('Paths from samples to the requested bins','입력에서 선택한 bin까지 계산 경로'));
      const x = j => 51 + j*91, y = r => 43 + 33*r;
      const ink = {base:blue,added:orange,off:gray};
      const kind = (j,node) => j <= s.stage && node.kind || 'off';
      // Each coloured node after the inputs is a sum or difference. Plain crossings do not join.
      for (const layer of ['off','base','added']) {
        for (let j = 1; j <= 3; j++) {
          stages[j].forEach((node,r) => {
            if (kind(j,node) !== layer) return;
            for (const from of node.pair)
              c.line(x(j-1),y(from),x(j),y(r),ink[layer],layer === 'off' ? 1.2 : 2.4,layer === 'off' ? .22 : .95);
          });
        }
      }
      stages.forEach((nodes,j) => {
        c.note(x(j),18,j ? (2**j)+'-pt' : 'x[n]','middle',j <= s.stage ? 'currentColor' : gray);
        if (j) c.note(x(j),308,sizes[j-1] ?? '…','middle',j <= s.stage ? blue : gray);
        nodes.forEach((node,r) => {
          const layer = kind(j,node), color = ink[layer];
          if (j === 0) c.note(38,y(r)+5,'x['+order[r]+']','end');
          if (j === 3) {
            const label = c.note(337,y(r)+5,'X['+r+']','start',ink[node.kind] || gray);
            if (node.kind) label.style.fontWeight = '700';
          }
          const shape = layer === 'added'
            ? c.add('rect',{x:x(j)-5.2,y:y(r)-5.2,width:10.4,height:10.4,fill:color})
            : c.add('circle',{cx:x(j),cy:y(r),r:layer === 'off' ? 3.4 : 5.8,fill:color});
          shape.setAttribute('stroke','var(--fm-bg)');
          shape.setAttribute('stroke-width','1.4');
          if (layer !== 'off') shape.append(ctx.svg('title',{},complex(node.value)));
        });
      });
      c.line(11,288,368,288);
      c.note(x(0),308,text('Ops','횟수'));
      view.replaceChildren(legend(ctx,[['●',blue,text('For X[1]','X[1] 계산')],['■',orange,text('Additional','추가 계산')]]),c.root);
      const first = text('Stage '+s.stage+': '+sizes.at(-1)+' of 8 results. ',
        s.stage+'단계에서 필요한 값은 8개 중 '+sizes.at(-1)+'개입니다. ');
      const details = {
        one: text('Each blue result uses two values from the previous column. Three stages turn eight inputs into X[1].',
          '파란 점 하나를 계산할 때마다 앞 단계의 값 두 개가 필요합니다. 입력 8개로 시작해 세 단계를 거치면 X[1]을 얻습니다.'),
        five: s.stage === 3
          ? text('X[5] reuses both inputs of X[1] and the same rotation. Just subtract Q instead of adding it.',
            'X[5]는 X[1]을 구할 때 쓴 E와 Q로 계산합니다. E에서 Q를 빼기만 하면 됩니다.')
          : text('X[5] needs exactly the same values as X[1] so far. The paths split at stage 3.',
            '여기까지는 X[5]에 필요한 값이 X[1]과 똑같습니다. 두 경로는 3단계에서 갈라집니다.'),
        two: text('X[2] uses the same eight samples but none of the intermediate results for X[1].',
          'X[2]를 구할 때도 입력은 같은 8개지만 X[1]의 중간 계산 결과는 쓰지 않습니다.'),
        all: text('Each complete column has four butterflies. Each butterfly makes one sum and one difference.',
          '한 열에서 butterfly를 네 번 계산합니다. 한 번에 덧셈과 뺄셈을 하나씩 하니 모두 여덟 번입니다.')
      };
      status.textContent = first + details[s.mode];
    });
  });

  // Same endpoints as the static figure; here 1 unit means a bin-centred, unit-amplitude cosine.
  const palette = [[15,36,58],[22,84,132],[73,143,182],[160,204,209],[255,204,97]];
  function heat(v) {
    const p = Math.min(1,v)*4, i = Math.min(3,Math.floor(p));
    return 'rgb('+palette[i].map((x,m) => Math.round(x+(p-i)*(palette[i+1][m]-x))).join(',')+')';
  }

  labs.register('fft-window', ctx => {
    const {control,metric,text,view,status} = ctx;
    const record = control('Record','기록',{type:'select',value:'A',options:[{value:'A'},{value:'B'}]});
    const size = control('Samples per FFT','한 구간의 sample 수',{type:'select',value:32,options:[16,32,64].map(value=>({value}))});
    const start = control('Start sample','첫 sample 번호',{min:0,max:96,step:4,value:0});
    const time = metric('Window (s)','분석 구간 (초)');
    const spacing = metric('Bin spacing','Bin 간격');
    const column = metric('Column','선택한 열');
    setup(ctx,'window',{record,size,start},s => {
      const {signal,columns,selected,peak} = frames(s);
      const t0 = s.start/32, t1 = (s.start+s.size)/32, spacingHz = 32/s.size;
      time.textContent = '['+t0+', '+t1+')';
      spacing.textContent = spacingHz+' Hz';
      column.textContent = (s.start/4+1)+' / '+columns.length;
      const c = canvas(ctx,425,text('Signal, spectrogram and selected column','파형, spectrogram과 선택한 열의 주파수 분포'));
      // Both time axes use seconds. A cell lies at the peak of its periodic Hann window.
      const x = n => 36 + n*2.5, y = a => 69-a*36;
      c.note(11,17,text('Record ','기록 ')+s.record,'start');
      c.note(365,17,text('Time (s)','시간 (초)'),'end',gray);
      c.add('rect',{x:x(s.start),y:29,width:s.size*2.5,height:80,fill:orange,opacity:.13});
      for (const n of [s.start,s.start+s.size]) c.line(x(n),29,x(n),109,orange,1.6,1);
      for (const v of [-1,0,1]) {
        c.note(26,y(v)+5,v,'end',gray);
        c.line(x(0),y(v),x(128),y(v));
      }
      c.trace(signal.map((a,n) => [x(n),y(a)]),blue,1.8);
      c.trace(list(s.size+1, i => [x(s.start+i),y(hann(i,s.size))]),orange,2.3,'4 2');
      for (let i=0;i<=4;i++) c.note(x(i*32),127,i);

      c.note(11,152,text('Frequency (Hz)','주파수 (Hz)'),'start');
      c.note(250,152,0,'end');
      for (let i=0;i<40;i++) c.add('rect',{x:255+i*2.3,y:141,width:3.2,height:11,fill:heat(i/39)});
      c.note(353,152,1,'start');
      const Y = f => 268-f*6, center = x(s.start+s.size/2);
      for (const f of [0,4,8,12,16]) {
        c.note(26,Y(f)+5,f,'end',gray);
        c.line(x(0),Y(f),x(128),Y(f));
      }
      const cellH = 6*spacingHz;
      const map = c.add('g',{'shape-rendering':'crispEdges'});
      columns.forEach((values,i) => values.forEach((a,k) =>
        map.append(ctx.svg('rect',{x:x(4*i+s.size/2)-5,y:Y(k*spacingHz)-cellH/2,
          width:10,height:cellH,fill:heat(a)}))));
      c.add('circle',{cx:center,cy:y(1),r:3.3,fill:orange});
      c.add('path',{d:'M'+(center-5)+' 156h10l-5 7Z',fill:orange});
      c.add('rect',{x:center-5,y:165,width:10,height:110,stroke:'#fff','stroke-width':3,fill:'none'});
      c.add('rect',{x:center-5,y:165,width:10,height:110,stroke:'#ee7026','stroke-width':1.7,fill:'none'});
      for (let i=0;i<=4;i++) c.note(x(i*32),293,i);
      c.note(11,320,text('Selected column','선택한 열'),'start');
      c.note(365,320,text('Frequency (Hz)','주파수 (Hz)'),'end',gray);
      const barY = a => 398-61*a, barX = f => 42+19.5*f;
      for (const a of [0,.5,1]) {
        c.line(35,barY(a),361,barY(a));
        c.note(29,barY(a)+5,a,'end',gray);
      }
      const ticks = s.size === 16 ? [0,2,4,6,8,10,12,14,16] : [0,3,7,10,13,16];
      for (const f of ticks) c.note(barX(f),418,f);
      selected.forEach((a,k) => c.line(barX(k*spacingHz),barY(0),barX(k*spacingHz),barY(a),orange,
        Math.min(12,14*spacingHz),1));
      view.replaceChildren(legend(ctx,[['━',blue,text('Samples','측정값')],['┄',orange,'Hann window']]),c.root);
      const mixed = t0 < 2 && t1 > 2;
      const f = (s.record === 'A') === (t1 <= 2) ? 3 : 7;
      status.textContent = (mixed
        ? text('This window straddles the switch at 2 s. Parts near the dashed peak carry more weight. ',
          '2초를 전후로 두 진동이 모두 들어옵니다. 점선이 가장 높은 곳에 가까울수록 측정값에 더 큰 가중치를 줍니다. ')
        : text('This window contains only the '+f+' Hz wave. ', '이 구간에는 '+f+' Hz 진동만 있습니다. ')) +
        (s.size === 16
          ? text('Bins lie 2 Hz apart, so neither 3 nor 7 Hz has a bin of its own.',
            'Bin 간격이 2 Hz라서 3 Hz와 7 Hz 모두 이웃한 두 bin 사이에 있습니다.')
          : text('The tallest bar is at '+peak+' Hz.', '가장 높은 막대는 '+peak+' Hz에 있습니다.'));
    });
  });

})();
