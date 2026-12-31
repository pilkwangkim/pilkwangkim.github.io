/* Memory repair: one-based R,C labels throughout. All four experiments are local. */
(function memoryRepair() {
  'use strict';

  const seq = (n, f) => Array.from({length:n}, (_,i)=>f(i+1));
  const join = (xs,f) => xs.map(f).join('');
  const btn = (id, name, extra='') =>
    '<button type="button" data-do="'+id+'" '+extra+'>'+name+'</button>';
  const pressed = b => 'aria-pressed="'+b+'"';
  const off = b => b?'disabled':'';
  const select = (id,label,value,items) =>
    '<label>'+label+'<select data-field="'+id+'">'+
      join(items,([k,v])=>'<option value="'+k+'" '+(k===value?'selected':'')+'>'+v+'</option>')+
    '</select></label>';
  const actions = (...items) => '<div class="mr-row mr-actions">'+items.join('')+'</div>';
  const controls = (...items) => '<div class="mr-controls mr-simple">'+items.join('')+'</div>';
  const info = msg => '<div class="mr-info" role="status">'+msg+'</div>';
  const desc = msg => '<div class="mr-minor">'+msg+'</div>';
  const mark = (ok,msg) => '<b class="'+(ok?'mr-pass':'mr-bad')+'">'+msg+'</b>';

  function mount(el,title,draw,change) {
    const t = (en,ko) => el.lang==='ko'?ko:en;
    el.setAttribute('role','group');
    el.setAttribute('aria-label',t(...title));
    const head = '<div class="mr-head"><span><b>Lab 0'+el.dataset.mr+(el.dataset.ecc==='true'?' + ECC':'')+'</b>'+
      t(...title)+'</span>'+btn('reset',t('Reset','초기화'))+'</div>';
    function render(control) {
      const active = control && document.activeElement === control;
      const attr = control?.hasAttribute('data-guard') ? 'data-guard' :
        control?.dataset.do ? 'data-do' : 'data-field';
      el.innerHTML = head+draw(t);
      if (active) {
        const next = el.querySelector('['+attr+'="'+control.getAttribute(attr)+'"]');
        (next?.disabled ? el.querySelector('[data-do="reset"]') : next)?.focus({preventScroll:true});
      }
    }
    el.addEventListener('click', e=>{
      const b = e.target.closest('button[data-do],button[data-guard]');
      if (!b || b.disabled) return;
      if (b.hasAttribute('data-guard')) {
        if (b.getAttribute('aria-pressed') === 'true') return;
        change('guard',Number(b.dataset.guard));
      } else change(b.dataset.do);
      render(b);
    });
    el.addEventListener('change', e=>{
      const field = e.target.dataset.field;
      if (!field) return;
      change(field,Number(e.target.value));
      render(e.target);
    });
    render();
  }

  // We only need four bins. Invert the exact binomial CDF through k=2.
  // Reuse a uniform draw per array as N or p changes, but not across batches.
  function batch(n, p, seed) {
    const prob = [Math.exp(n*Math.log1p(-p))];
    for (let k=1;k<=2;k++) prob.push(prob[k-1]*(n-k+1)*p/((1-p)*k));
    const cut = [prob[0],prob[0]+prob[1],prob[0]+prob[1]+prob[2]];
    prob.push(1-cut[2]);
    const sample = [0,0,0,0];
    let state = Math.imul(0x9e3779b9, seed);
    const bins = seq(1000,()=>{
      state = (Math.imul(1664525,state)+1013904223)>>>0;
      const u = state/4294967296;
      const k = u<cut[0]?0:u<cut[1]?1:u<cut[2]?2:3;
      sample[k]++;
      return k;
    });
    return {prob,sample,bins};
  }

  function manufacture(el) {
    const initial = {power:20,ppm:1,seed:1};
    let s = {...initial};
    mount(el,['Test 1,000 arrays','SRAM 1,000개 검사'], t=>{
      const {prob,sample,bins} = batch(2**s.power, s.ppm*1e-6, s.seed);
      const palette = ['blue','rule','orange','warn'];
      const colors = palette.map(name=>'var(--mr-'+name+')');
      const keys = ['0','1','2','3+'];
      const expected = prob.map(x=>(x*1000).toFixed(1));
      const legend = join(keys,(k,i)=>'<span><i class="mr-swatch" style="background:'+colors[i]+'"></i>K = '+k+'</span>');
      const tiles = join(bins,(k,i)=>'<rect x="'+(i%50)*10+'" y="'+Math.floor(i/50)*10+'" width="8.4" height="8.4" fill="'+colors[k]+'"/>');
      const bars = join(keys,(k,i)=>'<b>'+k+'</b><div class="mr-scale" aria-hidden="true">'+
        '<span style="width:'+sample[i]/10+'%"></span><i style="left:'+prob[i]*100+'%"></i></div>'+
        '<span>'+sample[i]+'</span><span>'+expected[i]+'</span>');
      return controls(
        select('power',t('Capacity','저장 용량'),s.power,[
          [18,'256 Kibit'],[19,'512 Kibit'],[20,'1 Mibit'],[21,'2 Mibit'],[22,'4 Mibit']
        ]),
        select('ppm',t('Bit failure p','Bit당 불량 확률 p'),s.ppm,[.25,.5,1,1.5,2,2.5,3].map(x=>[x,x+' ppm'])))+
        '<div class="mr-step">'+btn('sample',t('New sample','다시 뽑기'))+'<span>Seed '+s.seed+'</span></div>'+
        desc(t('One square per array. K counts failed bits.','네모 하나는 SRAM 한 개를, K는 그 안의 불량 bit 수를 나타냅니다.'))+
        '<svg class="mr-sample" aria-hidden="true" viewBox="0 0 500 200">'+tiles+'</svg>'+
        '<div class="mr-legend">'+legend+'</div>'+
        '<div class="mr-data"><div class="mr-hist"><b>K</b><span></span>'+
        '<b>'+t('Sample','표본')+'</b><b>'+t('Expected','기댓값')+'</b>'+bars+'</div>'+
        desc(t('Bar: observed count out of 1,000. Orange mark: expected count.',
          '불량 bit 수에 따라 SRAM 1,000개를 나눴습니다. 막대는 각 그룹에 속한 SRAM 수를, 주황색 선은 기댓값을 나타냅니다.'))+'</div>'+
        info(t('No failed bits: ','이번에 뽑은 SRAM 중 불량이 한 곳도 없는 비율은 ')+
          '<b>'+(sample[0]/10).toFixed(1)+'%</b>'+t(' in this sample, ','입니다. 이론값은 ')+
          (prob[0]*100).toFixed(2)+'%'+t(' in theory.','입니다.'));
    },(id,value)=>{
      if (id==='reset') s={...initial};
      else if (id==='sample') s.seed++;
      else s[id]=value;
    });
  }

  function traceWord(el) {
    const initial = {addr:1,spare:0,bits:'01100110'};
    let s = {...initial};
    mount(el,['Write a word and read it back','같은 주소에 쓴 값을 다시 읽으면?'],t=>{
      const r=s.addr+1, sr=s.spare===1 || s.spare===3, sc=s.spare===2 || s.spare===3;
      const row=sr && r===2?5:r;
      const raw = r===2 && !s.spare?s.bits.slice(0,4)+'1'+s.bits.slice(5):s.bits;
      const bit = i=>'bit '+i;
      const write = seq(8,i=>btn('bit'+i,s.bits[i-1],
        'aria-label="'+bit(i)+': '+s.bits[i-1]+'" '+pressed(s.bits[i-1]==='1'))).join('');
      const read = seq(8,i=>'<span class="'+(raw[i-1]===s.bits[i-1]?'':'mr-bad')+'">'+raw[i-1]+'</span>').join('');
      const matrix = '<span></span>'+seq(9,c=>'<span class="'+(sc && c===9?'mr-active':'')+'">'+(c===9?'SC':'C'+c)+'</span>').join('')+
        seq(5,i=>{
          const name = i===5?'SR':'R'+i;
          return '<span class="'+(row===i?'mr-active':'')+'">'+name+'</span>'+seq(9,j=>{
            const stuck=i===2&&j===5, spare=i===5||j===9, bypass=(sr&&i===2)||(sc&&j===5);
            const active = row===i && !bypass && (j!==9||sc);
            const pos = j===9?5:j;
            const classes = 'mr-cell'+(spare?' mr-spare':'')+(active?' mr-active':'')+
              (bypass?' mr-bypass':'')+(stuck?' mr-stuck':'');
            return '<span class="'+classes+'">'+(stuck?'1':active?s.bits[pos-1]:'')+'</span>';
          }).join('');
        }).join('');
      const path = s.addr.toString(2).padStart(2,'0')+' → '+(row===5?'SR':'R'+row)+', bit 5 → '+(sc?'SC':'C5');
      const meaning = row===5 && sc?
        t('Bit 5 uses the cell at the intersection of SR and SC.','다섯 번째 bit는 SR과 SC가 만나는 오른쪽 아래 칸에 저장합니다.'):
        row!==2 || sc?
        t('The read path skips R2C5.','이때는 R2C5를 읽지 않습니다.'):
        raw===s.bits?t('The fault is hidden: bit 5 was already 1.','5번 bit에 마침 1을 써서 불량이 드러나지 않았습니다.'):
          t('Bit 5 reads 1 instead of 0.','5번 bit에 0을 썼는데 읽어 보니 1입니다.');
      return controls(
        select('addr',t('Address','주소'),s.addr,seq(4,i=>[i-1,(i-1).toString(2).padStart(2,'0')+' (R'+i+')'])),
        select('spare',t('Replacement','교체할 곳'),s.spare,[
          [0,t('None','교체 안 함')],[1,'R2 → SR'],[2,'C5 → SC'],[3,'R2 + C5 → SR + SC']
        ]))+
        desc(t('Tap a bit to change the write data. Each edit repeats the write and read.',
          '‘쓸 값’에서 바꿀 bit를 누르세요. 설정을 바꿀 때마다 새로 쓰고 다시 읽습니다.'))+
        '<b>'+t('Write','쓸 값')+'</b><div class="mr-word">'+write+'</div>'+
        '<div class="mr-grid mr-physical" aria-hidden="true">'+matrix+'</div>'+
        desc(t('Blue: cells used for this word. Stripes: bypassed by repair. SR / SC: spare row / column. R2C5 is stuck at 1.',
          '파란 칸은 이번 word에 쓰는 cell이고, 빗금 친 칸은 교체한 곳입니다. SR은 spare row, SC는 spare column입니다. R2C5는 어떤 값을 써도 1로 읽힙니다.'))+
        '<b>'+t('Read','읽은 값')+'</b><div class="mr-word">'+read+'</div>'+
        info('<b>'+path+'</b><br>'+mark(raw===s.bits,raw===s.bits?t('Match. ','일치합니다. '):t('Mismatch. ','값이 다릅니다. '))+meaning);
    },(id,value)=>{
      if (id==='reset') s={...initial};
      else if (id.startsWith('bit')) {
        const i=Number(id.slice(3))-1;
        s.bits=s.bits.slice(0,i)+(1-Number(s.bits[i]))+s.bits.slice(i+1);
      } else s[id]=value;
    });
  }

  const faults = {A:[11,15,16,21], B:[11,15,21,25]};
  const rowOf = f=>Math.floor(f/10), colOf = f=>f%10;
  const pending = (fs,rs,cs)=>fs.filter(f=>!rs.includes(rowOf(f)) && !cs.includes(colOf(f)));
  const originalMaps = new Map();
  function byWord(misses) {
    const counts = [0,0,0,0];
    for (const f of misses) counts[rowOf(f)-1]++;
    return counts;
  }

  // Count possible mismatches, not observed bit flips. The bars show
  // a bound for each word separately, not physical column positions.
  function guardView(lang, counts, extra) {
    const t = (en,ko) => lang === 'ko' ? ko : en;
    const e = extra ? 1 : 0;
    const option = (k, label) => '<button type="button" data-guard="'+k+'" '+
      pressed(e===k)+'>'+label+' <small>e = '+k+'</small></button>';
    const exceed = [];
    const bars = counts.map((n,i)=>{
      // An extra flip must be at another, healthy position.
      const add = n<8 ? e : 0, sum = n+add;
      const row = 'R'+(i+1);
      if (sum>1) exceed.push(row);
      const ticks = seq(8,k=>k<=n?'<i class="mr-risk">×</i>':
        k<=sum?'<i class="mr-extra">+</i>':'<i></i>').join('');
      return '<div class="mr-limit-row'+(sum>1?' mr-bad':'')+'" data-bound="'+sum+'">'+
        '<b>'+row+'</b><span aria-hidden="true">'+ticks+'</span>'+
        '<b>'+n+' + '+add+' = '+sum+'</b></div>';
    }).join('');
    const pass = !exceed.length;
    const report = pass ?
      (extra ? t('Every word can tolerate one new error.', '어느 word에서 오류가 하나 더 생기더라도 고칠 수 있습니다.') :
        t('At most one bit per word can be wrong under this assumption.', '한 word에서 틀릴 수 있는 bit는 많아야 하나입니다. ECC로 모두 복구할 수 있습니다.')) :
      exceed.join(', ')+t(' can exceed the one-bit limit. Recovery is not guaranteed.',
        '에서는 두 bit 이상 틀릴 수 있습니다. 이때는 복구를 보장할 수 없습니다.');
    return '<section class="mr-guard" data-result="'+(pass?'pass':'fail')+'">'+
      '<strong>'+t('What must SECDED correct?', '이 조건에서 SECDED로 원래 값을 복구할 수 있을까요?')+'</strong>'+
      '<div class="mr-options">'+option(0,t('Stuck cells only','추가 오류 없음'))+
      option(1,t('Allow one more error','추가 오류 하나까지'))+'</div>'+
      '<div class="mr-limit-label">'+t('Each bar is an upper bound, not a count of observed errors. Beyond the line, SECDED cannot guarantee recovery.',
        '막대는 실제 오류 수가 아니라 word별 오류 수의 상한입니다. 세로선을 넘으면 복구를 보장할 수 없습니다.')+'</div>'+
      '<div class="mr-limits">'+bars+'</div>'+
      '<div class="mr-limit-key"><span>× '+t('Stuck cell','남은 불량')+'</span><span>+ '+
      t('Extra error','추가 오류')+'</span></div>'+
      '<div role="status">'+mark(pass,pass?'PASS':'FAIL')+' &nbsp; '+report+'</div></section>';
  }
  window.MRGuard = {html:guardView};
  const allowance = s => s.ecc && !s.extra ? 1 : 0;

  // One codeword per row. Fix a column subset first: each row with more
  // than one remaining fault must be replaced. When the budget runs out,
  // taking the largest such rows minimizes the total excess over one.
  function solveECC(s,keep) {
    let best;
    const fixedR=keep?s.rs:[], fixedC=keep?s.cs:[];
    for (let mask=0;mask<256;mask++) {
      const cs = seq(8,c=>c).filter(c=>mask&(1<<(c-1)));
      if (cs.length>s.nc || fixedC.some(c=>!cs.includes(c))) continue;
      const counts = byWord(pending(s.fs,fixedR,cs));
      const forced = [1,2,3,4].filter(r=>counts[r-1]>1)
        .sort((a,b)=>counts[b-1]-counts[a-1] || a-b);
      const rs = fixedR.concat(forced.slice(0,s.nr-fixedR.length));
      const misses = pending(s.fs,rs,cs);
      const excess = forced.slice(s.nr-fixedR.length).reduce((sum,r)=>sum+counts[r-1]-1,0);
      const used = rs.length+cs.length;
      if (!best || excess<best.excess || (excess===best.excess && (used<best.used ||
         (used===best.used && misses.length<best.misses.length)))) {
        best={rs,cs,misses,used,excess};
      }
    }
    return best;
  }

  // Without ECC, enumerate row masks. For each one the column groups
  // are disjoint, so take the busiest columns to maximize full coverage.
  function solve(s,keep=false) {
    if (allowance(s)) return solveECC(s,keep);
    let best;
    const fixedR=keep?s.rs:[], fixedC=keep?s.cs:[];
    for (let mask=0;mask<16;mask++) {
      const rs = [1,2,3,4].filter(r=>mask&(1<<(r-1)));
      if (rs.length>s.nr || fixedR.some(r=>!rs.includes(r))) continue;
      const left = pending(s.fs,rs,fixedC);
      const count = c=>left.filter(f=>colOf(f)===c).length;
      const candidates = seq(8,i=>i).filter(count).sort((a,b)=>count(b)-count(a)||a-b);
      const cs = fixedC.concat(candidates.slice(0,s.nc-fixedC.length));
      const misses = pending(left,[],cs);
      const used = rs.length+cs.length;
      if (!best || best.misses.length>misses.length ||
         (best.misses.length===misses.length && best.used>used)) {
        best={rs,cs,misses,used,excess:misses.length};
      }
    }
    return best;
  }

  function puzzle(el) {
    const revisit = el.dataset.ecc==='true';
    const initial = {fs:revisit?faults.B:faults.A, rs:revisit?[1]:[], cs:[], nr:1, nc:1, ecc:revisit, extra:false};
    let s = {...initial}, history=[], notice='';
    if (!revisit) originalMaps.set(el.lang,()=>({...s,fs:[...s.fs],rs:[...s.rs],cs:[...s.cs]}));
    const label = f=>'R'+rowOf(f)+'C'+colOf(f);
    function hint(t) {
      const answer = solve(s,true);
      if (answer.excess) {
        const optimum = solve(s);
        if (!optimum.excess) {
          const wrongRow = s.rs.find(r=>!optimum.rs.includes(r));
          const key = wrongRow?'R'+wrongRow:'C'+s.cs.find(c=>!optimum.cs.includes(c));
          return [key,t('A solution exists, but not with this combination. Try releasing '+key+'.',
            '지금 고른 줄로는 해결할 수 없습니다. '+key+' 선택을 취소해 보세요.')];
        }
        if (allowance(s)) return ['',t('Even the best choice leaves at least two faults in some word. Try adding a spare.',
          '어떻게 골라도 불량이 두 곳 이상 남는 codeword가 있습니다. Spare를 늘려 보세요.')];
        const key=label(optimum.misses[0]);
        return [key,t('Minimum number of uncovered cells: '+optimum.misses.length+'. One optimal choice leaves '+key+' uncovered.',
          '불량 cell이 적어도 '+optimum.misses.length+'개 남습니다. ‘해답 보기’를 누르면 '+key+'에 불량이 남는 걸 볼 수 있습니다.')];
      }
      const neededR = answer.rs.find(i=>!s.rs.includes(i));
      const key = neededR?'R'+neededR:'C'+answer.cs.find(i=>!s.cs.includes(i));
      return [key,t('One solution starts with '+key+'. Which failures remain?',
        key+'부터 골라 보세요. 어디에 불량이 남을까요?')];
    }
    const toggle = (items,x)=>items.includes(x)?items.filter(v=>v!==x):items.concat(x);
    const title = revisit ? ['Which words can we recover?','어떤 codeword를 복구할 수 있을까?'] :
      ['Choose the spare lines','어느 줄을 교체할까?'];
    mount(el,title, t=>{
      const missed = pending(s.fs,s.rs,s.cs);
      const counts = byWord(missed);
      const worst = Math.max(...counts);
      const allowed = allowance(s), pass = worst<=allowed;
      let [suggest,msg]=notice==='hint' && !pass?hint(t):['',''];
      if (notice==='solve' && !allowed) msg=missed.length?
        t('Best partial repair. No selection within budget covers the entire map.',
          '지금 쓸 수 있는 spare로는 모든 불량을 피할 수 없습니다. 이 조합에서 남는 불량이 가장 적습니다.'):
        t('All failures covered with the fewest possible lines.','불량을 모두 피했습니다. 이보다 적은 수의 spare로는 불가능합니다.');
      if (notice==='solve' && allowed) msg=pass ?
        t('This uses the fewest spares that keep every word within its limit.',
          '각 codeword에 불량이 한 곳도 없거나 한 곳만 남습니다. 이 조건을 만족하는 조합 중 spare를 가장 적게 썼습니다.') :
        t('No solution fits. This minimizes the total number of faults above the one-per-word limit.',
          '어떻게 골라도 불합격입니다. 각 codeword에서 불량 한 곳씩을 빼고 세면 이 조합에서 불량이 가장 적게 남습니다.');
      if (!msg && !missed.length && !s.ecc) msg=s.fs.length?
        t('All failures covered. Try moving one fault.','불량 cell을 모두 피했습니다. 이번에는 불량 위치를 한 곳만 바꿔 보세요.'):
        t('Tap a cell to add a fault.','불량으로 표시할 칸을 누르세요.');
      const header = (axis,i)=>{
        const name=axis+i, rows=axis==='R';
        const set=rows?s.rs:s.cs, budget=rows?s.nr:s.nc;
        const on=set.includes(i);
        return btn(name,name,'class="mr-axis'+(rows?'':' mr-col-axis')+(suggest===name?' mr-suggest':'')+'" '+
          pressed(on)+' '+off(!on&&set.length>=budget)+' aria-label="'+
          t('Replace '+name,name+' 교체')+'"');
      };
      const cell = (r,c)=>{
        const f=10*r+c, bad=s.fs.includes(f), covered=s.rs.includes(r)||s.cs.includes(c);
        const single=allowed && bad && !covered && counts[r-1]===1;
        const txt=label(f)+' '+(bad?t('failed','불량'):t('good','정상'))+
          (covered?t(', bypassed',', 교체'):'');
        const shade=(s.cs.includes(c)?' mr-col-selected':'')+(s.rs.includes(r)?' mr-row-selected':'');
        return btn('f'+f,bad?(covered?'✓':'×'):'','class="mr-cell'+(covered?' mr-covered'+shade:'')+
          (bad?' mr-fault':'')+(single?' mr-single':'')+
          (suggest===label(f)?' mr-suggest':'')+'" aria-label="'+txt+'" '+pressed(bad));
      };
      const count = r=>{
        const n=counts[r-1];
        const state=n===0?'clear':n===1 && allowed?'single':'over';
        return '<span class="mr-count mr-'+state+'" aria-label="R'+r+
          t(': faults left ',': 남은 불량 ')+n+'">'+n+'</span>';
      };
      const board='<span></span>'+seq(8,c=>header('C',c)).join('')+
        '<span class="mr-left">'+t('Left','잔여')+'</span>'+
        seq(4,r=>header('R',r)+seq(8,c=>cell(r,c)).join('')+count(r)).join('');
      const nums = n=>seq(n+1,i=>[i-1,i-1]);
      const status = t('Uncovered: ','남은 불량: ')+missed.length+' / '+s.fs.length;
      const importMap = revisit && originalMaps.has(el.lang) ?
        btn('import',t('Load Lab 03','Lab 03 불러오기')) : '';
      const mode = actions(btn('physical',t('Spares only','Spare만 사용'),pressed(!s.ecc)),
        btn('ecc',t('Spares + ECC','Spare + ECC'),pressed(s.ecc)));
      const guard = revisit && s.ecc;
      const rule = guard ?
        t('One SECDED word per row, including check bits. Choose the required protection below the map.',
          '한 row에 check bit를 포함한 SECDED codeword 하나를 저장합니다. 아래에서 추가 오류 조건을 바꿔 보세요.') : s.ecc ?
        t('One SECDED codeword per row. Count stuck cells, including check bits. Assume no other errors.',
          'Row마다 codeword 하나를 저장합니다. Check bit 자리의 불량도 셉니다. 추가 오류는 없다고 가정합니다.') :
        t('Every failed cell must be bypassed.','불량 cell을 하나도 쓰지 않도록 교체할 줄을 골라 보세요.');
      const legend = guard ? '' :
        s.ecc ? '<div class="mr-legend mr-count-key">'+
        '<span class="mr-clear">'+t('0: No faults','0: 불량 없음')+'</span>'+
        '<span class="mr-single">'+t('1: ECC suffices','1: ECC로 복구')+'</span>'+
        '<span class="mr-over">'+t('2+: No guarantee','2 이상: 보장 안 됨')+'</span></div>' : '';
      const worstRow = 'R'+(counts.indexOf(worst)+1);
      let outcome='';
      if (s.ecc && !guard) {
        if (worst===2) outcome=t('Both faulty bits in '+worstRow+' could read incorrectly. SECDED detects that pair but cannot correct it.',
          worstRow+'에서 두 bit를 모두 잘못 읽으면 SECDED로 오류를 검출할 수는 있어도 고칠 수는 없습니다.');
        else if (!pass) outcome=t(worstRow+' has '+worst+' faulty positions. Some messages may not be recoverable.',
          worstRow+'에 불량이 '+worst+'곳 남았습니다. 어떤 값을 썼느냐에 따라 복구가 안 될 수도 있습니다.');
        else if (worst) outcome=t('All messages are recoverable. A word with one fault has no guarantee against an additional error.',
          '어떤 데이터든 복구할 수 있습니다. 단, 불량이 남은 codeword에서 한 bit가 더 틀리면 복구를 보장할 수 없습니다.');
        else outcome=t('Each word can still tolerate one new error.','어느 codeword에서 한 bit가 틀리더라도 고칠 수 있습니다.');
      }
      if (notice==='import') msg=t('Copied the faults, spare limits and selected lines from Lab 03.',
        'Lab 03의 fail map과 spare 개수, 선택한 줄을 그대로 불러왔습니다.');
      return controls(select('nr','Spare rows',s.nr,nums(4)),select('nc','Spare columns',s.nc,nums(8)))+
        actions(btn('A','Map A'),btn('B','Map B'),btn('clear',t('Clear map','모두 지우기')),importMap)+
        mode+desc(rule)+
        desc(t('Tap a cell to mark a fault (×). Tap R or C to bypass a line (✓). The last column counts faults left per row.',
          '칸을 누르면 불량(×)을 표시하거나 지울 수 있습니다. R이나 C를 누르면 교체한 줄의 ×가 ✓로 바뀝니다. 맨 오른쪽은 row별로 남은 불량 수입니다.'))+
        '<div class="mr-grid mr-map">'+board+'</div>'+legend+
        '<div class="mr-legend"><span>Row: '+s.rs.length+' / '+s.nr+'</span><span>Column: '+s.cs.length+' / '+s.nc+'</span>'+
        (guard ? mark(pass,status) : '')+'</div>'+
        actions(btn('undo',t('Undo','실행 취소'),off(!history.length)),
          btn('hint',t('Hint','힌트'),off(pass)),btn('solve',t('Solve','해답 보기'),off(!s.fs.length)))+
        (guard ? guardView(el.lang,counts,s.extra)+(msg?info(msg):'') :
          info([mark(pass,status),outcome,msg].filter(Boolean).join('<br>')));
    },(id,value)=>{
      notice='';
      if (id==='reset') {s={...initial};history=[];return;}
      if (id==='undo') {s=history.pop();return;}
      if (id==='hint') {notice=id;return;}
      history.push(s);
      s={...s};
      if (id==='physical'||id==='ecc') {
        s.ecc=id==='ecc';
      } else if (id==='guard') {
        s.extra=!!value;
      } else if (id==='import') {
        s={...originalMaps.get(el.lang)(),ecc:s.ecc,extra:s.extra};
        notice=id;
      } else if (id==='A'||id==='B'||id==='clear') {
        s.fs=faults[id]||[];
        // Comparing A and B is a controlled experiment: keep the chosen lines.
        if (id==='clear') {s.rs=[];s.cs=[];}
      } else if (id==='solve') {
        const {rs,cs}=solve(s);
        s.rs=rs;s.cs=cs;notice=id;
      } else if (id==='nr'||id==='nc') {
        s[id]=value;
        const list=id==='nr'?'rs':'cs';
        s[list]=s[list].slice(0,value);
      } else {
        const list={f:'fs',R:'rs',C:'cs'}[id[0]];
        s[list]=toggle(s[list],Number(id.slice(1)));
      }
    });
  }

  // Each cross in the matrix has exactly one edge in the bipartite graph.
  const trap = [11,12,13,21,24,32,33];
  const onLine = (f,line)=>line==='R'+rowOf(f) || line==='C'+colOf(f);
  function compare(el) {
    let step=1, mode='greedy', inspect='';
    const moves=[];
    const blue='var(--mr-blue)', ink='var(--mr-ink)', rule='var(--mr-rule)';
    const warn='var(--mr-warn)', muted='var(--mr-muted)', paper='var(--mr-paper)';
    const tint='var(--mr-tint)', pale='var(--mr-pale)';
    const orange='var(--mr-orange)';
    const text=(x,y,v,c=ink)=>'<text x="'+x+'" y="'+(y+5)+'" fill="'+c+'">'+v+'</text>';
    mount(el,['Which line must go?','꼭 교체해야 할 줄은?'], t=>{
      const deduce=mode==='deduce';
      const tabs=actions(btn('greedy','Greedy: R1',pressed(mode==='greedy')),
        btn('exact','Exact: R2',pressed(mode==='exact')),
        btn('deduce',t('Deduction','조건으로 풀기'),pressed(deduce)));
      const order=[mode==='exact'?'R2':'R1','C1','C2','C3'];
      const used=deduce?moves:order.slice(0,step);
      const remaining=lines=>trap.filter(f=>!lines.some(line=>onLine(f,line)));
      const misses=remaining(used);
      const active=used[used.length-1];
      const newly=deduce?[]:remaining(used.slice(0,-1)).filter(f=>onLine(f,active));
      const trial=misses.filter(f=>onLine(f,inspect));
      const isRow=inspect.startsWith('R');
      const opposite=trial.map(f=>isRow?'C'+colOf(f):'R'+rowOf(f));
      const highlights=inspect?trial:newly;
      const state=f=>trial.includes(f)?orange:misses.includes(f)?warn:newly.includes(f)?blue:muted;
      const x=c=>17+c*34, y=r=>38+r*34;
      const ry=r=>1+r*54, cy=c=>-5+c*45;
      const node=(xx,yy,name)=>{
        const on=used.includes(name), test=name===inspect, neighbor=opposite.includes(name);
        const shape=name.startsWith('R')?'<circle cx="'+xx+'" cy="'+yy+'" r="18"':
          '<rect x="'+(xx-18)+'" y="'+(yy-18)+'" width="36" height="36" rx="2"';
        return shape+' fill="'+(test?orange:on?blue:paper)+'" stroke="'+
          (test||neighbor?orange:name===active?ink:on?blue:rule)+'" stroke-width="'+(test||neighbor||name===active?3:1.5)+'"/>'+
          text(xx,yy,name,on||test?paper:neighbor?orange:ink);
      };
      const label=k=>inspect===k||opposite.includes(k)?orange:used.includes(k)?blue:ink;
      const matrix=seq(4,c=>text(x(c),38,'C'+c,label('C'+c))).join('')+
        seq(3,r=>text(17,y(r),'R'+r,label('R'+r))+seq(4,c=>{
          const f=r*10+c, on=used.includes('R'+r)||used.includes('C'+c);
          return '<rect x="'+(x(c)-16)+'" y="'+(y(r)-16)+'" width="32" height="32" fill="'+
            (on?tint:pale)+'" stroke="'+(highlights.includes(f)?state(f):rule)+'" stroke-width="'+
            (trial.includes(f)?2.5:1)+'"/>'+
            (trap.includes(f)?text(x(c),y(r),on?'✓':'×',state(f)):'');
        }).join('')).join('');
      const edges=join([...trap].sort((a,b)=>Number(highlights.includes(a))-Number(highlights.includes(b))),(f)=>{
        const crossed=!misses.includes(f), highlight=highlights.includes(f);
        return '<line x1="224" y1="'+ry(rowOf(f))+'" x2="351" y2="'+cy(colOf(f))+'" stroke="'+
          state(f)+'" stroke-width="'+(highlight?4:crossed?1.4:2.5)+'" '+(crossed&&!highlight?'stroke-dasharray="5 4"':'')+'/>';
      });
      const nodes=seq(3,r=>node(224,ry(r),'R'+r)).join('')+seq(4,c=>node(351,cy(c),'C'+c)).join('');
      const scene='<svg class="mr-trace" viewBox="0 0 380 198" aria-hidden="true" text-anchor="middle" font-size="16" font-weight="640">'+matrix+edges+nodes+'</svg>';
      if (deduce) return tabs+deduction(t,scene,moves,misses,inspect,opposite);
      const left=new Set(misses.map(colOf)).size;
      let msg;
      if (!step) msg=t('R1 has three failed cells. R2 and R3 have two each.',
        '불량 cell은 R1에 3개, R2와 R3에 각각 2개씩 있습니다.');
      else if (!misses.length) msg=t('All seven faults are covered.','불량 7곳을 모두 피했습니다.');
      else if (step===4) msg=t('R2C4 still fails. Both spare budgets are exhausted.',
        'Spare를 다 썼는데도 R2C4에 불량이 남았습니다.');
      else msg=t('Distinct columns still needed: '+left+'. Spares left: '+(4-step)+'.',
        '불량이 남은 column은 '+left+'개입니다. 쓸 수 있는 spare column은 '+(4-step)+'개입니다.');
      return tabs+
        '<div class="mr-step">'+btn('prev',t('Back','이전'),off(!step))+
          '<b>'+step+' / 4</b>'+btn('next',t('Next','다음'),off(step===4))+'</div>'+
        scene+
        '<div class="mr-legend"><span class="mr-bad">'+t('Uncovered','남은 불량')+'</span>'+
        '<span style="color:'+blue+'">'+t('Newly covered','방금 교체')+'</span>'+
        '<span style="color:'+muted+'">'+t('Dashed: earlier','점선: 이전에 교체')+'</span></div>'+
        info((step?'<b>'+used.join(' → ')+'</b><br>':'')+msg);
    },id=>{
      if (id==='reset') {
        step=1;
        moves.length=0;
        inspect='';
        if (mode!=='deduce') mode='greedy';
      }
      else if (id==='prev') step--;
      else if (id==='next') step++;
      else if (id==='undo') {moves.pop();inspect='';}
      else if (id==='apply') {moves.push(inspect);inspect='';}
      else if (/^[RC]/.test(id)) inspect=id;
      else {mode=id;inspect='';}
    });
  }

  // Keeping the inspected line would force all its uncovered neighbors.
  // Equality does not prove necessity; this is a local test, not a solver.
  function deduction(t,scene,moves,misses,inspect,opposite) {
    const rows=1-moves.filter(k=>k[0]==='R').length;
    const cols=3-moves.filter(k=>k[0]==='C').length;
    const isRow=inspect.startsWith('R');
    const limit=isRow?cols:rows;
    const need=opposite.length;
    const forced=need>limit;
    const pick=k=>btn(k,moves.includes(k)?'✓':k,pressed(inspect===k)+' '+off(!misses.some(f=>onLine(f,k)))+
      ' aria-label="'+k+(moves.includes(k)?t(' replaced',' 교체 완료'):'')+'"');
    const lineList='<div class="mr-test-lines">'+['R1','R2','R3','C1','C2','C3','C4'].map(pick).join('')+'</div>';
    const counts='<div class="mr-legend"><b>'+t('Spares left','남은 spare')+'</b>'+
      '<span>Row: '+rows+'</span><span>Column: '+cols+'</span>'+
      '<span>'+t('Faults left: ','남은 불량: ')+misses.length+'</span></div>';
    const trace=moves.length?'<b>'+moves.join(' → ')+'</b><br>':'';
    let note;
    if (!misses.length) {
      note=mark(true,t('All seven faults bypassed.','불량 일곱 곳을 모두 피했습니다.'))+' '+
        t('Every move was necessary, though the order can vary.',
          '순서는 달라도 이 네 줄은 반드시 교체해야 합니다.');
    } else if (!inspect) {
      note=t('Choose a line to test. Which other lines would you have to replace if you kept it?',
        '×가 남은 줄을 하나 골라 보세요. 이 줄을 바꾸지 않는다면 대신 어느 줄을 바꿔야 할까요?');
    } else {
      const keys=opposite.join(', ');
      const other=isRow?'column':'row';
      const obj=key=>key+(/[13]$/.test(key)?'을':'를');
      const comparison=need+(forced?' &gt; ':need===limit?' = ':' &lt; ')+limit;
      note=t('Keeping '+inspect+' would require replacing '+keys+'.',
        obj(inspect)+' 그대로 쓰려면 대신 '+obj(keys)+' 교체해야 합니다.')+'<br>'+
        '<b class="'+(forced?'mr-pass':'mr-bad')+'">'+comparison+'</b>&ensp;'+
        (forced?t('Not enough '+other+' spares. You must replace '+inspect+'.',
          'Spare '+other+'만으로는 부족하니 '+obj(inspect)+' 꼭 교체해야 합니다.'):
        t('There are enough '+other+' spares for these faults. We cannot yet conclude that '+inspect+' must go. Try another line.',
          '이 줄의 불량만 따지면 spare가 충분합니다. 아직은 '+obj(inspect)+' 꼭 바꿔야 할지 알 수 없습니다. 다른 줄도 확인해 보세요.'));
    }
    return counts+scene+lineList+
      actions(btn('undo',t('Undo','한 수 취소'),off(!moves.length)),
        btn('apply',inspect?t('Replace '+inspect,inspect+' 교체'):t('Replace','교체'),off(!forced)))+
      info(trace+note);
  }

  const labs={1:manufacture,2:traceWord,3:puzzle,4:compare};
  document.querySelectorAll('.mr-lab[data-mr]').forEach(el=>labs[el.dataset.mr]?.(el));
})();
