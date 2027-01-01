/* Closed chain and single-contact energies in units of t0. */
(function (root) {
  'use strict';
  const seq = (n, fn) => Array.from({length:n}, (_, i) => fn(i));
  const line = (points, color, label, dash = false) => ({points, color, label, dash});
  const vertical = (x,y0,y1) => line([[x,y0],[x,y1]],'muted','',true);
  const fixed = (v,n=3) => (Math.abs(v)<.5*10**(-n)?0:v).toFixed(n);
  const level = (N,n) => 2-2*Math.cos(n*Math.PI/(N+1));
  const psi = (N,n,j) => Math.sqrt(2/(N+1))*Math.sin(Math.PI*n*j/(N+1));
  function ldos(j,eta,E) {
    return seq(9,i=>psi(9,i+1,j)**2*eta/(Math.PI*((E-level(9,i+1))**2+eta**2))).reduce((s,v)=>s+v,0);
  }
  function contact(r,E) {
    const shift=r*r*(E-2)/2, gamma=r*r*Math.sqrt(E*(4-E));
    const rho=gamma/(2*Math.PI*((E-1.25-shift)**2+(gamma/2)**2));
    return {shift,gamma,rho};
  }
  function windowCurrent(data,left,right,thermal) {
    const f=(E,offset)=>1/(1+Math.exp((E-data.center-offset)/thermal));
    let sum=0;
    const points=data.quadrature.map(([E,T,w])=>{
      const l=f(E,left), r=f(E,right), density=data.scale*T*(l-r);
      sum+=density*w;
      return [E,T,l,r,density];
    });
    return {points,current:sum};
  }
  if(typeof module!=='undefined') module.exports={level,psi,ldos,contact,windowCurrent};
  if(!root.ArticleLabs) return;
  function lesson(id,specs,presets,metrics,display,needsData=false) {
    root.ArticleLabs.register('negf-'+id,async ctx=>{
      const data=needsData?await ctx.fetchJSON('/assets/code/negf-window.json'):null;
      const fields=specs.map(([en,ko,min,max,step,value])=>
        ctx.control(en,ko,Array.isArray(min)?{type:'select',value:String(max),options:min.map(x=>({value:String(x)}))}:{min,max,step,value}));
      const outputs=metrics.map(([a,b=a])=>ctx.metric(a,b));
      const read=()=>fields.map(e=>Number(e.value));
      function draw(){
        const {plots,values,note}=display(ctx.text,read(),data);
        outputs.forEach((o,i)=>{o.textContent=values[i]});
        ctx.view.replaceChildren(...plots.map(s=>ctx.plot(s)),ctx.el('p',{class:'negf-reading'},note));
      }
      function write(a){
        if(!Array.isArray(a)||a.length!==fields.length||!a.every((x,i)=>{
          const [,,lo,hi,step]=specs[i];
          return Array.isArray(lo)?lo.includes(x):Number.isFinite(x)&&x>=lo&&x<=hi&&Math.abs((x-lo)/step-Math.round((x-lo)/step))<1e-6;
        }))return false;
        fields.forEach((e,i)=>{e.value=String(a[i])});
        draw();
        return true;
      }
      for(const [en,ko,v] of presets)ctx.button(en,ko,()=>write(typeof v==='function'?v(...read()):v));
      ctx.stateLink('negf-'+id,{read:()=>({inputs:read()}),write:s=>write(s?.inputs)});
      ctx.onChange(draw);
    });
  }

  lesson('chain', [
    ['Sites N','Site 수 N',5,17,1,9],['Mode n','Mode n',1,5,1,2]
  ],[['One lobe','가장 낮은 에너지',[9,1]],['Node at the center','중앙에 node가 있는 경우',[9,2]],['Longer chain','더 긴 chain',[17,2]]],
  [['Eₙ / t₀'],['Eₙ₊₁ − Eₙ (t₀)'],['Σ |ψₙ|²']],(t,[N,n])=>{
    const sites=seq(N+2,j=>[j,psi(N,n,j)]), E=level(N,n);
    const walls=[vertical(0,-.6,.6),vertical(N+1,-.6,.6)];
    const lattice=seq(N,i=>({x:i+1,y:level(N,i+1),color:i+1===n?'red':'blue'}));
    const gap=n<N?fixed(level(N,n+1)-E):t('Last mode','마지막 mode');
    return {values:[fixed(E),gap,fixed(sites.reduce((s,[,y])=>s+y*y,0))],plots:[
      {x:[0,18],y:[-.6,.6],xTicks:[0,3,6,9,12,15,18],yTicks:[-.5,0,.5],xLabel:'Site j',yLabel:'ψₙ(j)',
        series:[...walls,line([[0,0],[18,0]],'muted'),line(sites,'blue')],markers:sites.slice(1,-1).map(([x,y])=>({x,y,color:y<0?'gold':'blue'}))},
      {x:[0,18],y:[0,4],xTicks:[0,3,6,9,12,15,18],xLabel:t('Mode index','Mode 번호'),yLabel:'E / t₀',
        series:[line([[0,E],[n,E]],'red',t('Selected level','선택한 energy level'),true),vertical(n,0,E)],markers:lattice}
    ],note:t(`The walls are at 0 and ${N+1}. Mode ${n} has ${n-1} interior nodes in its sine envelope; a node can fall between sites. At fixed n, adding sites lengthens the wave and lowers its energy.`,
    `두 벽은 0과 ${N+1}에 있습니다. 이 점들을 잇는 사인 곡선은 벽 사이에서 ${n-1}번 0을 지납니다. Node가 두 site 사이에 올 수도 있습니다. n을 고정하고 site를 더 늘리면 파장이 길어지면서 에너지가 낮아집니다.`)};
  });

  lesson('ldos',[
    ['Probe site j','관찰할 site j',1,9,1,5],['Probe E / t₀','에너지 E / t₀',0,4,.001,.382],['η / t₀', 'η / t₀',.02,.16,.01,.04]
  ],[['E₂ at center','E₂ 부근, 중앙',[5,.382,.04]],['E₂ off center','E₂ 부근, 옆 site',[4,.382,.04]],['E₃ at center','E₃ 부근, 중앙',[5,.824,.04]]],
  [['LDOS × t₀'],['Nearest mode','가장 가까운 mode'],['|ψₙ(j)|²']],(t,[j,E,eta])=>{
    const n=seq(9,i=>i+1).reduce((a,b)=>Math.abs(level(9,a)-E)<Math.abs(level(9,b)-E)?a:b);
    const weight=psi(9,n,j)**2, val=ldos(j,eta,E);
    return {values:[fixed(val,4),'n = '+n,fixed(weight)],plots:[
      {x:[0,4],y:[0,3.5],yTicks:[0,1,2,3],yLabel:'LDOS × t₀',xLabel:'E / t₀',
        series:[line(seq(1001,i=>[i/250,ldos(j,eta,i/250)]),'blue','j = '+j),vertical(E,0,3.5)],markers:[{x:E,y:val,color:'red'}]},
      {x:[0,10],y:[0,.21],xTicks:[1,3,5,7,9],yTicks:[0,.1,.2],yLabel:'|ψₙ(j)|²   (n = '+n+')',xLabel:'Site j',
        bars:seq(9,i=>({x:i+1,y:psi(9,n,i+1)**2,width:.55,color:i+1===j?'red':'blue'})),series:[vertical(j,0,.21)]}
    ],note:weight<1e-12?t(`Mode ${n} has a node at site ${j}. Its contribution is zero even at resonance. The remaining signal comes from other levels.`,`Mode ${n}의 node가 site ${j}에 있어서 이 mode는 LDOS에 기여하지 않습니다. 이 부근에 남은 값은 다른 peak의 꼬리에서 옵니다.`):
      t(`Mode ${n} has weight ${fixed(weight)} here. Increasing η spreads the same weight over a wider energy interval. The closed chain has no escape channel.`,`이 위치에서 mode ${n}의 확률은 ${fixed(weight)}입니다. η를 키우면 같은 면적이 더 넓은 에너지 구간에 퍼집니다. 닫힌 chain에서 electron이 빠져나가는 것은 아닙니다.`)};
  });

  lesson('contact', [['Contact |τ| / t₀','접촉 세기 |τ| / t₀',.3,.8,.01,.4]],
    [['Weak coupling','약한 coupling',[.3]],['Stronger coupling','강한 coupling',[.8]]],
    [['Re Σ(ε₀) / t₀'],['Γ(ε₀) / t₀'],['LDOS peak E / t₀','LDOS 최대점 E / t₀']],(t,[r])=>{
      const grid=seq(1001,i=>[i/250,contact(r,i/250)]), at=contact(r,1.25);
      const peak=grid.reduce((a,b)=>a[1].rho>b[1].rho?a:b);
      const curve=k=>grid.map(([x,v])=>[x,v[k]]);
      return {values:[fixed(at.shift),fixed(at.gamma),fixed(peak[0])],plots:[
        {x:[0,4],y:[-.7,1.4],yTicks:[-.5,0,.5,1],xLabel:'E / t₀',yLabel:'Σ, Γ  (t₀)',series:[vertical(1.25,-.7,1.4),line(curve('shift'),'blue','Re Σ'),line(curve('gamma'),'gold','Γ')]},
        {x:[0,4],y:[0,4.1],yTicks:[0,1,2,3,4],xLabel:'E / t₀',yLabel:'LDOS × t₀',
          series:[vertical(1.25,0,4.1),line(curve('rho'),'blue',t('Coupled orbital','Lead를 연결한 orbital'))],markers:[{x:peak[0],y:peak[1].rho,color:'red'}]}
      ],note:t(`The dashed line marks ε₀ = 1.25 t₀. The maximum is near ${fixed(peak[0])} t₀. Here stronger coupling shifts the peak down in energy. Γ at ε₀ is not generally the measured peak width.`,`점선은 lead를 연결하기 전의 에너지 1.25 t₀입니다. 지금 LDOS는 약 ${fixed(peak[0])} t₀에서 가장 큽니다. 이 예에서는 coupling을 키우면 peak가 넓어지고 에너지가 낮은 쪽으로 이동합니다. ε₀에서 구한 Γ가 항상 실제 peak의 폭과 같지는 않습니다.`)};
    });

  lesson('window',[
    ['μL − E₃ (meV)','μL − E₃ (meV)',-60,60,1,60],
    ['μR − E₃ (meV)','μR − E₃ (meV)',-60,60,1,-60],
    ['kBT (meV)','kBT (meV)',1,8,.5,5]
  ],[['Equal reservoirs','같은 chemical potential',(_l,_r,k)=>[0,0,k]],
    ['Example A','예제 A',[60,-60,5]],['Exchange contacts','두 contact 교환',(l,r,k)=>[r,l,k]],
    ['Below peak 3','세 번째 peak 아래',[-15,-60,5]]],
  [['μL (meV)'],['μR (meV)'],['I (nA)']], (t,[l,r,k],data)=>{
    const result=windowCurrent(data,l,r,k);
    const grid=result.points.filter(row=>row[0]<=280);
    const curve=key=>grid.map(row=>[row[0],row[key]]);
    const shared={x:[0,280],xTicks:[0,70,140,210,280],xLabel:'E (meV)',
      bands:[{x0:data.center+Math.min(l,r),x1:data.center+Math.max(l,r),color:'gold'}]};
    const note=l===r?t('Both contacts populate the same states equally. The transmission peaks remain, but the current vanishes at every energy.','두 contact에서 들어오는 occupation이 같습니다. Transmission peak는 그대로지만 모든 에너지에서 전류가 0입니다.'):
      t(`Electrons flow ${l>r?'to the right':'to the left'}. At E₃, fL − fR = ${fixed(1/(1+Math.exp(-l/k))-1/(1+Math.exp(-r/k)))}. The shaded interval lies between the two chemical potentials. At finite temperature, its edges are not sharp cutoffs.`,
        `전자는 ${l>r?'왼쪽에서 오른쪽':'오른쪽에서 왼쪽'}으로 흐릅니다. E₃에서 fL − fR는 ${fixed(1/(1+Math.exp(-l/k))-1/(1+Math.exp(-r/k)))}입니다. 음영은 두 chemical potential 사이입니다. 온도가 0보다 높으면 이 구간 밖에서도 전류가 흐를 수 있습니다.`);
    return {values:[fixed(data.center+l),fixed(data.center+r),fixed(result.current,4)],note,plots:[
      {...shared,y:[0,1.04],yTicks:[0,.5,1],yLabel:'T(E)',series:[line(curve(1),'blue')]},
      {...shared,y:[0,1.04],yTicks:[0,.5,1],yLabel:'Occupation',series:[line(curve(2),'blue','fL'),line(curve(3),'red','fR',true)]},
      {...shared,y:[-80,80],yTicks:[-80,-40,0,40,80],yLabel:'dI/dE (nA/meV)',series:[line([[0,0],[280,0]],'muted'),line(curve(4),'red',t('Current per meV','1 meV당 전류'))]}
    ]};
  },true);

  lesson('mesh',[['Uniform samples','균일한 grid의 점 개수',[100,200,400,800,1600],100]],
    [['100 → 200','200개로 비교',[200]],['Fine grid','1,600개로 비교',[1600]]],
    [['I (nA)'],['Error (%)','기준값 대비 오차 (%)'],['Bond spread','Bond 간 상대 편차']],(t,[n],data)=>{
      const row=data.cases.find(r=>r.count===n);
      const ref=windowCurrent(data,60,-60,5).points.filter(([E])=>Math.abs(E-data.center)<8)
        .map(p=>[p[0]-data.center,p[4]]);
      const err=100*(row.current/data.reference-1);
      const samples=row.points.filter(([x])=>Math.abs(x)<=5);
      return {values:[fixed(row.current,4),fixed(err,5),row.spread.toExponential(1)],plots:[
        {x:[-8,8],xTicks:[-8,-4,0,4,8],y:[0,80],xLabel:'E − E₃ (meV)',yLabel:'dI/dE (nA/meV)',
          series:[line(ref,'blue',t('Resolved peak','기준 곡선')),line(row.points,'red',t('Uniform grid','균일한 grid'),true)],
          markers:samples.map(([x,y])=>({x,y,color:'red'}))},
        {x:[0,6],xTicks:[1,2,3,4,5],y:[240,340],yTicks:[240,260,280,300,320,340],
          xLabel:t('Refinement step: 1 = 100 points, then double','첫 단계는 100개, 이후 단계마다 두 배'),yLabel:'I (nA)',
          series:[line([[0,data.reference],[6,data.reference]],'blue','263.0914 nA',true),line(data.cases.map((s,i)=>[i+1,s.current]),'muted')],
          markers:data.cases.map((s,i)=>({x:i+1,y:s.current,color:s.count===n?'red':'muted'}))}
      ],note:t(`At ${n} points, adjacent energies differ by ${fixed((data.center+150)/(n-1))} meV. The 99 bonds agree, but the integral ${Math.abs(err)<.001?'is now within 0.001% of the reference':(err>0?'overshoots':'undershoots')+' by '+fixed(Math.abs(err))+'%'}. Only the top plot is zoomed. The current uses the entire integration interval.`,
      `점이 ${n}개일 때 에너지 간격은 ${fixed((data.center+150)/(n-1))} meV입니다. 99개 bond에서 전류는 사실상 같습니다. ${Math.abs(err)<.001?'적분값도 기준값과 0.001% 이내로 일치합니다.':'하지만 적분값은 기준값보다 '+fixed(Math.abs(err))+'% '+(err>0?'큽니다.':'작습니다.')} 위 그림은 세 번째 peak 부근만 확대한 것이고 전류는 전체 구간에서 구했습니다.`)};
    },true);
})(typeof window!=='undefined'?window:globalThis);
