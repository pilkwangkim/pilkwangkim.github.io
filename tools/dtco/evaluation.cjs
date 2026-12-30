'use strict';

module.exports = ({svg,plot,difference,line,arrow,rect,circle,path,text,curve,poly,logic,palette}) => {
  const {blue,orange,red,violet,ink,muted,grid,paper}=palette;
  const paleBlue='#e1edf8', paleOrange='#ffead3', paleRed='#fbe5ec';
  const label=(x,y,t,c=ink)=>text(x,y,t,18,c,'middle',600);
  const gate=(x,y,l,c=blue,inv=false)=>{
    const d=Math.sign(l), h=Math.abs(l)*.48, a=x+l;
    return path('M'+x+' '+(y-h)+' L'+a+' '+y+' L'+x+' '+(y+h)+' Z',c,2.5,c===blue?paleBlue:paleOrange)+(inv?circle(a+5*d,y,5,paper,c,2.5):'');
  };
  const dot=(x,y,c=ink)=>circle(x,y,4,c);
  const term=(x,y,t)=>rect(x,y-20,62,40,paper,ink,4)+label(x+31,y+6,t);
  const guide=(x0,y0,x1,y1,c=muted,name='')=>({name,points:[[x0,y0],[x1,y1]],color:c,width:2,dash:'6 4'});

  // 18 • independent cuts through the very same two piecewise-linear curves.
  const f=[1,1.5,2,2.5,3], pw=[[4,7,12,19,28],[6,8,11,15,21]];
  const interp=(x,xs,ys)=>{
    const i=xs.findIndex(v=>v>=x);
    return i===0?ys[0]:ys[i-1]+(ys[i]-ys[i-1])*(x-xs[i-1])/(xs[i]-xs[i-1]);
  };
  function pfChart(budget,freq){
    const s=pw.map((p,i)=>({name:i?'B':'A',color:i?orange:blue,points:f.map((v,j)=>[v,p[j]]),dots:true}));
    const d=[];
    if(budget!=null){
      s.push(guide(1,budget,3,budget,red,'Power limit'));
      pw.forEach(p=>{const x=interp(budget,p,f);s.push(guide(x,0,x,budget,red)); d.push({x,y:budget,color:red});});
    }
    if(freq!=null){
      s.push(guide(freq,0,freq,30,violet,'Frequency target'));
      pw.forEach(p=>{const y=interp(freq,f,p);s.push(guide(1,y,freq,y,violet));d.push({x:freq,y,color:violet});});
    }
    if(!d.length)d.push({x:1.75,y:9.5,color:red,r:7});
    // Hollow rings mark feasible samples even when the red interpolation dot coincides.
    if(budget!=null)pw.forEach((p,i)=>{
      const j=p.filter(w=>w<=budget).length-1;
      d.push({x:f[j],y:p[j],color:i?orange:blue,r:9,ring:true});
    });
    return plot({x:[1,3],y:[0,30],xticks:f,xlabel:'Clock frequency (GHz)',ylabel:'Power (mW)',series:s,dots:d,height:390});
  }
  function layoutComparison(){
    const route=(y,idx)=>{
      const c=idx===0?blue:orange;
      const title=['A  ·  baseline','B  ·  same layout','B  ·  re-optimized'][idx];
      const w=4; // A and B use the same wire width, including the rerouted case.
      let g=text(20,y-36,title,18,c,'start',600)+term(20,y,'SRC')+term(477,y,'DST');
      const via=(x,z)=>rect(x-5,z-5,10,10,paper,c,1,2.5);
      if(idx<2)g+=poly([[82,y],[124,y],[124,y-17],[250,y-17]],c,w)
          +gate(250,y-17,47,c)+poly([[297,y-17],[428,y-17],[428,y],[477,y]],c,w)
          +via(124,y)+via(124,y-17)+via(428,y-17)+via(428,y)
          +text(272,y+27,'buffer',18,c);
      else g+=line(82,y,477,y,c,w)+rect(249,y-24,50,49,'none',grid,3,2)+text(274,y+48,'free site',18,muted);
      return g;
    };
    return svg(344,route(60,0)+line(18,103,542,103,grid)+route(162,1)+line(18,205,542,205,grid)+route(265,2));
  }
  const comparison={
    diagrams:[
      {alt:['Power curves for A and B crossing between the second and third samples.','A와 B의 power 곡선이 두 번째와 세 번째 점 사이에서 교차합니다.'],
       caption:['A uses less power below 1.75 GHz. Above the red crossing, the same clock frequency costs less power on B.','1.75 GHz 미만에서는 A가, 빨간 점을 지나면 B가 같은 clock frequency에서 전력을 덜 씁니다.'],draw:()=>pfChart()},
      {alt:['Two matching routes with a buffer, followed by a direct route with the buffer removed.','위 두 배선에는 같은 위치에 buffer가 있고 맨 아래 배선은 buffer 없이 바로 연결됩니다.'],
       caption:['The first comparison keeps the vias and buffer in place. The last route illustrates another design choice, subject to a fresh timing check.','위 두 경우는 via와 buffer 위치가 같습니다. 맨 아래처럼 buffer를 빼고 다시 배선하면 timing도 새로 확인해야 합니다.'],draw:layoutComparison}
    ],
    title:['Which curve wins at your operating point?','어느 조건에서 A와 B의 순위가 바뀔까요?'],
    lead:['Compare 7 mW with 15 mW on the upper chart. The lower chart fixes speed instead.','위에서는 7 mW와 15 mW일 때를 비교해 보세요. 아래에서는 속도를 고정하고 전력을 비교합니다.'],
    controls:[['p','Power limit','Power 한도',6,21,.5,15,'mW'],['f','Frequency target','목표 frequency',1,3,.05,2.5,'GHz']],
    render:(v,ko)=>{
      const [a,b]=pw.map(p=>interp(v.p,p,f)),[c,d]=pw.map(p=>interp(v.f,f,p));
      return {charts:[pfChart(v.p),pfChart(null,v.f)],
        readout:'A / B : '+a.toFixed(3)+' / '+b.toFixed(3)+' GHz  ·  '+c.toFixed(2)+' / '+d.toFixed(2)+' mW',
        note:(ko?'A 대비 B의 속도 증가율 ':'Frequency gain of B over A: ')+(100*(b/a-1)).toFixed(1)+(ko?'% · 전력 절감률 ':'% · power saving: ')+(100*(1-d/c)).toFixed(1)+'%.'};
    }
  };

  // 19 • two paths with a shared net, then a discrete constrained selection.
  function branches(){
    return svg(282,
      line(22,139,50,139)+gate(50,139,60)+label(80,196,'driver',blue)
      +poly([[110,139],[166,139],[166,64],[254,64]],ink,2.5)
      +poly([[166,139],[166,215],[262,215]],ink,2.5)+dot(166,139)
      +gate(254,64,70)+label(289,71,'u',blue)
      +line(324,64,466,64)+term(466,64,'D₁')
      +line(203,64,203,91)+dot(203,64)+line(188,91,218,91)+line(188,99,218,99)
      +line(203,99,203,120)+line(190,120,216,120)+line(195,126,211,126)+line(200,132,206,132)
      +text(233,127,'larger input load',18,blue,'start')
      +rect(246,176,89,78,'none',grid,8,2)+gate(262,215,53,orange)
      +line(315,215,466,215)+term(466,215,'D₂')
      +text(290,166,'optional buffer',18,orange)+label(282,222,'b',orange)
      +text(116,111,'shared',18,muted));
  }
  const d1=u=>40+60/u, d2=(u,b)=>68+8*u-b*(7+3*u);
  const designs=Array.from({length:8},(_,i)=>{
    const u=1+Math.floor(i/2),b=i%2;
    return {u,b,area:u+b,p:4+1.5*u+2*b,d:Math.max(d1(u),d2(u,b))};
  });
  const sensitivity={
    diagrams:[
      {alt:['A shared driver drives a resizable gate and a branch with an optional buffer.','한 driver가 크기를 바꿀 수 있는 gate와 buffer를 넣을 수 있는 다른 갈래를 함께 구동합니다.'],
       caption:['The upstream driver charges the input of the resized gate. Both paths wait for that shared net.','gate를 키우면 앞단 driver가 충전할 input capacitance도 커집니다. 이 구간의 delay는 두 path에 모두 반영됩니다.'],draw:branches},
      {alt:['The unbuffered delays cross at size 1.5. At size 2 the buffered second path takes 71 ps versus 70 ps for the first.','Buffer가 없으면 크기 1.5에서 두 경로의 delay가 같습니다. 크기 2에서 buffer를 넣으면 두 번째 경로는 71 ps, 첫 번째 경로는 70 ps가 걸립니다.'],
       caption:['At each integer size, compare D₁ with D₂ for the chosen circuit. The longer path sets the block delay. At size 2, even with a buffer, D₂ still takes 1 ps longer than D₁.','각 정수 크기에서 buffer 유무에 따라 D₂를 고른 뒤 D₁과 비교합니다. 둘 중 더 큰 값이 block delay입니다. 크기가 2일 때는 buffer를 넣어도 D₂가 D₁보다 1 ps 더 깁니다.'],
       draw:()=>{const chart=plot({x:[1,4],y:[50,105],xticks:[1,2,3,4],xlabel:'Size u',ylabel:'Path delay (ps)',series:[
          {name:'D₁',color:blue,points:curve(1,4,d1)},
          {name:'D₂  ·  no buffer',color:red,points:curve(1,4,u=>d2(u,0))},
          {name:'D₂  ·  buffered',color:orange,dash:'7 4',points:curve(1,4,u=>d2(u,1))}],
          dots:[1,2,3,4].flatMap(x=>[d1(x),d2(x,0),d2(x,1)].map((y,i)=>({x,y,color:[blue,red,orange][i],r:i===2?9:5,ring:i===2})))});
          return svg(400,chart+line(16,346,544,346,grid)+label(70,379,'u = 2')+
            label(214,379,'D₁: '+d1(2)+' ps',blue)+label(420,379,'D₂ buffered: '+d2(2,1)+' ps',orange));
       }}
    ],
    title:['Which sizes fit?','어떤 조합이 조건을 만족할까요?'],
    lead:['Gray points exceed the site limit. The orange staircase marks the best delay at each available power. Move the red power cap.','회색 점은 필요한 site 수가 너무 많습니다. 주황색 계단은 각 전력 한도에서 가능한 최단 delay입니다. 전력 한도를 바꾸면서 빨간 점이 어디로 움직이는지 확인해 보세요.'],
    controls:[['a','Available sites','사용 가능한 site 수',1,5,1,3],['p','Power limit','Power 한도',5.5,12,.5,8,'mW']],
    render:(v,ko)=>{
      const fits=designs.filter(q=>q.area<=v.a).sort((a,b)=>a.p-b.p);
      const front=fits.filter((q,i)=>fits.slice(0,i).every(o=>o.d>q.d));
      const best=front.filter(q=>q.p<=v.p).pop(),steps=[];
      front.forEach((q,i)=>steps.push([q.p,q.d],[front[i+1]?.p??12.5,q.d]));
      const dots=designs.map(q=>({x:q.p,y:q.d,color:q.area>v.a?'#bbc6ce':front.includes(q)?orange:blue,r:6}));
      dots.push({x:best.p,y:best.d,r:8,color:red});
      return {charts:[plot({x:[5,12.5],y:[65,105],xlabel:'Power (mW)',ylabel:'Block delay (ps)',series:[
        {name:'Best at budget',points:steps,color:orange},guide(v.p,65,v.p,105,red,'Power limit'),guide(5,80,12.5,80,violet,'80 ps target')],dots})],
        readout:'u = '+best.u+'  ·  b = '+best.b+'  ·  '+best.p+' mW  ·  '+best.d+' ps',
        note:best.d<=80?(ko?'빨간 점은 80 ps 목표도 만족합니다.':'The red point meets the 80 ps target.'):(ko?'빨간 점이 가장 빠르지만 80 ps 목표를 만족하지 못합니다.':'Even the fastest affordable point in red misses 80 ps.')};
    }
  };

  // 20 • explicit capacitor ownership and the discrete gate-size crossover.
  function capacitor(x,y,t,c){
    return dot(x,y,c)+line(x,y,x,y+47,c)+line(x-14,y+47,x+14,y+47,c,3)
      +line(x-14,y+55,x+14,y+55,c,3)+line(x,y+55,x,y+90,c)
      +line(x-13,y+90,x+13,y+90,c)+line(x-8,y+96,x+8,y+96,c)+line(x-3,y+102,x+3,y+102,c)
      +label(x,y+132,t,c);
  }
  function chain(){
    return svg(276,
      rect(135,46,146,211,'#f3f8fc',grid,7)
      +label(208,31,'π wire',orange)+label(48,59,'X1',blue)+label(391,59,'Xs',blue)
      +line(12,102,25,102)+gate(25,102,45,blue,true)+line(80,102,188,102)
      +rect(188,93,38,18,paper,orange)+label(207,79,'Rᴡ',orange)
      +line(226,102,365,102)+gate(365,102,45,blue,true)+line(420,102,525,102)
      +capacitor(103,102,'Cp',blue)+capacitor(158,102,'1',orange)
      +capacitor(258,102,'1',orange)+capacitor(322,102,'2s',blue)
      +capacitor(449,102,'sCp',blue)+capacitor(516,102,'CL',violet));
  }
  const delay=(s,cl,rw)=>Math.LN2*(4*(3+2*s)+rw*(2*s+1)+4*(1+cl/s));
  const diff=(cl,rw)=>delay(3,cl,rw)-delay(2,cl,rw);
  function sizeCross(rw=.6,load=null){
    const s=[{name:'1 kΩ',color:blue,points:curve(4,20,x=>diff(x,1))},
      {name:+rw.toFixed(2)+' kΩ',color:orange,points:curve(4,20,x=>diff(x,rw)),dash:'8 4'},
      guide(4,0,20,0,muted,'Tie')];
    const d=load===null?[{x:15,y:0,color:blue},{x:13.8,y:0,color:orange}]:
      [{x:load,y:diff(load,1),color:blue},{x:load,y:diff(load,rw),color:orange,r:9,ring:true}];
    if(load!==null)s.push(guide(load,-4,load,6,red,'Selected load'));
    return plot({x:[4,20],y:[-4,6],xticks:[4,8,12,16,20],yticks:[-4,-2,0,2,4,6],xlabel:'Final load (fF)',ylabel:'Delay of X3 minus delay of X2 (ps)',series:s,dots:d});
  }
  const capstone={
    diagrams:[
      {alt:['Two inverters, with two 1 fF shunt capacitors on a wire and separate gate and load capacitors.','두 inverter 사이 배선 양 끝에 각각 1 fF가 있고 gate와 최종 load의 capacitor는 따로 표시했습니다.'],
       caption:['Capacitances in fF. The first gate charges four capacitors, but only the far two on that net charge through the wire resistance.','capacitance 단위는 fF입니다. 첫 gate가 충전하는 capacitor 네 개 중 배선 저항을 거쳐 충전되는 건 오른쪽 두 개입니다.'],draw:chain},
      {alt:['The X3 minus X2 delay crosses zero at 15 fF for 1 kΩ and 13.8 fF for 0.6 kΩ.','X3와 X2의 delay 차이가 0이 되는 load는 1 kΩ에서 15 fF, 0.6 kΩ에서 13.8 fF입니다.'],
       caption:['Below zero, X3 wins. Between the dots, changing the wire changes which cell is faster.','0 아래에서는 X3가 더 빠릅니다. 두 점 사이에서는 배선 저항에 따라 더 빠른 cell이 달라집니다.'],draw:()=>sizeCross()}
    ],
    title:['What should drive the last load?','마지막 gate의 크기는 얼마가 좋을까요?'],
    lead:['Compare the four sizes with the original 1 kΩ wire and the selected wire. In the X3 − X2 plots, a negative value means X3 is faster than X2.','배선 저항이 1 kΩ일 때와 직접 선택한 값일 때, 네 가지 크기에서 delay가 어떻게 달라지는지 비교해 보세요. X3 − X2가 음수이면 X3가 X2보다 빠릅니다.'],
    controls:[['c','Final load','최종 load',4,20,.1,14,'fF'],['r','Wire resistance','배선 저항',.2,1.4,.05,.6,'kΩ']],
    render:(v,ko)=>{
      const points=r=>[1,2,3,4].map(x=>[x,delay(x,v.c,r)]);
      const best=points(v.r).sort((a,b)=>a[1]-b[1])[0],delta=diff(v.c,v.r);
      const ties=points(v.r).filter(([,y])=>Math.abs(y-best[1])<1e-9);
      const ref=diff(v.c,1),shift=delta-ref;
      const compare=difference({label:'Delay: X3 − X2',value:Math.abs(delta)<1e-9?0:delta,
        reference:Math.abs(ref)<1e-9?0:ref,unit:'ps',span:6,digits:3,
        negative:'X3 faster',positive:'X2 faster'});
      const change=Math.abs(shift)<1e-9?(ko?'기준 배선과 같은 저항입니다.':'The wire resistance matches the reference.'):
        (ko?'1 kΩ일 때보다 X3 − X2가 '+Math.abs(shift).toFixed(3)+' ps '+(shift<0?'줄었습니다.':'늘었습니다.'):
          'Compared with 1 kΩ, X3 − X2 '+(shift<0?'decreases':'increases')+' by '+Math.abs(shift).toFixed(3)+' ps.');
      const cross=+(12+3*v.r).toFixed(2);
      return {charts:[plot({x:[1,4],y:[20,80],xticks:[1,2,3,4],xlabel:'Receiver size s',ylabel:'Path delay (ps)',series:[
        {name:'Original',points:points(1),dots:true,color:blue},{name:'Selected wire',points:points(v.r),dots:true,color:orange,dash:'7 4'}],
        dots:ties.map(([x,y])=>({x,y,color:red,r:7}))}),sizeCross(v.r,v.c),compare],
        readout:ties.map(([x])=>'X'+x).join(' = ')+' : '+best[1].toFixed(3)+' ps  ·  X3 − X2 : '+(Math.abs(delta)<1e-9?0:delta).toFixed(3)+' ps',
        note:change+(ko?' Load가 '+cross+' fF이면 X2와 X3의 delay가 같고, 이보다 크면 X3가 X2보다 빠릅니다.':
          ' X2 and X3 tie at '+cross+' fF. Above that load X3 is faster than X2.')};
    }
  };

  // 21 • exactly the same 32 gate delays regrouped into four illustrative dies.
  function dies(){
    const data=[-2,1,2,-1];
    let g='';
    [false,true].forEach((same,k)=>{
      const y=29+k*185;
      g+=text(20,y,same?'Grouped by offset':'Mixed offsets',19,ink,'start',600)+label(489,y,'Path (ps)');
      for(let row=0;row<4;row++){
        let sum=0;
        const z=y+11+row*34;
        g+=text(18,z+21,'D'+(row+1),17,muted,'start');
        for(let i=0;i<8;i++){
          const t=data[same?row:(i+row)%4];sum+=12.5+t;
          const x=54+i*47;
          g+=rect(x,z,43,29,t<0?paleBlue:paleRed,'none',3)
            +text(x+21,z+21,(t>0?'+':'')+t,18,t<0?blue:red);
        }
        g+=label(488,z+21,sum);
      }
    });
    return svg(369,g);
  }
  const sd=rho=>Math.sqrt(32*(1+7*rho));
  const density=(x,rho)=>Math.exp(-.5*((x-100)/sd(rho))**2)/(Math.sqrt(2*Math.PI)*sd(rho));
  const cdf=(t,rho)=>{
    const z=(t-100)/sd(rho),x=Math.abs(z),u=1/(1+.2316419*x);
    const tail=Math.exp(-.5*x*x)/Math.sqrt(2*Math.PI)*u*(.31938153+u*(-.356563782+u*(1.781477937+u*(-1.821255978+u*1.330274429))));
    return z>=0?1-tail:tail;
  };
  const bell=(r,t)=>plot({x:[50,150],y:[0,.08],xlabel:'Path delay (ps)',ylabel:'Probability density (1/ps)',series:[
    {name:'ρ = 0',points:curve(50,150,x=>density(x,0)),color:blue},
    {name:'ρ = '+r.toFixed(2),points:curve(50,150,x=>density(x,r)),color:orange,dash:'7 4'},
    guide(t,0,t,.08,red,'Deadline')],dots:[{x:t,y:density(t,r),color:orange}]});
  const variation={
    diagrams:[
      {alt:['The same 32 individual gate offsets grouped in two different ways produce different path delays.','같은 gate offset 32개를 두 방식으로 나누자 path delay가 달라집니다.'],
       caption:['One die per row. Add each offset (ps) to 12.5 ps. The very same values can cancel within every path or accumulate on a few dies.','한 행이 die 하나입니다. 12.5 ps에 각 칸의 값(ps)을 더합니다. 값은 같아도 배치에 따라 오차가 서로 상쇄되거나 한 die에 누적됩니다.'],draw:dies},
      {alt:['Two bell curves centered at 100 ps have different areas beyond a 110 ps deadline.','중심이 100 ps인 두 분포에서 110 ps를 넘는 면적이 다릅니다.'],
       caption:['The area to the right of the red deadline is the probability of missing it. Positive correlation broadens the distribution.','빨간 선 오른쪽 면적이 deadline을 넘길 확률입니다. 양의 상관관계가 클수록 분포가 넓어집니다.'],draw:()=>bell(.5,110)}
    ],
    title:['How much of the spread is shared?','같은 die 안에서 gate delay가 얼마나 비슷하게 변할까요?'],
    lead:['Move the correlation while holding the spread of one gate fixed. Try a deadline on either side of 100 ps.','gate 하나의 표준편차는 그대로 두고 correlation을 바꿔 보세요. deadline을 100 ps 전후로 바꾸면 결과가 어떻게 달라질까요?'],
    controls:[['r','Correlation ρ','Correlation ρ',0,1,.05,.5],['t','Deadline','Deadline',85,135,1,110,'ps']],
    render:(v,ko)=>({charts:[bell(v.r,v.t),plot({x:[0,1],y:[0,100],xlabel:'Correlation ρ',ylabel:'Timing yield (%)',series:[
      {name:'Selected deadline',points:curve(0,1,r=>100*cdf(v.t,r)),color:orange},guide(v.r,0,v.r,100,red,'Selected ρ')],
      dots:[{x:v.r,y:100*cdf(v.t,v.r),color:red}]})],
      readout:'σ = '+sd(v.r).toFixed(2)+' ps  ·  Yield = '+(100*cdf(v.t,v.r)).toFixed(2)+'%',
      note:v.t===100?(ko?'deadline이 평균과 같아 절반이 통과합니다.':'The deadline equals the mean; half pass.'):(ko?'같은 deadline에서 gate끼리 독립일 때의 yield: ':'At the same deadline, independent gates give ')+(100*cdf(v.t,0)).toFixed(2)+'%.'})
  };

  // 22 • symmetric 6T SRAM with both access gates on one wordline.
  function sram(){
    const access=x=>line(x,52,x,158,orange,2.5)+dot(x,52,orange)
      +line(x-18,158,x+18,158,orange,3)+line(x-22,167,x+22,167,ink,4)
      +line(x-16,167,x-16,180)+line(x+16,167,x+16,180);
    return svg(332,
      line(44,53,44,300,muted,3)+line(516,53,516,300,muted,3)+label(44,34,'BL')+label(516,34,'BLB')
      +line(86,52,474,52,orange,2.5)+label(280,33,'WL',orange)
      +line(44,180,95,180)+access(111)+line(127,180,192,180)
      +line(192,116,192,244)+line(368,116,368,244)
      +line(192,116,246,116)+gate(246,116,58,blue,true)+line(314,116,368,116)
      +line(368,244,314,244)+gate(314,244,-58,blue,true)+line(246,244,192,244)
      +line(368,180,433,180)+access(449)+line(465,180,516,180)
      +dot(44,180)+dot(192,180)+dot(368,180)+dot(516,180)
      +label(213,174,'Q',blue)+label(345,174,'Q̅',orange)
      +text(212,199,'0',19,blue)+text(346,199,'1',19,orange)
      +arrow(62,212,166,212,red,3)+text(111,243,'read',18,red)
      +label(280,309,'2 inverters + 2 access NMOS'));
  }
  const snm=r=>{const k=(1-r)/.3;return (.35+k*(.35-r))/(1+k);};
  function butterfly(v,r){
    const f=[[0,v],[.35*v,v],[.65*v,r*v],[v,r*v]];
    const b=v*.65,a=r*v,s=snm(r)*v;
    const swap=p=>p.map(([x,y])=>[y,x]);
    const x=t=>111+340*t, y=t=>388-340*t;
    let g=text(16,26,'Voltage at Q̅ (V)',18,ink,'start',600);
    for(const z of [0,.2,.4,.6,.8,1]){
      g+=line(x(z),48,x(z),388,grid,1)+line(111,y(z),451,y(z),grid,1)
        +text(x(z),411,z,17,muted)+text(95,y(z)+6,z,17,muted,'end');
    }
    g+=text(281,439,'Voltage at Q (V)',18)+line(111,48,111,388,muted)+line(111,388,451,388,muted)
      +line(111,388,451,48,grid,1.8,'5 5');
    for(const [p,q] of [[a,b],[b,a]])g+=rect(x(p),y(q+s),340*s,340*s,'#efe7f9',violet,0,2);
    g+=poly(f.map(([u,w])=>[x(u),y(w)]),blue,3.5)+poly(swap(f).map(([u,w])=>[x(u),y(w)]),orange,3.5)
      +circle(x(a),y(v),5,blue)+circle(x(v),y(a),5,orange)
      +text(82,475,'y = F(x)',18,blue,'middle',600)+text(250,475,'x = F(y)',18,orange,'middle',600)
      +rect(345,459,18,18,'#efe7f9',violet)+text(376,475,'SNM square',18,violet,'start',600);
    return svg(495,g);
  }
  const memory={
    diagrams:[
      {alt:['Two cross-coupled inverters store opposite voltages. A common wordline controls the two access devices.','서로 연결한 두 inverter가 반대 상태를 유지하며 WL 한 가닥이 양쪽 access transistor를 제어합니다.'],
       caption:['Read with Q low. Current from BL enters the low node through the left access NMOS. Its path to ground is inside the lower inverter.','Q가 low일 때 read하면 BL에서 왼쪽 access NMOS를 거쳐 Q로 전류가 흐릅니다. ground로 이어지는 pull-down은 아래쪽 inverter 안에 있습니다.'],draw:sram},
      {alt:['The transfer curve and its reflection form two lobes, each containing a square.','transfer curve와 대각선에 대해 대칭인 곡선 사이에 정사각형 두 개가 들어갑니다.'],
       caption:['At 0.8 V and r = 0.1 the two squares each have a side of 220 mV. Both axes use the same voltage scale.','0.8 V, r = 0.1일 때 각 정사각형의 한 변은 220 mV입니다. 가로축과 세로축의 전압 눈금은 같습니다.'],draw:()=>butterfly(.8,.1)}
    ],
    title:['How much of the butterfly survives a read?','저장된 값을 읽을 때 SNM은 얼마나 줄어들까요?'],
    lead:['At a fixed supply, strengthen the pull-down relative to the access device. Compare the squares with their hold value.','공급 전압을 고정하고 access transistor에 대한 pull-down의 conductance 비율을 키워 보세요. hold 때와 정사각형 크기를 비교합니다.'],
    controls:[['g','Pull-down / access','Pull-down / access',3,15,.5,9],['v','Supply','공급 전압',.5,1,.05,.8,'V']],
    render:(v,ko)=>{
      const r=1/(1+v.g),mv=q=>(1000*q*v.v).toFixed(1);
      return {charts:[butterfly(v.v,r)],readout:'Read SNM : '+mv(snm(r))+' mV  ·  Hold : '+mv(.35)+' mV',
        note:(ko?'read할 때 low 쪽 전압은 ':'Low node during read: ')+mv(r)+(ko?' mV입니다. 이 예제에서는 전압이 바뀌어도 정규화한 곡선 모양은 같습니다.':' mV. The normalized curve is independent of supply in this model.')};
    }
  };

  // 23 • same prior, kernel, query order and budget as the Python experiment.
  const xs=Array.from({length:41},(_,i)=>i);
  const cheap=x=>63+.036*(x-17)**2;
  const exact=x=>cheap(x)+3*Math.cos(.6*x)+4*Math.exp(-.5*((x-20)/2)**2);
  const kernel=(x,y)=>25*Math.exp(-.5*((x-y)/4)**2);
  const series=(fn,name,color,dash='')=>({name,color,dash,points:xs.map(x=>[x,fn(x)])});
  function posterior(ids,weight){
    const m=xs.map(()=>70), k=xs.map(x=>xs.map(y=>kernel(x,y)));
    for(const j of ids){
      const col=k[j].slice(),v=k[j][j]+1e-8,e=exact(j)-m[j];
      for(const x of xs){
        m[x]+=col[x]*e/v;
        for(const y of xs)k[x][y]-=col[x]*col[y]/v;
      }
    }
    const sd=xs.map(x=>Math.sqrt(Math.max(0,k[x][x])));
    const low=xs.map(x=>m[x]-weight*sd[x]);
    const next=xs.filter(x=>!ids.includes(x)).sort((a,b)=>low[a]-low[b])[0];
    return {m,sd,low,next};
  }
  const gp=(s,d=[])=>plot({x:[0,40],y:[50,90],xlabel:'Setting',ylabel:'Delay (ps)',series:s,dots:d,height:358});
  function prediction(ids,weight,initial=false){
    const {m,sd,low,next}=posterior(ids,weight);
    const s=[series(x=>m[x],'Mean',blue),series(x=>low[x],initial?'Mean − 1σ':'Search score',orange,'7 4')];
    if(initial)s.push(series(x=>m[x]+sd[x],'Mean + 1σ',orange,'7 4'));
    else if(ids.length<8)s.push(guide(next,50,next,90,red,'Next query'));
    return gp(s,ids.map(x=>({x,y:exact(x),color:ink,r:5})));
  }
  function hypervolume(){
    const x=t=>63+(t-4)*66,y=t=>266-(t-60)*4;
    let g='';
    for(const z of [4,6,8,10,11])g+=line(x(z),46,x(z),266,grid,1)+text(x(z),289,z,17,muted);
    for(const z of [60,80,100,110])g+=line(63,y(z),525,y(z),grid,1)+text(52,y(z)+6,z,17,muted,'end');
    g+=line(63,46,63,266)+line(63,266,525,266)+text(20,25,'Delay (ps)',18,ink,'start',600)+text(295,320,'Power (mW)',18)
      +rect(x(6),y(110),x(11)-x(6),y(95)-y(110),paleBlue,'none')
      +rect(x(9),y(95),x(11)-x(9),y(70)-y(95),paleBlue,'none')
      +rect(x(7),y(95),x(9)-x(7),y(80)-y(95),paleOrange,orange,0,2)
      +poly([[x(6),y(110)],[x(6),y(95)],[x(9),y(95)],[x(9),y(70)],[x(11),y(70)]],blue,3)
      +circle(x(6),y(95),6,blue)+circle(x(9),y(70),6,blue)+circle(x(7),y(80),6,orange)
      +circle(x(11),y(110),6,ink)+text(511,53,'reference',17,ink,'end')
      +label(327,162,'new area',orange)+text(250,218,'candidate',18,orange,'end');
    return svg(340,g);
  }
  const search={
    diagrams:[
      {alt:['A smooth cheap prediction and a more irregular evaluator for the same 41 settings.','41개 설정에서 저비용 모델은 매끄럽지만 정밀 모델에는 굴곡이 있습니다.'],
       caption:['The search sees only the points it buys. We can reveal the whole synthetic curve afterwards to check what it missed.','탐색 중에는 평가 비용을 지불한 점만 알 수 있습니다. 이 예제에서는 나중에 전체 곡선을 계산해 놓친 점을 확인할 수 있습니다.'],
       draw:()=>gp([series(cheap,'Cheap model',blue,'7 4'),series(exact,'Full evaluator',orange)])},
      {alt:['One observation raises the nearby GP mean and reduces local uncertainty.','관측점 주위에서는 GP 평균이 올라가고 불확실성은 작아집니다.'],
       caption:['After observing setting 0, the two dashed curves touch near that point. Far away the model still expects 70 ± 5 ps at one standard deviation.','설정 0을 평가하면 그 근처에서 두 점선이 만납니다. 멀리 떨어진 곳은 여전히 평균 70 ps, 표준편차 5 ps입니다.'],draw:()=>prediction([0],1,true)},
      {alt:['A new power–delay point adds a rectangle between two existing points of the frontier.','새로운 power–delay 조합을 추가하면 기존 두 점 사이에 직사각형만큼 면적이 늘어납니다.'],
       caption:['Smaller is better on both axes. The candidate adds 2 mW × 15 ps of dominated area against the same reference.','두 축 모두 값이 작을수록 좋습니다. 같은 기준점에서 새 후보가 추가하는 면적은 2 mW × 15 ps입니다.'],draw:hypervolume}
    ],
    title:['Where would you spend the next call?','다음에는 어느 설정을 평가할까요?'],
    lead:['Black dots have been evaluated. Step through the query order or change the weight to replay the search. The lower plot reveals the benchmark for review.','검은 점은 이미 평가한 설정입니다. 평가 횟수를 늘리거나 가중치를 바꿔 탐색 순서를 비교해 보세요. 아래 그래프는 확인용 전체 곡선입니다.'],
    controls:[['n','Calls completed','평가 횟수',3,8,1,4],['w','Exploration weight','탐색 가중치',0,3,.25,2]],
    render:(v,ko)=>{
      const ids=[0,20,40];
      while(ids.length<v.n)ids.push(posterior(ids,v.w).next);
      const {next}=posterior(ids,v.w),best=Math.min(...ids.map(exact));
      if(ids.length===8)return {
        charts:[prediction(ids,v.w),gp([series(exact,'Full evaluator',muted)],ids.map(x=>({x,y:exact(x),color:exact(x)===best?red:ink})))],
        readout:(ko?'최종 최단 delay: ':'Best after 8 calls: ')+best.toFixed(3)+' ps  ·  x = '+ids.find(x=>exact(x)===best),
        note:(ko?'평가 순서: ':'Query order: ')+ids.join(' → ')};
      return {charts:[prediction(ids,v.w),gp([series(exact,'Full evaluator',muted),guide(next,50,next,90,red,'Next query')],ids.map(x=>({x,y:exact(x),color:ink})))],
        readout:(ko?'현재 최단 delay: ':'Best so far: ')+best.toFixed(3)+(ko?' ps  ·  다음 설정: ':' ps  ·  Next setting: ')+next,
        note:(ko?'다음 평가까지의 순서: ':'Query order including next: ')+[...ids,next].join(' → ')};
    }
  };

  return {'18':comparison,'19':sensitivity,'20':capstone,'21':variation,'22':memory,'23':search};
};
