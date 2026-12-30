'use strict';
module.exports = ({svg,plot,line,arrow,rect,circle,path,text,curve,poly,logic,palette,difference}) => {
  const {blue,orange,red,violet,ink,muted,grid,paper}=palette;
  const sky='#e9f1f9', peach='#ffead3', rose='#fbe5ec';
  const bold=(x,y,t,c=ink,s=19)=>text(x,y,t,s,c,'middle',650);
  const ground=(x,y)=>line(x-16,y,x+16,y)+line(x-10,y+6,x+10,y+6)+line(x-4,y+12,x+4,y+12);
  const cap=(x,y)=>line(x-21,y-5,x+21,y-5,ink,3)+line(x-21,y+5,x+21,y+5,ink,3);
  function inverter(x,y,w,col) {
    const h=w*.55;
    return path('M'+x+' '+(y-h)+' L'+(x+w)+' '+y+' L'+x+' '+(y+h)+' Z',col,2.5,col===orange?peach:sky)
      +circle(x+w+6,y,6,paper,col,2.5);
  }
  function effortBar(s,H,y,factor=17) {
    const a=1+s, b=1+H/s, x=86, w=a*factor;
    return bold(45,y+6,'×'+s)
      +rect(x,y-16,w,32,blue,'none')+rect(x+w,y-16,b*factor,32,orange,'none')
      +(w>38?bold(x+w/2,y+6,+a.toFixed(1),paper,17):'')
      +(b*factor>38?bold(x+w+b*factor/2,y+6,+b.toFixed(1),paper,17):'')
      +text(x+(a+b)*factor+10,y+6,+(a+b).toFixed(1),18,ink,'start',650);
  }
  function network(x,nand) {
    let b=bold(x,26,nand?'NAND2':'NOR2',ink,20)
      +text(x,60,'VDD',17,muted)+line(x,68,x,81)
      +line(x,213,x+94,213)+circle(x,213,4)+bold(x+108,219,'Y')
      +line(x,345,x,359)+ground(x,359);
    const device=(u,v,p,k,width)=>rect(u-38,v-16,76,32,p?peach:sky,p?orange:blue,5)
      +bold(u,v+6,(p?'P':'N')+k+' ×'+width,p?orange:blue,17);
    for (const p of [true,false]) {
      const parallel=nand===p, top=p?81:213, w=p?(nand?2:4):(nand?2:1);
      if (parallel) {
        b+=line(x,top,x,top+12)+rect(x-55,top+12,110,108,'none',ink,0,2)
          +line(x,top+120,x,top+132)+device(x-55,top+66,p,'A',w)+device(x+55,top+66,p,'B',w);
      } else {
        b+=line(x,top,x,top+132)+device(x,top+38,p,'A',w)+device(x,top+94,p,'B',w);
      }
    }
    return b+bold(x,401,nand?'Input A: 2 + 2':'Input A: 4 + 1');
  }
  function edgeTraces(n,fall,rise) {
    // A rising at t=0. Walk through two laps to get both edges at each node.
    const period=n*(fall+rise), events=Array.from({length:n},()=>[]);
    let t=0;
    for(let j=0;j<2*n;j++) {
      events[j%n].push([t,j%2===0]);
      t+=j%2===0?fall:rise;
    }
    const X=t=>48+t*1.9;
    let b=text(48,24,'Logic levels at 50% crossings',18,ink,'start',650)+line(333,17,358,17,orange,4)+bold(387,24,'High',orange,17)+line(442,17,467,17,blue,4)+bold(497,24,'Low',blue,17);
    for(let i=0;i<=250;i+=50)
      b+=line(X(i),40,X(i),n*40+43,grid,1.3)+text(X(i),n*40+65,i,17,muted);
    b+=rect(48,40,X(events[0][1][0])-48,40*n,peach,'none')
      +line(X(events[0][1][0]),40,X(events[0][1][0]),n*40+43,orange,1.6,'4 4')
      +line(X(period),40,X(period),n*40+43,red,2,'5 4');
    events.forEach((pair,j)=>{
      const low=70+j*40, Y=high=>low-(high?22:0);
      let p=[[48,Y(pair[1][1])]],last=pair[1][1];
      for(let k=0;k*period<=250;k++)for(const [when,high] of pair) {
        const x=k*period+when;
        if(x>250)continue;
        p.push([X(x),Y(last)],[X(x),Y(high)]);
        last=high;
      }
      p.push([X(250),Y(last)]);
      const col=orange;
      b+=bold(24,low-5,'ABCDEFGHI'[j],ink,18)+logic(p,low);
      for(const [when,high] of pair)if(high)b+=circle(X(when),Y(high),4.5,col,paper,1.3);
    });
    return svg(n*40+107,b+text(286,n*40+93,'Time (ps)',18));
  }
  function newtonSteps(){
    // Use the same residual and tangent in the overview (V, mA) and detail (mV, µA).
    const F=v=>.5*(v-.8)+1.25*v*v;
    const tangent=(v,x)=>F(v)+(.5+2.5*v)*(x-v);
    const intercept=v=>v-F(v)/(.5+2.5*v);
    const first=intercept(.8), second=intercept(first), root=.4;
    const overview=plot({x:[0,.85],y:[-.45,.85],xlabel:'Trial voltage (V)',ylabel:'Current residual (mA)',height:376,
      xticks:[0,.2,.4,.6,.8],yticks:[-.4,0,.4,.8],
      series:[{name:'Residual',points:curve(0,.83,F),color:ink},
        {name:'First tangent',points:curve(.38,.8,x=>tangent(.8,x),1),color:red,dash:'7 4'},
        {name:'Second tangent',points:curve(.30,.68,x=>tangent(first,x),1),color:orange,dash:'5 4'},
        {color:muted,dash:'3 3',width:1.6,points:[[first,0],[first,F(first)]]}],
      dots:[{x:.8,y:F(.8),color:red},{x:first,y:0,color:red},{x:first,y:F(first),color:orange},{x:root,y:0,color:ink}]});
    const detail=plot({x:[398,408],y:[-14,14],xlabel:'Trial voltage (mV)',ylabel:'Near the root: current residual (µA)',height:270,
      xticks:[398,400,402,404.7,408],yticks:[-10,0,10],
      series:[{points:curve(398,408,x=>1000*F(x/1000)),color:ink},
        {points:curve(398,408,x=>1000*tangent(first,x/1000),1),color:orange,dash:'5 4'},
        ...[root,second].map(v=>({color:muted,dash:'3 3',width:1.6,points:[[1000*v,-14],[1000*v,0]]}))],
      dots:[{x:1000*root,y:0,color:ink,r:6},{x:1000*second,y:0,color:orange,r:6}]});
    return svg(654,overview+line(15,378,545,378,grid,2)+'<g transform="translate(0 384)">'+detail+'</g>');
  }
  return {
    '05': {
      diagrams:[{
        alt:['Two cascaded inverters and stacked delay bars for three sizes of the second gate.','두 inverter의 연결 구조와 두 번째 inverter의 크기에 따른 단계별 delay.'],
        caption:['The blue stage drives the orange input. The orange stage drives the row. The two colored lengths add to the path delay in units of τ for a 64-unit load.','파란색 inverter가 주황색 inverter의 입력을 구동하고 주황색 inverter가 맨 끝의 스위치를 구동합니다. Load가 기준 입력의 64배일 때 두 막대의 길이를 더하면 τ 단위의 전체 delay가 됩니다.'],
        draw:()=>svg(336,
          line(24,68,462,68)+inverter(62,68,56,blue)+inverter(254,68,88,orange)
          +line(462,68,462,98)+cap(462,103)+line(462,108,462,125)+ground(462,125)
          +bold(48,42,'In',ink,17)+bold(86,128,'×1',blue)
          +bold(291,145,'×s',orange)+bold(464,44,'64 C₀')
          +text(192,52,'s C₀',18,muted)+line(18,162,542,162,grid)
          +text(45,188,'Size',17,muted)+text(280,188,'Stage 1 + stage 2',17,muted)+text(504,188,'Total',17,muted)
          +[4,8,16].map((s,i)=>effortBar(s,64,218+45*i,18)).join(''))
      },{
        alt:['Two transistor networks for NAND2 and NOR2 with their relative widths.','NAND2와 NOR2를 구성하는 transistor의 연결 방식과 상대적인 폭.'],
        caption:['PA and NA are the PMOS and NMOS controlled by input A. Each number is a relative width. A series path needs wider devices to match a single path in this resistance estimate.','PA와 NA는 입력 A가 제어하는 PMOS와 NMOS입니다. 숫자는 기준 NMOS에 대한 상대적인 폭입니다. 저항으로 근사하면 직렬로 연결한 소자들은 폭을 늘려야 한 소자와 같은 구동 능력을 냅니다.'],
        draw:()=>svg(420,network(140,true)+line(280,12,280,410,grid)+network(420,false))
      }],
      title:['Find the fastest second stage','두 번째 inverter를 얼마나 키우면 가장 빠를까?'],
      lead:['Change the size, then the load. The solid curve is the whole path; the bars split the selected delay between its two gates.','먼저 두 번째 inverter의 크기를 바꾼 뒤 load도 바꿔 보세요. 실선은 전체 delay, 막대는 선택한 크기에서 각 inverter의 delay를 나타냅니다.'],
      controls:[['s','Second size','두 번째 inverter 크기',2,24,1,8,'×'],['h','Load / C₀','Load / C₀',8,96,1,64,'']],
      render:({s,h},ko)=>{
        const f=x=>2+x+h/x, ideal=Math.sqrt(h), ans='D = '+f(s).toFixed(2)+' τ   ·   '+(ko?'최적 크기 ':'Best size ')+ideal.toFixed(2)+'×';
        const a=plot({x:[2,24],y:[0,55],xlabel:'Second size (×)',ylabel:'Delay (τ)',xticks:[2,4,8,12,16,20,24],
          series:[{name:'Path',color:ink,points:curve(2,24,f)},{name:'Stage 1',color:blue,dash:'3 3',points:[[2,3],[24,25]]},
            {name:'Stage 2',color:orange,dash:'6 5',points:curve(2,24,x=>1+h/x)},
            {color:red,width:1.8,dash:'4 5',points:[[s,0],[s,f(s)]]}],
          dots:[{x:s,y:f(s),color:red,r:7},{x:ideal,y:f(ideal),color:violet,r:4}]});
        return {charts:[a,svg(100,bold(139,25,'Stage 1: '+(1+s)+' τ',blue,18)+bold(411,25,'Stage 2: '+(1+h/s).toFixed(2)+' τ',orange,18)+effortBar(s,h,65,8.1))],
          readout:ans,note:ko?'빨간색은 선택한 크기, 보라색은 크기를 연속적으로 바꿀 수 있을 때의 최적값입니다. 두 번째 inverter의 delay만 보면 계속 줄어듭니다.':'Red marks your choice. Violet marks the continuous optimum. The second stage alone never shows a minimum here.'};
      }
    },
    '06': {
      diagrams:[{
        alt:['Five inverters close a loop; a buffer on node A drives an external counter.','Inverter 다섯 개를 연결한 ring과 node A에 buffer를 거쳐 연결한 외부 counter.'],
        caption:['The fifth output A feeds the first input. The separate readout branch keeps the external counter off the ring, but its buffer input still loads A.','다섯 번째 출력 A가 첫 번째 입력으로 돌아옵니다. Counter를 ring에 직접 연결하지 않아도 측정용 buffer의 입력이 A에 load로 추가됩니다.'],
        draw:()=>{
          let b=line(29,97,520,97,ink,2.5)+path('M520 97 V195 H29 V97',ink,2.5);
          for(let i=0;i<5;i++){
            const x=48+96*i;
            b+=inverter(x,97,47,i===4?orange:blue)+circle(x+69,97,4)
              +bold(x+69,52,'BCDEA'[i],i===4?orange:blue);
          }
          b+=arrow(335,195,224,195,ink,2.5)+bold(277,169,'Feedback',muted,18)
            +circle(520,195,4)+path('M520 195 V267 H399',ink,2.5)
            +path('M399 238 L344 267 L399 296 Z',orange,2.5,peach)+arrow(344,267,223,267,orange,2.5)
            +rect(42,243,179,48,sky,blue,5)+bold(131,274,'Counter',blue)+text(371,324,'Buffer',18,muted);
          return svg(342,b);
        }
      },{
        alt:['Ten alternating transitions lead from A rising at zero to A falling at 48 ps and rising at 100 ps.','A의 rising edge부터 48 ps 뒤의 falling edge를 거쳐 100 ps 뒤에 다시 rising edge가 나타나는 과정.'],
        caption:['One round trip changes the logic level at A. A second trip restores it. Each section of the timeline ends at the named output transition.','한 바퀴 돌면 A의 논리값이 반대로 바뀌고, 두 바퀴를 돌아야 처음과 같아집니다. 각 막대는 다음 출력이 바뀌기까지 걸리는 시간입니다.'],
        draw:()=>{
          let b=bold(278,26,'Time at node A (ps)');
          const X=t=>46+4.7*t;
          b+=rect(46,56,48*4.7,80,peach,'none')+rect(X(48),56,52*4.7,80,sky,'none');
          b+=logic([[26,127],[46,127],[46,65],[X(48),65],[X(48),127],[516,127],[516,65],[540,65]],127);
          b+=bold(X(24),107,'High · 48 ps',orange)+bold(X(74),93,'Low · 52 ps',blue);
          let t=0;
          for(let i=0;i<=10;i++) {
            const x=X(t);
            b+=line(x,144,x,155,muted,1.5)+text(x,177,t,16,muted)
              +bold(x,211,'ABCDE'[i%5]+(i%2?'↓':'↑'),i%2?blue:orange,17);
            if(i<10){
              const dt=i%2?12:8;
              b+=rect(x+1,227,dt*4.7-2,34,i%2?orange:blue,'none')+bold(X(t+dt/2),250,dt,paper,17);
              t+=dt;
            }
          }
          return svg(310,b+text(280,292,'Delay to next output (ps)',18,muted));
        }
      }],
      title:['Follow the edge around the ring','한 번의 신호 변화가 ring을 도는 과정'],
      lead:['The dots show the first rise at each node, the shading the first high at A, and the red line the end of one period. Raise NMOS drive first, then add load.','각 node에서 처음 전압이 올라갈 때 점을 찍었습니다. 색칠한 구간은 A가 처음 high인 시간이고 빨간 점선은 한 주기가 끝나는 시점입니다. NMOS의 구동 능력을 먼저 높이고 load를 늘려 보세요.'],
      controls:[['n','Inverters','Inverter 개수',3,9,2,5,''],['drive','NMOS drive','NMOS 구동 능력',0.8,1.5,0.05,1,'×'],['load','Switched load','충·방전할 load',0.75,1.25,0.01,1,'×']],
      render:({n,drive,load},ko)=>{
        const tf=8*load/drive,tr=12*load,T=n*(tf+tr),high=(T+tf-tr)/2;
        return {charts:[edgeTraces(n,tf,tr)],readout:'T = '+T.toFixed(2)+' ps   ·   f = '+(1000/T).toFixed(2)+' GHz',
          note:ko?'A가 high인 시간은 '+high.toFixed(2)+' ps, low인 시간은 '+(T-high).toFixed(2)+' ps입니다. NMOS의 구동 능력을 높이면 falling delay만 줄어듭니다.':'A stays high for '+high.toFixed(2)+' ps and low for '+(T-high).toFixed(2)+' ps. A faster NMOS shortens only the falling delay.'};
      }
    },
    '07': {
      diagrams:[{
        alt:['One supply pulse divides into equal charging loss and stored energy; the latter is discharged as heat.','전원이 공급한 에너지의 절반은 충전 과정에서 열로 소모되고 나머지 절반은 capacitor에 저장됐다가 방전할 때 열로 소모됩니다.'],
        caption:['The band thickness tracks energy for a full 0 → 1 → 0 pulse. No second draw from the supply is required during ideal discharge.','0 → 1 → 0으로 출력이 바뀔 때 각 경로의 에너지를 띠의 두께로 표시했습니다. 이상적인 방전 과정에서는 전원에서 에너지를 더 받을 필요가 없습니다.'],
        draw:()=>svg(320,
          bold(82,35,'Supply')+bold(280,35,'Output rises')+bold(468,35,'Output falls')
          +path('M24 107 H128 C165 107 173 71 208 71 H357 V145 H208 C173 145 165 181 128 181 H24 Z','none',0,rose)
          +path('M24 181 H128 C165 181 173 217 208 217 H380 V291 H208 C173 291 165 255 128 255 H24 Z','none',0,peach)
          +rect(380,217,159,74,rose,'none')
          +rect(24,107,104,148,blue,'none')
          +bold(76,177,'3.2 fJ',paper,21)+bold(76,208,'CV²',paper,19)
          +bold(282,102,'1.6 fJ',red)+text(282,129,'Pull-up heat',17,red)
          +bold(276,249,'1.6 fJ',orange)+text(276,276,'Stored',17,orange)
          +arrow(330,254,391,254,ink,2.4)+bold(463,249,'1.6 fJ',red)+text(461,276,'Pull-down heat',17,red)
          +line(367,58,367,193,grid,1.5,'5 5')+text(461,106,'No new',18,muted)+text(461,130,'supply charge',18,muted))
      },{
        alt:['Rising input crosses two threshold levels, creating an interval in which both transistors can conduct.','입력 전압이 올라가면서 두 threshold를 지나는 사이에 두 transistor가 동시에 켜질 수 있는 구간.'],
        caption:['For a 0.8 V supply and threshold magnitudes of 0.25 V, both devices are above threshold from 0.25 to 0.55 V at the input. The shaded interval indicates possible overlap, not a current measurement.','전원 전압이 0.8 V이고 두 threshold의 크기가 0.25 V이면 입력이 0.25 V에서 0.55 V 사이일 때 두 소자 모두 threshold를 넘습니다. 색칠한 구간은 동시에 켜질 수 있는 시간이지 전류를 측정한 값은 아닙니다.'],
        draw:()=>{
          const X=v=>96+410*v/0.8,Y=v=>184-150*v/0.8;
          let b=rect(X(.25),33,X(.55)-X(.25),254,rose,'none')
            +line(83,184,537,184,muted,1.5)+line(83,184,83,31,muted,1.5);
          for(const v of [0,.25,.55,.8]) b+=line(83,Y(v),537,Y(v),grid,1.3)+text(70,Y(v)+5,v,17,muted,'end');
          for(const v of [.25,.55]) b+=line(X(v),Y(v),X(v),287,red,1.5,'5 4');
          b+=poly([[83,Y(0)],[96,Y(0)],[506,Y(.8)],[537,Y(.8)]],ink,3)
            +text(22,20,'V',17,ink)+bold(155,76,'Input',ink,18)
            +bold(302,22,'Overlap',red,17)
            +text(72,228,'PMOS',17,orange,'end',650)+rect(84,204,X(.55)-84,32,orange,'none')
            +text(72,277,'NMOS',17,blue,'end',650)+rect(X(.25),253,537-X(.25),32,blue,'none')
            +arrow(84,308,536,308,muted,1.5)+text(315,332,'Time',17,muted);
          return svg(350,b);
        }
      }],
      title:['Find the lowest energy per operation','연산당 에너지가 가장 적은 전압 찾기'],
      lead:['Move the supply marker and compare the energy minimum with the speed curve. Change the leakage current to see the low-voltage penalty.','전원 전압을 바꿔 보며 연산당 에너지가 최소일 때의 속도를 확인하세요. Leakage current를 바꾸면 전압이 낮은 쪽에서 에너지가 얼마나 달라지나요?'],
      controls:[['v','Supply','전원 전압',.4,1,.01,.5,'V'],['leak','Leakage current','Leakage current',0,2.5,.1,2,'µA']],
      render:({v,leak},ko)=>{
        const speed=x=>10*(x-.3)**2/x, dyn=x=>5*x*x, total=x=>dyn(x)+leak*x/speed(x);
        const cfg={x:[.4,1],xlabel:'Supply (V)',xticks:[.4,.5,.6,.7,.8,.9,1]};
        const a=plot({...cfg,y:[0,6],ylabel:'Energy per operation (fJ)',yticks:[0,2,4,6],
          series:[{name:'Total',color:blue,points:curve(.4,1,total)},{name:'Load only',color:orange,dash:'6 4',points:curve(.4,1,dyn)},
            {color:muted,dash:'4 4',width:1.5,points:[[v,0],[v,dyn(v)]]},
            {color:red,width:4,points:[[v,dyn(v)],[v,total(v)]]}],
          dots:[{x:v,y:total(v),color:red,r:6},{x:v,y:dyn(v),color:orange,r:4}]});
        const b=plot({...cfg,y:[0,5],ylabel:'Speed limit (GHz)',height:275,
          series:[{color:blue,points:curve(.4,1,speed)},{color:red,dash:'4 4',points:[[v,0],[v,speed(v)],[.4,speed(v)]]}],
          dots:[{x:v,y:speed(v),color:red,r:6}]});
        return {charts:[a,b],readout:total(v).toFixed(3)+' fJ/op   ·   '+speed(v).toFixed(3)+' GHz',
          note:ko?'이 속도에서 연산 한 번을 끝낼 때까지 leakage로 '+(total(v)-dyn(v)).toFixed(3)+' fJ이 소모됩니다. Leakage를 바꿔도 최대 속도는 같다고 가정합니다.':'Leakage costs '+(total(v)-dyn(v)).toFixed(3)+' fJ per operation at this speed. The speed law is held fixed while leakage changes.'};
      }
    },
    '08': {
      diagrams:[{
        alt:['Source, resistor and capacitor with branch currents. Below, the capacitor becomes a step-dependent conductance and a current source.','전압원과 저항, capacitor로 이루어진 회로의 전류 방향과 각 time step에서 쓰는 capacitor의 등가 회로.'],
        caption:['Above: current j is defined into the voltage source. Below: the capacitor contribution at the next step is a conductance to ground in parallel with a source set by the previous voltage.','위: j는 전압원 양극으로 들어가는 방향이 양수입니다. 아래: 다음 시점의 capacitor를 ground에 연결한 conductance와 직전 전압으로 정한 전류원의 병렬 회로로 나타냅니다.'],
        draw:()=>svg(390,
          path('M84 154 V46 H472 V100',ink,2.5)+cap(472,105)+line(472,110,472,154)+ground(472,154)+ground(84,154)
          +circle(84,104,25,paper,ink,2)+bold(84,101,'+')+bold(84,123,'−')
          +text(25,111,'Vs',19)+rect(221,29,116,34,sky,blue,3)+bold(279,52,'2 kΩ',blue)
          +circle(153,46,4)+bold(153,29,'u',blue)+circle(382,46,4)+bold(382,29,'v',orange)
          +arrow(117,67,117,143,red,2.5)+text(134,111,'j',20,red)
          +arrow(199,91,359,91,blue,2.5)+text(277,119,'G (u − v)',19,blue)
          +arrow(431,67,431,143,orange,2.5)+text(510,111,'5 fF',17,orange)
          +line(16,190,544,190,grid,1.5)
          +text(104,238,'Step h',19,muted)+text(104,272,'Capacitor',18,muted)
          +text(104,297,'equivalent',18,muted)
          +path('M236 348 V237 H421 V348',ink,2.5)
          +circle(327,237,4)+bold(327,221,'v[n+1]',orange)
          +rect(207,267,58,52,sky,blue,4)+bold(236,300,'C/h',blue)
          +circle(421,293,24,paper,ink,2)+arrow(421,310,421,276,orange,2.5)
          +text(499,300,'(C/h) v[n]',18,orange)+ground(421,348)+ground(236,348))
      },{
        alt:['Newton estimates from 0.8 V to 0.48 V and about 404.7 mV. The lower plot separates the estimate from the 400 mV root.','0.8 V에서 시작해 0.48 V, 약 404.7 mV로 바뀌는 Newton 추정값. 아래 그래프에서는 마지막 추정값과 실제 해 400 mV를 구별할 수 있습니다.'],
        caption:['Each tangent crosses the zero-residual line at the next estimate. In the enlarged view the second tangent crosses at about 404.7 mV (orange), but the residual itself vanishes at 400 mV (black).','접선이 residual = 0인 가로선과 만나는 지점의 전압이 다음 추정값입니다. 아래 그래프를 보면 두 번째 추정값은 약 404.7 mV(주황색 점)이고, 실제로 residual이 0이 되는 전압은 400 mV(검은색 점)입니다.'],
        draw:newtonSteps
      }],
      title:['How small must a time step be?','Time step은 얼마나 작아야 할까?'],
      lead:['The dashed curve is exact. Reduce the step until the interpolated 0.4 V crossing is within 0.5 ps of the exact time.','점선이 정확한 해입니다. 두 시점 사이를 보간해 구한 0.4 V 도달 시간의 오차가 0.5 ps 이내가 되도록 time step을 줄여 보세요.'],
      controls:[['h','Time step','Time step',.5,15,.5,10,'ps']],
      render:({h},ko)=>{
        let t=0,v=0,t50=0;
        const points=[[t,v]];
        while(t<40){
          const old=v;
          v=(v+.8*h/10)/(1+h/10);
          if(old<.4&&v>=.4)t50=t+h*(.4-old)/(v-old);
          t+=h;
          points.push([t,v]);
        }
        const err=t50-10*Math.LN2;
        // After k fixed steps the remaining gap is Vs * (1+h/RC)^(-k).
        // Interpolate the crossing between the bracketing integer samples.
        const crossingError=step=>{
          const r=1+step/10,k=Math.floor(Math.LN2/Math.log(r));
          const gap=r**(-k);
          return step*(k+(gap-.5)/(gap-gap/r))-10*Math.LN2;
        };
        const errorPlot=plot({x:[0,15],y:[0,6],xticks:[0,2.5,5,7.5,10,12.5,15],yticks:[0,1,2,3,4,5,6],
          xlabel:'Time step (ps)',ylabel:'Error in crossing time (ps)',height:327,
          series:[{name:'Interpolated',color:blue,points:curve(.5,15,crossingError,290)},
            {name:'Target: 0.5 ps',color:orange,dash:'5 4',points:[[0,.5],[15,.5]]},
            {color:red,dash:'5 4',width:1.6,points:[[h,0],[h,err]]}],
          dots:[{x:h,y:err,color:red,r:6}]});
        return {charts:[plot({x:[0,40],y:[0,.85],xticks:[0,10,20,30,40],yticks:[0,.2,.4,.6,.8],xlabel:'Time (ps)',ylabel:'Capacitor voltage (V)',
          series:[{name:'Backward Euler',color:blue,points,dots:h>=1},{name:'Exact',color:orange,dash:'5 4',points:curve(0,40,x=>.8*(1-Math.exp(-x/10)))},
            {color:muted,width:1.5,dash:'3 3',points:[[0,.4],[40,.4]]}],dots:[{x:t50,y:.4,color:red,r:6}]}),errorPlot],
          readout:'t₅₀ = '+t50.toFixed(3)+' ps   ·   Δt = +'+err.toFixed(3)+' ps',
          note:ko?(err<=.5?'오차가 0.5 ps 이내입니다.':'Time step을 더 줄여 보세요.')+' RC time constant는 여전히 10 ps입니다.':(err<=.5?'Within 0.5 ps.':'Try a smaller step.')+' The capacitor still has the same 10 ps time constant.'};
      }
    },
    '09': {
      diagrams:[{
        alt:['One gate wraps three sides of a fin. A separate circuit view shows gate charging current and drain conduction current.','Fin의 세 면을 감싸는 gate의 단면과 gate를 충전하는 전류 및 drain 전류의 방향.'],
        caption:['Left: cross-section perpendicular to the FinFET channel, with a common gate over the top and both sides. Right: the circuit must account for gate charging as well as channel conduction.','왼쪽은 FinFET의 channel에 수직인 단면입니다. 같은 gate가 윗면과 양옆을 제어합니다. 오른쪽 회로에서는 channel 전류뿐 아니라 gate를 충전하는 전류도 계산해야 합니다.'],
        draw:()=>{
          let b=bold(138,30,'Across the fin')+bold(422,30,'At the terminals')
            +line(280,17,280,317,grid,1.5)+rect(25,252,228,40,sky,blue)
            +rect(104,108,70,144,sky,blue)
            +path('M87 252 V91 H191 V252 H174 V108 H104 V252 Z',violet,1.6,'#efe7f9')
            +path('M63 252 V67 H215 V252 H191 V91 H87 V252 Z',orange,2,peach)
            +bold(139,84,'Gate',orange,17)
            +bold(139,177,'Si',blue)+text(139,201,'fin',17,blue)
            +text(138,279,'Isolation',18,muted)
            +line(345,166,409,166,orange,2.5)+line(409,122,409,210,orange,3)
            +line(424,120,424,212,blue,4)+path('M424 128 H474 V76 M424 204 H474 V255',blue,2.5)
            +circle(474,76,4,blue)+circle(474,255,4,blue)+circle(345,166,4,orange)
            +bold(474,61,'D',blue)+bold(474,280,'S',blue)+bold(323,173,'G',orange)
            +arrow(339,138,397,138,orange,2.5)+bold(366,122,'dQg/dt',orange,17)
            +arrow(497,111,497,217,blue,2.5)+bold(522,171,'Id',blue,18)
            +text(139,320,'Dielectric in violet',17,violet)+text(420,320,'Body omitted',17,muted);
          return svg(340,b);
        }
      },{
        alt:['Source and drain weights across the channel, and areas assigned to each end for a tapered charge profile.','Channel 내 위치에 따른 source와 drain의 가중치, 전하량이 drain 쪽으로 줄어드는 경우 각 단자에 배분되는 전하량.'],
        caption:['At the midpoint each weight is one half. For a channel whose charge magnitude is largest at the source, the blue source share has the greater integral.','Channel 한가운데에서는 두 가중치가 절반씩입니다. 그림처럼 source 쪽에서 전하량이 가장 크고 drain 쪽으로 갈수록 줄어들면 파란색으로 표시한 source 쪽 면적이 더 큽니다.'],
        draw:()=>{
          const section=(offset,charge)=>{
            const Y=u=>241-164*u;
            let body=bold(offset+108,30,charge?'Tapered charge':'Partition weights');
            for(let i=0;i<40;i++){
              const u=(i+.5)/40,m=charge?1-u:1;
              body+=rect(offset+5*i,Y((1-u)*m),5.1,164*(1-u)*m,sky,'none');
              body+=rect(offset+5*i,Y(m),5.1,164*u*m,peach,'none');
            }
            body+=line(offset,73,offset,241,muted,1.5)+line(offset,241,offset+200,241,muted,1.5)
                +text(offset-10,247,'0',16,muted,'end')+text(offset-10,83,'1',16,muted,'end')
                +poly(curve(0,1,u=>(1-u)*(charge?1-u:1)).map(([u,m])=>[offset+200*u,Y(m)]),blue,2.6)
                +poly(curve(0,1,u=>charge?1-u:1).map(([u,m])=>[offset+200*u,Y(m)]),orange,2.6)
                +bold(offset+41,211,'S',blue)
                +bold(offset+(charge?91:154),charge?179:114,'D',orange)
                +text(offset,266,'0',16,muted)+text(offset+200,266,'L',16,muted)
                +text(offset+100,287,'Position x',17);
            return body;
          };
          return svg(314,section(46,false)+section(323,true)+line(280,10,280,300,grid));
        }
      }],
      title:['Same conductance, different gate charge','Conductance가 같은데 전하량은 다를 수 있을까?'],
      lead:['Set the oxide capacitance factor to 1.25 and mobility to 0.80. Look for two coincident conductance curves, then check the charge.','Oxide capacitance를 1.25배, mobility를 0.80배로 맞춰 보세요. 두 conductance 곡선이 겹칠 때 전하량도 같은지 확인하세요.'],
      controls:[['c','Oxide capacitance','Oxide capacitance',.6,1.4,.05,1.25,'×'],['mu','Mobility','Mobility',.6,1.4,.05,.8,'×']],
      render:({c,mu},ko)=>{
        const build=(label,base,factor)=>plot({x:[.15,.6],y:[0,base===2?2.5:3.5],xticks:[.15,.3,.45,.6],
          xlabel:'Overdrive (V)',ylabel:label,height:300,
          series:[{name:'Modified',color:blue,points:curve(.15,.6,u=>base*factor*u),width:4},
            {name:'Baseline',color:violet,points:curve(.15,.6,u=>base*u),dash:'6 5'},
            {color:muted,width:1.4,dash:'4 5',points:[[.5,0],[.5,base===2?2.5:3.5]]}],
          dots:[{x:.5,y:base/2,color:violet,r:8},{x:.5,y:base*factor/2,color:blue,r:5}]});
        return {charts:[build('Channel conductance (mS)',2,c*mu),build('Mobile charge magnitude (fC)',4,c)],
          readout:'U = 0.5 V   ·   '+(c*mu).toFixed(3)+' mS   ·   '+(2*c).toFixed(2)+' fC',
          note:ko?'두 값 모두 conductance에 영향을 줍니다. 반면 같은 overdrive에서 이 model의 전하량은 oxide capacitance에만 비례합니다.':'Conductance scales with both factors. At fixed overdrive, charge in this model scales only with oxide capacitance.'};
      }
    },
    '10': {
      diagrams:[{
        alt:['Two allocations of access and channel resistance have the same total at 0.50 V but different totals at 0.25 V.','Access 저항과 channel 저항의 합이 0.50 V에서는 같고 0.25 V에서는 달라지는 두 경우.'],
        caption:['Each proposal holds mobility and access resistance constant as gate voltage varies. Halving overdrive doubles only the channel contribution. All resistances are in kΩ.','두 경우 모두 gate 전압을 바꿔도 mobility와 access resistance는 일정합니다. Overdrive를 절반으로 낮추면 channel 저항만 두 배가 됩니다. 저항의 단위는 kΩ입니다.'],
        draw:()=>{
          const row=(y,name,r,ch)=>text(37,y+6,name,19,ink,'middle',650)
            +rect(65,y-19,181*r,38,blue,'none')+rect(65+181*r,y-19,181*ch,38,orange,'none')
            +bold(65+181*r/2,y+6,r.toFixed(1),paper,17)+bold(65+181*(r+ch/2),y+6,ch.toFixed(1),paper,17)
            +text(76+181*(r+ch),y+6,(r+ch).toFixed(1),18,ink,'start',650);
          return svg(347,rect(76,13,25,18,blue,'none')+text(110,29,'Access',18,blue,'start',650)
            +rect(228,13,25,18,orange,'none')+text(262,29,'Channel',18,orange,'start',650)+bold(469,29,'Total (kΩ)',ink,17)
            +text(65,72,'Overdrive 0.50 V',18,muted,'start')+row(104,'A',.3,1)+row(151,'B',.8,.5)
            +line(15,190,545,190,grid)+text(65,220,'Overdrive 0.25 V',18,muted,'start')
            +row(253,'A',.3,2)+row(300,'B',.8,1));
        }
      },{
        alt:['Four measured inverter cases show that falling delay is restored after changing both KP and load while rising delay is slower.','네 가지 inverter 조건에서 KP와 load를 함께 늘리면 falling delay는 원래 값과 거의 같지만 rising delay는 길어집니다.'],
        caption:['Half-supply propagation delays from the Level 1 inverter simulation. Only the NMOS KP and the external load vary, each by 25% when selected.','Level 1 inverter simulation에서 입력과 출력이 각각 전원 전압의 절반을 지나는 시점으로 구한 propagation delay입니다. NMOS의 KP와 외부 load만 각각 25%씩 늘려 비교했습니다.'],
        draw:()=>{
          let b=bold(285,26,'Delay (ps)')+line(157,60,512,60,grid,1.5);
          for(const t of [0,5,10,15,20]) b+=line(157+15*t,60,157+15*t,337,grid,1.5)+text(157+15*t,51,t,16,muted);
          [['Baseline',18.3958,18.3958],['KP only',15.8026,18.3993],['Load only',21.6342,21.6342],['Both',18.3929,21.6371]]
            .forEach(([name,fall,rise],i)=>{
              const y=74+69*i;
              b+=text(140,y+29,name,18,ink,'end',600);
              for (const [k,v,c] of [[0,fall,blue],[1,rise,orange]])
                b+=rect(157,y+26*k,15*v,22,c,'none')+text(164+15*v,y+17+26*k,v.toFixed(2),16,c,'start',650);
            });
          return svg(390,b+rect(64,352,26,18,blue,'none')+text(101,367,'Falling output',18,blue,'start')
            +rect(297,352,26,18,orange,'none')+text(334,367,'Rising output',18,orange,'start'));
        }
      }],
      title:['Which bias separates the two models?','두 모델을 구별하려면 어느 bias에서 측정할까요?'],
      lead:['On each curve, mobility and access resistance stay constant as overdrive varies. All curves pass through 1.3 kΩ at 0.50 V. Move the vertical line to another bias, then adjust the access resistance until the curves agree there too. The lower scale expands small differences near zero.','각 곡선에서는 overdrive를 바꿔도 mobility와 access resistance가 일정합니다. 0.50 V에서는 어떤 조합을 골라도 1.3 kΩ입니다. 세로선을 다른 bias로 옮긴 뒤, 그 지점에서도 두 곡선이 만나도록 access resistance를 바꿔 보세요. 아래 눈금은 작은 차이도 구별할 수 있게 0 근처를 확대했습니다.'],
      controls:[['r','Access resistance','Access resistance',.05,1.15,.05,.8,'kΩ'],['u','Second overdrive','두 번째 overdrive',.2,.6,.01,.25,'V']],
      render:({r,u},ko)=>{
        const a=(1.3-r)*.5, ref=x=>.3+.5/x, fit=x=>r+a/x;
        const delta=(fit(u)-ref(u))*1000; // kΩ on the curves, Ω on the difference scale
        const why=u===.5
          ? ['This repeats the first measurement. At 0.50 V, a change in channel resistance exactly offsets any change in access resistance.','처음과 같은 bias입니다. 0.50 V에서는 access resistance를 늘린 만큼 channel 저항이 줄고, 반대로 줄인 만큼 늘어납니다.']
          : r===.3
          ? ['Both parameters now match the reference. The curves coincide at every overdrive.','두 parameter가 모두 기준 모델과 같습니다. Overdrive를 바꿔도 두 곡선이 일치합니다.']
          : ['ΔR is the candidate resistance minus the reference at the vertical line. Lowering the overdrive below 0.50 V amplifies the difference in channel resistance.','세로선은 두 번째 측정 위치입니다. 이때 파란색 곡선의 저항값에서 주황색 곡선의 저항값을 빼면 ΔR입니다. Overdrive를 0.50 V에서 더 낮출수록 두 모델의 channel 저항 차이가 커집니다.'];
        return {charts:[plot({x:[.2,.6],y:[0,3.4],xlabel:'Overdrive (V)',ylabel:'Total resistance (kΩ)',xticks:[.2,.3,.4,.5,.6],
          series:[{color:blue,name:'Candidate',points:curve(.2,.6,fit),width:4},
            {color:orange,name:'Reference',points:curve(.2,.6,ref),dash:'5 4'},
            {color:muted,points:[[u,0],[u,3.4]],width:1.5,dash:'4 4'},
            {color:red,points:[[u,fit(u)],[u,ref(u)]],width:4}],
          dots:[{x:u,y:fit(u),color:blue},{x:u,y:ref(u),color:orange,ring:true}]}),
          difference({label:'Candidate − reference',value:delta,unit:'Ω',span:1300,gain:1200,digits:1,negative:'Candidate lower',positive:'Candidate higher'})],
          readout:'a = '+a.toFixed(3)+' kΩ·V   ·   ΔR = '+(Math.abs(delta)<1e-10?0:delta/1000).toFixed(3)+' kΩ',
          note:why[ko?1:0]};
      }
    }
  };
};
