'use strict';
module.exports = ({svg,plot,line,arrow,rect,circle,path,text,curve,poly,logic,palette})=>{
  const {ink,muted,orange,red,violet,blue,paper,grid}=palette;
  const H=(x,y,s,c=ink,size=19)=>text(x,y,s,size,c,'middle',650);
  const ground=(x,y)=>line(x-16,y,x+16,y)+line(x-10,y+6,x+10,y+6)+line(x-4,y+12,x+4,y+12);
  const cap=(x,y1,y2,c=blue)=>{
    const y=(y1+y2)/2;
    return line(x,y1,x,y-6)+line(x-22,y-6,x+22,y-6,c,4)+line(x-22,y+6,x+22,y+6,c,4)+line(x,y+6,x,y2)+ground(x,y2);
  };
  function fanout(y,buf){
    let b=H(65,y+6,'Driver')+line(101,y,436,y)+circle(101,y,4);
    if(buf)b+=path('M198 '+(y-27)+' l50 27 -50 27Z',orange,2.5,'#ffead3')+H(218,y-40,'Buffer',orange,18);
    for(let i=-1;i<=1;i++) {
      const Y=y+47*i;
      b+=line(367,y,367,Y)+line(367,Y,436,Y)+rect(436,Y-17,110,34,'#ecf3fb',blue,5)+text(491,Y+6,'Gate '+(2+i),17,blue);
    }
    const x2=buf?190:410;
    return b+circle(367,y,4)+line(107,y+24,x2,y+24,red,3)+line(107,y+17,107,y+30,red,2)+line(x2,y+17,x2,y+30,red,2)+text((107+x2)/2,y+51,buf?'First load':'Wire + three gates',17,red);
  }
  const ids=(u,v,b=1)=>{const d=Math.min(Math.max(0,u),v);return 1000*b*(u*d-d*d/2)*(1+.05*v)};
  function dc(x,b=1) {
    let l=0,r=.8;
    for(let i=0;i<55;i++){
      const y=(l+r)/2;
      if(ids(.55-x,.8-y,b)>ids(x-.25,y))l=y;else r=y;
    }
    return (l+r)/2;
  }
  const axis=[0,.2,.4,.6,.8];
  function vtc(b,x,margins=false){
    const F=t=>dc(t,b);
    const z=curve(0,.8,F,640), ms=[],dots=[{x,y:F(x),color:red,r:6}];
    if(margins){
      for(let j=1;j<z.length;j++){
        const s=z[j][1]-z[j-1][1]<-.8/640;
        if(s!==(ms.length===1)&&ms.length<2)ms.push(z[j]);
      }
      for(const [u,v] of ms)dots.push({x:u,y:v,color:orange});
    }
    return plot({x:[0,.8],y:[0,.8],xticks:axis,yticks:axis,xlabel:'Input (V)',ylabel:'Output (V)',height:380,
      series:[{name:'DC output',points:z,color:blue},{name:'Output = input',points:[[0,0],[.8,.8]],color:muted,dash:'6 5',width:2},
      ...(margins?[{name:'Slope = −1',color:orange,points:ms.flatMap(([u,v])=>[[u,0],[u,v],[u,0]]).slice(0,2),dash:'4 4'},
        {color:orange,points:[[ms[1][0],0],ms[1]],dash:'4 4'},{name:'Test input: 0.65 V',color:red,points:[[x,0],[x,.16]],dash:'4 4'}]:[])],dots});
  }
  function cmos(){
    let b=line(81,166,171,166)+line(171,88,171,244)+circle(171,166,4)+H(49,172,'Input')
      +H(278,24,'VDD')+line(250,37,306,37)+line(278,37,278,66)+line(278,110,278,222)+line(278,266,278,298)+ground(278,298)
      +line(278,166,478,166)+circle(278,166,5)+H(464,149,'Output')+cap(478,166,298)+H(433,239,'CL',blue);
    for (const p of [true,false]) {
      const y=p?88:244,c=p?orange:blue;
      b+=line(171,y,p?214:230,y)+line(230,y-24,230,y+24,c,3)+line(242,y-28,242,y+28,c,5)+line(242,y-22,278,y-22,c,3)+line(242,y+22,278,y+22,c,3)
        +H(109,y+6,p?'PMOS':'NMOS',c)+arrow(310,y-20,310,y+20,c,3)+H(341,y+6,p?'Ip':'In',c);
      if(p)b+=circle(222,y,8,paper,c,2);
    }
    return svg(330,b);
  }
  function transient(ramp,load){
    const xs=[],ys=[],xy=[],is=[];
    const dt=.02, gate=t=>.8*Math.min(t/ramp,1);
    const discharge=(x,y)=>ids(x-.25,y)-ids(.55-x,.8-y);
    let y=.8,cross=0,atInput;
    for (let j=0;j<=120/dt;j++){
      const t=j*dt,x=gate(t),net=discharge(x,y);
      if(j===Math.round(ramp/(2*dt)))atInput=y;
      if(j%10===0||j===Math.round(ramp/(2*dt))){xs.push([t,x]);ys.push([t,y]);xy.push([x,y]);is.push([t,net]);}
      // Evaluate the current halfway through the step, including both terminal voltages.
      const half=y-net*dt*.0005/load;
      const z=y-discharge(gate(t+dt/2),half)*dt*.001/load;
      if(y>.4&&z<=.4)cross=t+dt*(y-.4)/(y-z);
      y=z;
    }
    const waveform=plot({x:[0,120],y:[0,.8],xlabel:'Time from ramp start (ps)',ylabel:'Voltage (V)',yticks:axis,xticks:[0,20,40,60,80,100,120],
      series:[{name:'Input',points:xs,color:orange},{name:'Output',points:ys,color:blue},{points:[[0,.4],[120,.4]],color:muted,dash:'4 5',width:1.5},
      ...[ramp/2,cross].map(x=>({points:[[x,0],[x,.4]],color:red,width:1.8,dash:'5 4'}))],
      dots:[{x:ramp/2,y:.4,color:orange},{x:cross,y:.4,color:blue}]});
    const bias=plot({x:[0,.8],y:[0,.8],xticks:axis,yticks:axis,xlabel:'NMOS gate voltage (V)',ylabel:'NMOS drain voltage (V)',height:370,
      series:[{name:'Switching path',points:xy,color:blue,width:5},{name:'DC probes',points:[],color:red,markerOnly:true},
        {name:'Settled VTC',points:curve(0,.8,v=>dc(v),640),color:muted,dash:'6 5',width:2},
        {name:'DC balance at 0.4 V',points:[],color:violet,markerOnly:true}],
      dots:[{x:.4,y:.8,color:red,r:7},{x:.8,y:.4,color:red,r:7},{x:0,y:.8,color:orange},{x:.4,y:.4,color:violet,r:6}]});
    const avg=1000*load*(atInput-.4)/(cross-ramp/2);
    const area=plot({x:[0,120],y:[0,160],xticks:[0,20,40,60,80,100,120],yticks:[0,40,80,120,160],
      xlabel:'Time from ramp start (ps)',ylabel:'Net discharge current (µA)',
      series:[{points:[...is.filter(([t])=>t>=ramp/2&&t<cross),[cross,ids(.8*Math.min(cross/ramp,1)-.25,.4)-ids(.55-.8*Math.min(cross/ramp,1),.4)]],shade:'#ffd5a3',width:0},
      {name:'NMOS − PMOS',points:is,color:blue},
      {name:'Time average',points:[[ramp/2,0],[ramp/2,avg],[cross,avg],[cross,0]],color:red,dash:'6 4'}]});
    return {waveform,bias,cross,area,avg};
  }
  function charge(){
    let b=H(94,92,'Gate',blue)+H(466,92,'Drain',orange)+line(95,110,95,231)+line(95,121,253,121)+line(307,121,465,121)+line(465,110,465,140)
      +circle(95,121,5,blue)+circle(465,121,5,orange)+cap(95,231,311)+H(157,277,'1 fF',blue)
      +rect(245,58,10,126,blue,'none')+rect(305,58,10,126,orange,'none')+H(280,34,'0.5 fF')
      +arrow(117,157,195,157,blue,2.5)+H(154,184,'i (gate)',blue,17)
      +arrow(465,168,465,262,orange,3)+H(465,297,'−0.8 V',orange)
      +H(287,235,'ΔQg = +0.4 fC',blue)+H(287,262,'ΔQd = −0.4 fC',orange);
    for(const y of [87,167])b+=H(229,y,'+',blue,22)+H(331,y,'−',orange,22);
    return svg(345,b);
  }
  function partition(){
    // The spatial coordinate and the share of charge are different scales.
    const x=113+.75*334;
    return svg(381,
       rect(113,14,334,36,'#e7f0fa',blue,4)+H(280,39,'Gate',blue)
       +rect(24,62,512,114,'#f4f7f9',muted)+rect(24,62,89,58,'#ffead3',orange)+rect(447,62,89,58,'#e7f0fa',blue)
       +H(68,97,'Source',orange,19)+H(492,97,'Drain',blue,19)+H(280,150,'Body',muted)
       +path('M113 62H447V71L113 99Z',blue,1.3,'#a5c6e8')+rect(x-4.5,62,9,16,red,red)
       +line(x,78,x,196,red,2,'4 3')+line(113,196,447,196,muted,1.6)
       +line(113,190,113,202,muted)+line(447,190,447,202,muted)+circle(x,196,5,red)
       +text(113,223,'0',20)+text(447,223,'L',20)+H(x,223,'x = 0.75 L',red,20)
       +line(24,241,536,241,grid,1.6)+H(280,270,'Charge in the highlighted slice',ink,20)
       +rect(24,286,128,40,orange,'none')+rect(152,286,384,40,blue,'none')
       +H(88,313,'25%',paper,22)+H(344,313,'75%',paper,22)
       +H(88,355,'Source',orange,20)+H(344,355,'Drain',blue,20));
  }
  return {
    '01': {
      diagrams:[{alt:['A driver discharges two parallel capacitances.','Driver가 병렬로 연결된 두 capacitor를 방전시키는 회로.'],
        caption:['The same output voltage appears across the driver’s own capacitance and the added load. Current removes charge from both.','Driver 자체의 capacitance와 외부 load에 같은 전압이 걸립니다. 출력 전압이 내려가려면 양쪽 모두에서 전하가 빠져나가야 합니다.'],
        draw:()=>svg(288,rect(23,26,293,238,'#edf4fb',grid,12)+H(92,56,'Driver',blue)+H(431,56,'Wire + gates',orange)
          +line(105,88,437,88)+circle(105,88,4)+circle(228,88,4)+circle(437,88,4)+H(260,72,'Output')
          +cap(228,88,222,blue)+H(271,162,'Ci',blue)+cap(437,88,222,orange)+H(484,162,'CL',orange)
          +line(105,88,105,123)+circle(105,155,32,paper,ink,2)+arrow(105,135,105,175,red,3)+line(105,187,105,222)+ground(105,222)+H(55,163,'I',red))},
      {alt:['One driver feeds three gates directly, then through a buffer.','Gate 세 개를 직접 구동할 때와 buffer를 거칠 때의 연결.'],
        caption:['Inserting a buffer changes which part of the wire and which gate inputs draw charge from the original driver.','Buffer를 추가하면 원래 driver는 앞쪽 배선과 buffer 입력만 충전하면 됩니다. 뒷부분은 buffer가 맡습니다.'],
        draw:()=>svg(336,fanout(80,false)+line(18,167,542,167,grid)+fanout(252,true))}],
      title:['Where does B pull ahead?','어떤 load에서 B가 더 빠를까요?'],
      lead:['Find the zero of B minus A. Then increase B’s own capacitance and follow the crossing.','아래 그래프에서 두 시간이 같아지는 지점을 찾아보세요. B의 내부 capacitance를 늘리면 그 지점이 어디로 이동할까요?'],
      controls:[['c','Added load','외부 load',0,8,.1,1,'fF'],['i','B current','B 전류',100,125,1,110,'µA'],['b','B internal C','B 자체 capacitance',1,1.6,.05,1.3,'fF']],
      render:({c,i,b},ko)=>{
        const a=x=>4*(1+x),z=x=>400*(b+x)/i,d=x=>z(x)-a(x),g={x:[0,8],xlabel:'Added load (fF)'};
        return {charts:[plot({...g,y:[0,40],ylabel:'Time to half supply (ps)',series:[{name:'A',points:curve(0,8,a),color:blue},{name:'B',points:curve(0,8,z),color:orange,dash:'8 4'}],dots:[{x:c,y:a(c),color:blue},{x:c,y:z(c),color:orange}]}),
        plot({...g,y:[-8,3],ylabel:'Time difference (ps)',series:[{name:'B − A',points:curve(0,8,d),color:red}],dots:[{x:c,y:d(c),color:red,r:7}]})],
        readout:'A: '+a(c).toFixed(2)+' ps · B: '+z(c).toFixed(2)+' ps · Δ = '+d(c).toFixed(2)+' ps',
        note:ko?'차이가 음수이면 B가 더 빠릅니다. 전류가 같으면 두 직선의 기울기도 같습니다.':'Below zero, B is faster. Equal currents give equal slopes.'};
      }
    },
    '02':{
      diagrams:[{alt:['PMOS above NMOS with shared input and output capacitor.','입력은 두 gate에, 출력은 두 drain과 capacitor에 연결한 CMOS inverter.'],
        caption:['Positive current through the PMOS charges the node; positive current through the NMOS discharges it. The circle identifies the PMOS gate.','PMOS를 거쳐 들어온 전류는 출력 쪽 capacitor를 충전하고, NMOS로 빠져나가는 전류는 방전시킵니다. Gate의 작은 원은 PMOS를 표시합니다.'],draw:cmos},
      {alt:['The transfer curve and the two points with slope minus one.','VTC에서 기울기가 −1인 두 점과 0.65 V를 입력했을 때의 출력.'],
        caption:['The two orange dots bracket the steep region. At the red dot, a less-than-perfect high input produces a low output.','주황색 두 점 사이에서 출력 전압이 가파르게 변합니다. 빨간 점에서는 입력이 전원 전압에 못 미쳐도 출력은 0 V까지 내려갑니다.'],draw:()=>vtc(1,.65,true)}],
      title:['Balance the currents','두 전류가 같아지는 출력 전압 찾기'],
      lead:['Start at 0.40 V. Change only the PMOS strength. Where does the red dot move on each plot?','입력을 0.40 V로 두고 PMOS의 전류 구동 능력만 바꿔 보세요. 두 그래프의 빨간 점은 각각 어디로 움직일까요?'],
      controls:[['x','Input','입력 전압',0,.8,.005,.4,'V'],['b','PMOS / NMOS β','PMOS / NMOS β',.5,1.5,.05,1,'×']],
      render:({x,b},ko)=>{
        const n=y=>ids(x-.25,y),p=y=>ids(.55-x,.8-y,b),y=dc(x,b);
        // Expand the low-current area with a labeled square-root scale.
        const ticks=[0,1,4,9,16,25,36,49,64,81,100,121,144,169,196,225,256];
        const graph=plot({x:[0,.8],y:[0,16],xticks:axis,yticks:ticks.filter((v,i)=>i%2===0).map(Math.sqrt),height:380,
          xlabel:'Trial output (V)',ylabel:'Current (µA)  ·  square-root scale',
          series:[{name:'NMOS',points:curve(0,.8,t=>Math.sqrt(n(t))),color:blue},{name:'PMOS',points:curve(0,.8,t=>Math.sqrt(p(t))),color:orange,dash:'8 4'}],
          dots:[{x:y,y:Math.sqrt(n(y)),color:red,r:6}]}).replace(/(text-anchor="end"[^>]*>)(\d+)(<\/text>)/g,(_,a,z,e)=>a+z*z+e);
        return {charts:[graph,vtc(b,x)],readout:'Vout = '+y.toFixed(4)+' V · I = '+n(y).toFixed(3)+' µA',
          note:ko?'위 그래프에서 전류가 같은 지점의 가로 좌표가 아래 그래프에서는 세로 좌표입니다. 작은 전류도 구분하도록 전류 축에 제곱근 눈금을 썼습니다.':'The horizontal coordinate of the intersection becomes the vertical coordinate below. A square-root scale separates the small currents.'};
      }
    },
    '03':{
      diagrams:[{alt:['Input and output crossings for a 20 ps ramp driving 5 fF, measured at 0.4 V.','20 ps 동안 입력이 상승할 때 5 fF load에서 두 전압이 0.4 V를 지나는 시각.'],
        caption:['Read the delay between the dashed verticals at half supply. The width of either edge is a different measurement.','두 신호가 각각 전원 전압의 절반을 지나는 시각을 세로 점선으로 표시했습니다. 두 점선 사이의 간격이 delay입니다.'],draw:()=>transient(20,5).waveform},
        {alt:['Drain voltage versus gate voltage, starting at upper left.','왼쪽 위에서 출발하는 NMOS의 gate 전압과 drain 전압 궤적.'],
caption:['For an 80 ps input ramp and 5 fF, the blue path starts at the orange dot. The dashed line gives the settled output, the purple dot its midpoint. Red dots are DC test biases.','입력 상승 시간은 80 ps, load는 5 fF입니다. 주황색 점에서 출발하는 파란 선이 실제로 거치는 동작점입니다. 점선은 VTC, 보라색 점은 VTC의 중간점입니다. 빨간 점 두 개는 DC 전류를 재는 조건입니다.'],draw:()=>transient(80,5).bias}],
      title:['Watch the operating point move','입력 속도에 따라 달라지는 동작점'],
      lead:['Pin a fast edge, then slow the input down. Does the output reach half supply at the same gate voltage?','빠른 입력 조건을 저장한 뒤 입력을 천천히 올려 보세요. 출력이 절반으로 떨어질 때의 gate 전압이 어떻게 바뀌나요?'],
      controls:[['r','Full input ramp','입력 상승 시간',2,80,2,20,'ps'],['c','Load','Load',2,10,.5,5,'fF']],
      render:({r,c},ko)=>{
        const {waveform,bias,cross,area,avg}=transient(r,c);
        return {charts:[waveform,area,bias],readout:'tPHL = '+(cross-r/2).toFixed(2)+' ps · VGS @ Vout = 0.4 V: '+(.8*Math.min(1,cross/r)).toFixed(3)+' V · Iavg = '+avg.toFixed(1)+' µA',
          note:ko?'가운데 그래프에서 색칠한 면적이 빠져나간 전하량입니다. 마지막 그래프는 같은 시각의 두 전압을 짝지어 그렸습니다. 적분 간격은 0.02 ps입니다.':'Shading marks the charge removed between crossings. The last plot pairs voltages from the same instant. Integration step: 0.02 ps.'};
      }
    },
    '04':{
      diagrams:[{alt:['Charge changes on opposite plates as the drain falls at fixed gate voltage.','Gate 전압이 일정할 때 drain 전압이 내려가면서 양쪽 전극의 전하가 변하는 모습.'],
        caption:['The signs mark changes, not absolute charges. Only the coupling branch draws current when the gate voltage is fixed.','부호는 각 전극의 전하가 얼마나 늘고 줄었는지 나타냅니다. Gate 전압이 일정하므로 1 fF 쪽에는 전류가 흐르지 않습니다.'],draw:charge},
        {alt:['A slice at x = 0.75 L contributes 25% of its charge to the source and 75% to the drain.','x = 0.75 L인 구간의 전하를 source에 25%, drain에 75% 배정합니다.'],
        caption:['The red mark locates the slice. The bar below divides its charge: the drain gets x/L and the source gets the rest. The blue profile shows charge density, not physical thickness.','빨간색으로 표시한 구간의 전하 중 x/L만큼은 drain에, 나머지는 source에 배정합니다. 아래 막대는 그 비율입니다. 위쪽 파란 영역의 두께는 실제 두께가 아니라 전하 밀도를 나타냅니다.'],draw:partition}],
      title:['Separate the two edges','Drain 전압이 뒤늦게 바뀌면 gate 전류는 어떻게 될까요?'],
      lead:['Compare a falling drain with a rising one. Then move the drain edge 20 ps later.','Drain 전압이 내려갈 때와 올라갈 때를 비교한 뒤 drain 전압이 변하는 시점을 20 ps 늦춰 보세요.'],
      controls:[['s','Drain swing','Drain 전압 변화',-.8,.8,.1,-.8,'V'],['d','Drain offset','Drain 시작 시각 차이',-20,20,1,0,'ps'],['k','Coupling C','Coupling C',.1,1,.1,.5,'fF']],
      render:({s,d,k},ko)=>{
        const ramp=t=>Math.max(0,Math.min(1,(t-30)/20)),g=t=>.8*ramp(t),z=t=>Math.max(-s,0)+s*ramp(t-d),q=t=>g(t)+k*(g(t)-s*ramp(t-d));
        const a={x:[0,80],xlabel:'Time (ps)'},ts=s===0?[0,30,50,80]:[...new Set([0,30+d,30,50,50+d,80])].sort((a,b)=>a-b),p=[];
        for(let j=1;j<ts.length;j++){
          const l=ts[j-1],r=ts[j],i=1000*(q(r)-q(l))/(r-l);
          p.push([l,i],[r,i]);
        }
        const interval=Math.abs(d), overlap=20-interval;
        const drainOnly=+(50*k*Math.abs(s)).toFixed(2); // µA, when the gate is held fixed
        const inactive=s===0?'d':s===.8 && d===0?'k':null;
        let why;
        if(inactive==='d') why=['The drain voltage is constant, so there is no drain edge to shift. The driver charges both capacitors.','Drain 전압이 일정해서 시작 시각을 바꿔도 파형이 같습니다. Driver가 두 capacitor를 모두 충전합니다.'];
        else if(inactive==='k') why=['Gate and drain rise together at the same rate. The voltage across the coupling capacitor stays zero, so its capacitance has no effect on the current.','Gate와 drain 전압이 동시에 같은 속도로 올라갑니다. Coupling capacitor 양단의 전압이 계속 0 V라서 capacitance를 바꿔도 전류는 같습니다.'];
        else if(s>0 && interval>0) why=[
          'For '+interval+' ps only the drain rises. The gate current is −'+drainOnly+' µA: charge flows back to the driver. Subtract the pink area below zero from the blue area above it to get the net charge delivered.',
          'Drain 전압만 올라가는 '+interval+' ps 동안 gate 전류는 −'+drainOnly+' µA입니다. 이때 전하가 driver로 되돌아갑니다. 파란색 면적에서 0 아래의 분홍색 면적을 빼면 gate 전하의 변화량을 구할 수 있습니다.'];
        else if(s>0) why=['The drain rises more slowly than the gate. Only the difference in their slopes drives current through the coupling branch.','Drain 전압이 gate 전압보다 느리게 올라갑니다. 두 전압의 기울기 차이에 비례해 coupling 쪽에 전류가 흐릅니다.'];
        else if(overlap===0) why=['The two edges no longer overlap. The falling drain draws '+drainOnly+' µA from the gate driver in a separate interval. Separating the edges reduces the peak, not the net charge.','두 전압이 변하는 시간이 겹치지 않습니다. Drain 전압이 내려갈 때는 driver에서 '+drainOnly+' µA가 따로 흐릅니다. 두 구간을 분리하면 최대 전류는 줄지만 총전하량은 같습니다.'];
        else why=['For '+overlap+' ps the gate rises while the drain falls. The falling drain adds '+drainOnly+' µA to the current drawn from the driver during that interval.','두 전압이 '+overlap+' ps 동안 서로 반대 방향으로 변합니다. 그동안 driver는 drain 전압이 일정할 때보다 '+drainOnly+' µA를 더 공급합니다.'];
        return {inactive,charts:[plot({...a,y:[-.05,.85],yticks:axis,ylabel:'Voltage (V)',series:[{name:'Gate',points:curve(0,80,g,80),color:blue,width:5},{name:'Drain',points:curve(0,80,z,80),color:orange,dash:'7 4'}]}),
          plot({...a,height:390,y:[-52,132],yticks:[-40,-20,0,40,80,120],ylabel:'Gate current (µA)',series:[
            {points:p.map(([t,i])=>[t,Math.min(i,0)]),shade:'#f9cbd9',width:0},
            {points:p.map(([t,i])=>[t,Math.max(i,0)]),shade:'#e1eff9',width:0},
            {name:'Total current',points:p,color:red}]}),
          plot({...a,y:[-.9,2.5],yticks:[-.8,0,.8,1.6,2.4],ylabel:'Gate charge change (fC)',series:[{name:'Total',points:ts.map(t=>[t,q(t)]),color:blue,width:5},{name:'Coupling only',points:ts.map(t=>[t,q(t)-g(t)]),color:orange,dash:'7 4'}]})],
          readout:'ΔQg = '+q(80).toFixed(2)+' fC · Imax = '+Math.max(...p.map(v=>v[1])).toFixed(1)+' µA',
          note:why[ko?1:0]};
      }
    }
  };
};
