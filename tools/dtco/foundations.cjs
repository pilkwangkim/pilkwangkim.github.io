'use strict';
module.exports = ({svg,plot,line,arrow,rect,circle,path,text,curve,poly,logic,palette})=>{
  const {ink,muted,orange,red,violet,blue,paper,grid}=palette;
  const H=(x,y,s,c=ink,size=19)=>text(x,y,s,size,c,'middle',650);
  const symbol=(x,y,s,sub,c=ink)=>text(x,y,s,22,c,'start',600)+text(x+(s==='I'?7:16),y+6,sub,16,c,'start',600);
  const ground=(x,y)=>line(x-16,y,x+16,y)+line(x-10,y+6,x+10,y+6)+line(x-4,y+12,x+4,y+12);
  const cap=(x,y1,y2,c=blue)=>{
    const y=(y1+y2)/2;
    return line(x,y1,x,y-6)+line(x-22,y-6,x+22,y-6,c,4)+line(x-22,y+6,x+22,y+6,c,4)+line(x,y+6,x,y2)+ground(x,y2);
  };
  function fanout(y,buf){
    // Same endpoint locations. The color changes at the buffer terminals, not mid-wire.
    const first=blue,next=buf?orange:first,tee=329;
    const tri=(x,c)=>path('M'+x+' '+(y-24)+' l43 24 -43 24 Z',c,2.6,c===blue?'#dfedfb':'#ffe9cc');
    let b=text(18,y-80,buf?'(b)  With a buffer':'(a)  Direct drive',21,ink,'start',650)
      +H(58,y-36,'Driver',blue)+line(16,y,37,y,ink,2.3)+tri(37,blue);
    if(buf)b+=line(80,y,211,y,first,4)+tri(211,orange)+H(232,y-36,'Buffer',orange)
      +line(254,y,tee,y,next,4)+H(173,y+64,'Wire + input: 1 fF',blue,18);
    else b+=line(80,y,tee,y,first,4)+H(173,y+64,'All wiring: 2 fF',blue,18);
    b+=line(tee,y-56,tee,y+56,next,3.5);
    for(const i of [-1,0,1]){
      const v=y+i*56;
      b+=line(tee,v,393,v,next,3.5)
        +path('M393 '+(v-17)+' l31 17 -31 17 Z',ink,2.1,'#f1f5f8')+circle(429,v,5,paper,ink,2)
        +line(434,v,451,v,muted,2.2)+text(471,v+6,'1 fF',19,ink,'start',600);
    }
    return b+circle(tee,y,5.5,next)+text(532,y-82,'Gate inputs',18,muted,'end',600);
  }
  const ids=(u,v,b=1)=>{const d=Math.min(Math.max(0,u),v);return 1000*b*(u*d-d*d/2)*(1+.05*v)};
  function dc(x,b=1) {
    let l=0,r=.8;
    for(let i=0;i<60;i++){
      const y=(l+r)/2;
      if(ids(.55-x,.8-y,b)>ids(x-.25,y))l=y;else r=y;
    }
    return (l+r)/2;
  }
  const axis=[0,.2,.4,.6,.8];
  // Match the symmetric inverter and the bisection in the article. The plot
  // sampling interval is not a tolerance for the two slope crossings.
  function noiseLimits(){
    const slope=(v,h=1e-6)=>(dc(v+h)-dc(v-h))/(2*h);
    const edge=(lo,hi)=>{
      for(let i=0;i<45;i++){
        const mid=(lo+hi)/2;
        if((slope(lo)<-1)===(slope(mid)<-1))lo=mid;
        else hi=mid;
      }
      return (lo+hi)/2;
    };
    const il=edge(.01,.4),ih=edge(.4,.79);
    return {il,ih,ol:dc(ih),oh:dc(il)};
  }
  function vtc(b,x,limits){
    const F=t=>dc(t,b);
    const z=curve(0,.8,F,640),dots=[{x,y:F(x),color:red,r:6}];
    const guides=limits?[limits.il,limits.ih].map((u,i)=>{
      const v=F(u);
      dots.push({x:u,y:v,color:orange});
      return {name:i?'':'Slope = −1',color:orange,points:[[u,0],[u,v]],markerOnly:true,dash:'4 4',width:1.8};
    }):[];
    return plot({x:[0,.8],y:[0,.8],xticks:axis,yticks:axis,xlabel:'Input (V)',ylabel:'Output (V)',height:380,
      series:[{name:'DC output',points:z,color:blue},{name:'Output = input',points:[[0,0],[.8,.8]],color:muted,dash:'6 5',width:2},
      ...guides,...(limits?[{name:'Test input: '+x+' V',color:red,points:[],markerOnly:true}]:[])],dots});
  }
  function cmos(){
    let b=line(81,166,171,166)+line(171,88,171,244)+circle(171,166,4)+H(49,172,'Input')
      +symbol(255,24,'V','DD')+line(250,37,306,37)+line(278,37,278,66)+line(278,110,278,222)+line(278,266,278,298)+ground(278,298)
      +line(278,166,478,166)+circle(278,166,5)+H(464,149,'Output')+cap(478,166,298)+symbol(405,239,'C','L',blue);
    for (const p of [true,false]) {
      const y=p?88:244,c=p?orange:blue;
      b+=line(171,y,p?214:230,y)+line(230,y-24,230,y+24,c,3)+line(242,y-28,242,y+28,c,5)+line(242,y-22,278,y-22,c,3)+line(242,y+22,278,y+22,c,3)
        +H(109,y+6,p?'PMOS':'NMOS',c)+arrow(310,y-20,310,y+20,c,3)+symbol(328,y+5,'I',p?'p':'n',c);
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
    const supply=(x,c)=>line(x,122,x,215,ink,2.5)+circle(x,242,27,paper,ink,2.4)
      +H(x,239,'+',c,22)+H(x,261,'−',c,22)+line(x,269,x,299)+ground(x,299);
    let b=H(88,32,'Gate held fixed',blue,20)+H(469,32,'Drain falls',orange,20)
      +H(88,62,'ΔV = 0 V',blue)+H(469,62,'ΔV = −0.8 V',orange)
      +supply(59,blue)+supply(500,orange)
      +line(59,122,298,122,blue,2.8)+line(334,122,500,122,orange,2.8)
      +rect(295,76,7,92,blue,'none')+rect(330,76,7,92,orange,'none')
      +circle(179,122,5,blue)+cap(179,122,299,blue)
      +H(226,217,'1 fF',blue,18)+H(316,54,'0.5 fF')
      +arrow(74,102,150,102,blue,2.8)+arrow(418,102,488,102,orange,2.8);
    for(const y of [101,154])b+=H(281,y,'+',blue,20)+H(352,y,'−',orange,20);
    return svg(388,b+line(20,332,540,332,grid,1.4)+H(144,367,'ΔQg = +0.4 fC',blue,21)+H(411,367,'ΔQd = −0.4 fC',orange,21));
  }
  function driver(){
    const node=90, ref=258;
    let b=rect(15,14,303,284,'#edf4fa','none')
      +H(167,46,'Driver',blue,21)+H(431,46,'Wire + gates',orange,21)
      +line(85,node,442,node,ink,2.8)
      +H(371,78,'Output')
      +cap(229,node,ref,blue)+symbol(262,181,'C','i',blue)+cap(442,node,ref,orange)
      +symbol(478,181,'C','L',orange)
      +line(85,node,85,144)+circle(85,174,30,paper,ink,2.6)
      +arrow(85,155,85,193,red,3.3)+line(85,204,85,ref)+ground(85,ref)+H(38,181,'I',red,23);
    for(const x of [85,229,442])b+=circle(x,node,5,ink);
    for(const [x,c] of [[229,blue],[442,orange]]) b+=H(x+30,150,'+',c,20)+H(x+30,210,'−',c,20);
    return svg(312,b);
  }
  function partition(){
    // Register the slice against its two weights on the same longitudinal axis.
    const s=110,d=450,f=.75,x=s+f*(d-s),Y=w=>382-168*w;
    let b=rect(16,94,528,85,'#f1f5f8','#9bb1c1')
      +path('M16 94 H110 V126 Q110 148 88 148 H16 Z',orange,1.5,'#ffe6c9')
      +path('M544 94 H450 V126 Q450 148 472 148 H544 Z',blue,1.5,'#dbeafa')
      +rect(s,48,d-s,36,'#3c5268','none')+H(280,73,'Gate',paper,20)
      +rect(s,84,d-s,10,'#ece2fa','#9076ad',0,1.2)
      +rect(s,95,d-s,8,'#7a99b4','none')+rect(x-5,94,10,11,red,'none')
      +H(63,127,'Source',orange)+H(498,127,'Drain',blue)
      +H(280,162,'Body',muted,18)
      +path('M157 101 L182 128 H216',muted,1.4)+text(221,135,'Channel',18,ink,'start')
      +path('M450 89 H466 V24 H436','#725094',1.6)+H(403,30,'Oxide','#725094',18);
    for(const p of [63,280,497]) {
      const h=p===280?48:94;
      b+=rect(p-10,28,20,h-28,'#bfccd7',muted,0,1.3)+rect(p-26,14,52,14,muted,'none');
    }
    b+='<g transform="translate(0 10)">';
    for(const w of [0,.25,.5,.75,1]){
      b+=line(s,Y(w),d,Y(w),grid,1.25)+text(94,Y(w)+6,100*w+'%',18,muted,'end');
    }
    b+=line(s,169,s,Y(0),muted,1.4)+line(d,169,d,Y(0),muted,1.4)
      +line(x,95,x,Y(0),red,2,'6 5')+line(s,Y(0),d,Y(1),blue,4)
      +line(s,Y(1),d,Y(0),orange,4,'8 4')+circle(x,Y(f),7,blue,paper,2)
      +circle(x,Y(1-f),7,orange,paper,2)+H(411,Y(f)+20,'75%',blue,19)+H(411,Y(1-f)-10,'25%',orange,19)
      +H(s,407,'0')+H(d,407,'L')+H(x,407,'0.75 L',red)
      +line(34,441,69,441,orange,4,'8 4')+text(79,447,'Source: 1 − x/L',19,orange,'start',600)
      +line(319,441,354,441,blue,4)+text(364,447,'Drain: x/L',19,blue,'start',600);
    return svg(475,b+'</g>');
  }
  return {
    '01': {
      diagrams:[{alt:['A driver discharges two parallel capacitances.','Driver가 병렬로 연결된 두 capacitor를 방전시키는 회로.'],
        caption:['The same output voltage appears across the driver’s own capacitance and the added load. Current removes charge from both.','Driver 자체의 capacitance와 외부 load에 같은 전압이 걸립니다. 출력 전압이 내려가려면 양쪽 모두에서 전하가 빠져나가야 합니다.'],
        draw:driver},
      {alt:['One driver feeds three gates directly, then through a buffer.','Gate 세 개를 직접 구동할 때와 buffer를 거칠 때의 연결.'],
        caption:['Blue marks what the driver must charge. In (a) the wire and three inputs add up to 5 fF. In (b) only a short wire and the buffer input remain on the first node, 1 fF in all. The buffer drives the orange network.','파란색은 원래 driver가 충전하는 구간입니다. (a)에서는 배선과 세 입력을 합쳐 5 fF, (b)에서는 짧은 배선과 buffer 입력을 합쳐 1 fF입니다. 주황색 구간은 buffer가 구동합니다.'],
        draw:()=>svg(407,fanout(109,false)+line(18,202,542,202,grid,1.5)+fanout(311,true))}],
      title:['Where does B pull ahead?','어떤 load에서 B가 더 빠를까요?'],
      lead:['Find the zero of B minus A. Then increase B’s own capacitance and follow the crossing.','아래 그래프에서 두 시간이 같아지는 지점을 찾아보세요. B의 내부 capacitance를 늘리면 그 지점이 어디로 이동할까요?'],
      controls:[['c','Added load','외부 load',0,8,.1,1,'fF'],['i','B current','B 전류',100,125,1,110,'µA'],['b','B internal C','B 자체 capacitance',1,1.6,.05,1.3,'fF']],
      sharedY:true,
      render:(input,ko,other=input)=>{
        const {c,i,b}=input;
        const a=x=>4*(1+x),z=x=>400*(b+x)/i,d=x=>z(x)-a(x),g={x:[0,8],xlabel:'Added load (fF)'};
        // The difference is nonincreasing on the allowed current range. Keep
        // zero visible even when parallel lines leave a constant offset.
        const edges=[input,other].map(({b,i})=>[400*(b+8)/i-36,400*b/i-4]);
        const range=[Math.floor(Math.min(-1,...edges.map(e=>e[0]))),Math.ceil(Math.max(1,...edges.map(e=>e[1])))];
        return {charts:[plot({...g,y:[0,40],ylabel:'Time to half supply (ps)',series:[{name:'A',points:curve(0,8,a),color:blue},{name:'B',points:curve(0,8,z),color:orange,dash:'8 4'}],dots:[{x:c,y:a(c),color:blue},{x:c,y:z(c),color:orange}]}),
        plot({...g,y:range,ylabel:'Time difference (ps) · B faster below 0',series:[{points:[[0,0],[8,0]],color:muted,width:1.5,dash:'5 5'},{name:'B − A',points:curve(0,8,d),color:red}],dots:[{x:c,y:d(c),color:red,r:7}]})],
        readout:'A: '+a(c).toFixed(2)+' ps · B: '+z(c).toFixed(2)+' ps · Δ = '+d(c).toFixed(2)+' ps',
        note:ko?'차이가 음수이면 B가 더 빠릅니다. 전류가 같으면 두 직선의 기울기도 같습니다.':'Below zero, B is faster. Equal currents give equal slopes.'};
      }
    },
    '02':{
      noiseLimits,
      diagrams:[{alt:['PMOS above NMOS with shared input and output capacitor.','입력은 두 gate에, 출력은 두 drain과 capacitor에 연결한 CMOS inverter.'],
        caption:['Positive current through the PMOS charges the node; positive current through the NMOS discharges it. The circle identifies the PMOS gate.','PMOS를 거쳐 들어온 전류는 출력 쪽 capacitor를 충전하고, NMOS로 빠져나가는 전류는 방전시킵니다. Gate의 작은 원은 PMOS를 표시합니다.'],draw:cmos},
      {alt:['A falling transfer curve with two points of slope −1 and a test input of 0.65 V.','VTC에서 기울기가 −1인 두 점과 0.65 V를 입력했을 때의 출력.'],
        caption:['Between the orange dots the output changes more than the input. At the red dot, a 0.65 V input already gives a 0 V output in this model.','주황색 두 점 사이에서는 입력보다 출력 전압의 변화 폭이 더 큽니다. 빨간 점을 보세요. 이 모델에서는 입력이 0.65 V만 돼도 출력은 0 V입니다.'],draw:()=>vtc(1,.65,noiseLimits())}],
      title:['Balance the currents','두 전류가 같아지는 출력 전압 찾기'],
      lead:['Start at 0.40 V. Change only the PMOS strength. Where does the red dot move on each plot?','입력을 0.40 V로 두고 PMOS의 전류 구동 능력만 바꿔 보세요. 두 그래프의 빨간 점은 각각 어디로 움직일까요?'],
      controls:[['x','Input','입력 전압',0,.8,.005,.4,'V'],['b','PMOS / NMOS β','PMOS / NMOS β',.5,1.5,.05,1,'×']],
      sharedY:true,
      render:(input,ko,other=input)=>{
        const {x,b}=input,n=y=>ids(x-.25,y),p=y=>ids(.55-x,.8-y,b),y=dc(x,b);
        // The NMOS current peaks at Vout = VDD, the PMOS current at Vout = 0.
        // Use a few linear ranges, shared by both curves and any pinned case.
        const peak=({x,b})=>Math.max(ids(x-.25,.8),ids(.55-x,.8,b));
        const max=Math.max(peak(input),peak(other));
        const top=[10,15,20,25,30,40,50,60,80,100,125,150,200,250].find(v=>v>=max);
        const graph=plot({x:[0,.8],y:[0,top],xticks:axis,yticks:[0,1,2,3,4,5].map(i=>top*i/5),height:380,
          xlabel:'Trial output (V)',ylabel:'Current (µA)  ·  0–'+top,
          series:[{name:'NMOS',points:curve(0,.8,n,240),color:blue},{name:'PMOS',points:curve(0,.8,p,240),color:orange,dash:'8 4'},
            {color:red,width:1.7,dash:'4 4',points:[[y,0],[y,n(y)]]}],
          dots:[{x:y,y:n(y),color:red,r:6}]});
        return {charts:[graph,vtc(b,x)],readout:'Vout = '+y.toFixed(4)+' V · I = '+n(y).toFixed(3)+' µA',
          note:ko?'위 그래프에서 두 전류가 같을 때의 출력 전압을 가로축에서 읽어 보세요. 아래 그래프에서는 같은 값을 세로축에 표시합니다.':'Read the output voltage at the intersection on the horizontal axis. The same voltage appears on the vertical axis below.'};
      }
    },
    '03':{
      diagrams:[{alt:['Input and output crossings for a 20 ps ramp driving 5 fF, measured at 0.4 V.','20 ps 동안 입력이 상승할 때 5 fF load에서 두 전압이 0.4 V를 지나는 시각.'],
        caption:['Read the delay between the dashed verticals at half supply. The width of either edge is a different measurement.','두 신호가 각각 전원 전압의 절반을 지나는 시각을 세로 점선으로 표시했습니다. 두 점선 사이의 간격이 delay입니다.'],draw:()=>transient(20,5).waveform},
        {alt:['The transient starts at the upper left, bends to the right of the DC curve and falls vertically at 0.8 V on the gate.','왼쪽 위에서 출발한 파란 선이 VTC 오른쪽으로 휘어지다가 gate 전압이 0.8 V가 되면 수직으로 내려갑니다.'],
        caption:['With an 80 ps ramp and a 5 fF load, the switching path starts at the orange dot. The dashed VTC passes through the purple switching point. The red dots mark two fixed DC test biases.','입력 상승 시간은 80 ps, load는 5 fF입니다. 파란 선은 주황색 점에서 출발합니다. 점선은 VTC, 보라색 점은 switching point입니다. 빨간 점 두 개는 DC 전류를 잴 때 쓰는 전압 조합입니다.'],draw:()=>transient(80,5).bias}],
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
        caption:['The signs next to the plates mark changes, not absolute charges. The arrows indicate conventional current during the fall. Only the coupling branch draws current when the gate voltage is fixed.','전극 옆의 부호는 전하량의 변화, 화살표는 drain 전압이 내려가는 동안의 전류 방향입니다. Gate 전압이 일정하므로 1 fF 쪽에는 전류가 흐르지 않습니다.'],draw:charge},
        {alt:['A slice at x = 0.75 L contributes 25% of its charge to the source and 75% to the drain.','x = 0.75 L인 구간의 전하를 source에 25%, drain에 75% 배정합니다.'],
        caption:['Follow the red line from the channel slice down to the two weights. At three quarters of the channel length, the drain weight is three times the source weight.','Channel에서 빨간 점선을 따라 아래로 내려가 보세요. 두 직선과 만나는 지점의 값을 읽어서 이 구간의 전하를 drain 쪽에 75%, source 쪽에 25%씩 배정합니다.'],draw:partition}],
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
        return {inactive,charts:[plot({...a,y:[0,.8],yticks:axis,ylabel:'Voltage (V)',series:[{name:'Gate',points:curve(0,80,g,80),color:blue,width:5},{name:'Drain',points:curve(0,80,z,80),color:orange,dash:'7 4'}]}),
          plot({...a,height:390,y:[-40,120],yticks:[-40,0,40,80,120],ylabel:'Gate current (µA)',series:[
            {points:p.map(([t,i])=>[t,Math.min(i,0)]),shade:'#f9cbd9',width:0},
            {points:p.map(([t,i])=>[t,Math.max(i,0)]),shade:'#e1eff9',width:0},
            {name:'Total current',points:p,color:red}]}),
          plot({...a,y:[-.8,2.4],yticks:[-.8,0,.8,1.6,2.4],ylabel:'Gate charge change (fC)',series:[{name:'Total',points:ts.map(t=>[t,q(t)]),color:blue,width:5},{name:'Coupling only',points:ts.map(t=>[t,q(t)-g(t)]),color:orange,dash:'7 4'}]})],
          readout:'ΔQg = '+q(80).toFixed(2)+' fC · Imax = '+Math.max(...p.map(v=>v[1])).toFixed(1)+' µA',
          note:why[ko?1:0]};
      }
    }
  };
};
