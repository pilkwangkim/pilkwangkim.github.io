'use strict';
module.exports = ({svg,plot,line,arrow,rect,circle,path,text,curve,poly,logic,palette,difference}) => {
  const {blue,orange,red,violet,ink,muted,grid,paper}=palette;
  const sky='#edf4fa', peach='#fff2e4', rose='#fbe5ec';
  const bold=(x,y,t,c=ink,s=19)=>text(x,y,t,s,c,'middle',650);
  const head=(x,y,t)=>text(x,y,t,21,ink,'start',650);
  const label=(x,y,t,c=ink,s=19)=>text(x,y,t,s,c,'start',600);
  const ground=(x,y)=>line(x-16,y,x+16,y)+line(x-10,y+6,x+10,y+6)+line(x-4,y+12,x+4,y+12);
  const cap=(x,y,c=ink)=>line(x-21,y-5,x+21,y-5,c,3)+line(x-21,y+5,x+21,y+5,c,3);
  const junction=(x,y,c=ink)=>circle(x,y,4.5,c);
  const port=(x,y,c=ink)=>circle(x,y,4.5,paper,c,2.4);
  const rail=(x,y,c=ink)=>line(x-17,y,x+17,y,c,3);
  const resistor=(x,y,c=ink,vertical=false)=>'<g transform="translate('+x+' '+y+') rotate('+(vertical?90:0)+')">'
    +path('M-36 0 H-30 L-25 -10 -15 10 -5 -10 5 10 15 -10 25 10 30 0 H36',c,2.8)+'</g>';
  // Three-terminal digital symbols. The source/drain leads end at y ± 22;
  // both gate types have the same input anchor, including the PMOS bubble.
  function mos(x,y,p,c,gate=ink) {
    const w=c===muted?2.2:3.3;
    return path('M'+x+' '+(y-22)+' h-15 M'+x+' '+(y+22)+' h-15',c,w)
      +line(x-15,y-27,x-15,y+27,c,w)
      +line(x-24,y-22,x-24,y+22,gate,2.8)
      +line(x-50,y,x-24,y,gate,2.4)
      +(p?circle(x-30,y,5.8,paper,gate,2.3):'');
  }
  function inverter(x,y,w,col) {
    const h=w*.55;
    return path('M'+x+' '+(y-h)+' L'+(x+w)+' '+y+' L'+x+' '+(y+h)+' Z',col,2.5,col===orange?peach:sky)
      +circle(x+w+6,y,6,paper,col,2.5);
  }
  function effortBar(s,H,y,factor) {
    const a=1+s, b=1+H/s, x=86, w=a*factor;
    return bold(45,y+6,'×'+s)
      +rect(x,y-16,384,32,'#f0f4f8','none')
      +rect(x,y-16,w,32,blue,'none')+rect(x+w,y-16,b*factor,32,orange,'none')
      +(w>38?bold(x+w/2,y+6,+a.toFixed(1),paper,17):'')
      +(b*factor>38?bold(x+w+b*factor/2,y+6,+b.toFixed(1),paper,17):'')
      +bold(510,y+6,+(a+b).toFixed(1),ink,18);
  }
  function network(x,nand) {
    // A = 1, B = 0. Highlight only the complete supply / ground path;
    // NA in the NAND and PB in the NOR are gated on but not on that path.
    const c=nand?orange:blue, high=nand, y=249;
    const source=nand?orange:ink, sink=nand?ink:blue;
    let b=head(x-122,32,nand?'(a) NAND2':'(b) NOR2')+text(x+120,32,'A = 1, B = 0',18,muted,'end')
      +bold(x,74,'VDD',source,18)+rail(x,84,source)
      +line(x,84,x,101,source,2.8)+line(x,397,x,417,sink,2.8)+ground(x,417);
    for(const p of [true,false]){
      const top=p?101:y, bottom=p?y:397, mid=(top+bottom)/2;
      const w=p?(nand?2:4):(nand?2:1);
      const device=(u,v,k,active)=>{
        const on=p?k==='B':k==='A', tone=active?c:on?ink:muted;
        return mos(u,v,p,tone,on?ink:muted)
          +bold(u-62,v+6,k,ink,18)
          +label(u+7,v-3,(p?'P':'N')+k,tone,18)+label(u+7,v+19,'×'+w,tone,18);
      };
      if(nand===p){
        const left=x-53,right=x+65,upper=top+18,lower=bottom-18;
        const run=p?right:left, off=p?left:right;
        b+=path('M'+x+' '+upper+' H'+off+' V'+(mid-22)+' M'+off+' '+(mid+22)+' V'+lower+' H'+x,muted,2.2)
          +path('M'+x+' '+top+' V'+upper+' H'+run+' V'+(mid-22)+' M'+run+' '+(mid+22)+' V'+lower+' H'+x+' V'+bottom,c,3.5)
          +junction(x,upper,c)+junction(x,lower,c)
          +device(left,mid,'A',!p)+device(right,mid,'B',p);
      }else{
        b+=line(x,top,x,mid-57,ink,2.4)+line(x,mid-13,x,mid+13,ink,2.4)
          +line(x,mid+57,x,bottom,ink,2.4)+device(x,mid-35,'A',false)+device(x,mid+35,'B',false);
      }
    }
    return b+line(x,y,x+49,y,c,3.5)+junction(x,y,c)+port(x+49,y,c)
      +label(x+62,y+7,high?'Y = 1':'Y = 0',c,20)
      +bold(x,469,nand?'Width at A: 2 + 2 = 4':'Width at A: 4 + 1 = 5',ink,19);
  }
  function bufferSizing(){
    const edge=(x,up,c)=>path('M'+(x-20)+' '+(up?83:63)+' h17 v'+(up?-20:20)+' h23',c,2.7);
    const row=(s,i)=>effortBar(s,64,284+48*i,384/22);
    return svg(410,head(18,29,'(a) Enable rises')
      +text(538,29,'Second stage sized by s',19,muted,'end')
      +edge(43,true,ink)+edge(214,false,blue)+edge(408,true,orange)
      +line(23,117,80,117,ink,2.5)+port(23,117)
      +inverter(80,117,51,blue)+line(143,117,284,117,blue,3)
      +inverter(284,117,74,orange)+line(370,117,482,117,orange,3)
      +path('M482 117 V147',orange,3)+cap(482,152,orange)+line(482,157,482,174)+ground(482,174)
      +bold(106,185,'×1',blue,21)+bold(321,185,'×s',orange,21)
      +bold(210,152,'s C',blue,21)+bold(232,157,'0',blue,16)
      +bold(478,80,'64 C',orange,21)+bold(506,85,'0',orange,16)
      +line(16,209,544,209,grid,1.5)+head(18,241,'(b) Delay')
      +rect(153,225,18,16,blue,'none')+label(180,240,'Stage 1',blue)
      +rect(305,225,18,16,orange,'none')+label(332,240,'Stage 2',orange)
      +bold(510,240,'Total (τ)',muted,18)
      +[4,8,16].map(row).join(''));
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
    b+=rect(48,40,X(events[0][1][0])-48,40*n,'#ffead3','none')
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
    const overview=plot({x:[0,.83],y:[-.4,.9],xlabel:'Trial voltage (V)',ylabel:'Current residual (mA)',height:376,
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
        alt:['A rising enable signal discharges the second inverter input before the output rises. The 8× inverter gives the shortest delay of the three sizes.','Enable 신호가 high로 바뀌면 두 번째 inverter의 입력 전압이 내려가고 뒤이어 출력 전압이 올라갑니다. 세 후보 중에서는 8배 크기일 때 delay가 가장 짧습니다.'],
        caption:['The first stage discharges the second stage’s input, s C₀. The second stage charges the fixed load of 64 C₀. At s = 8 each takes 9τ, for a total of 18τ.','첫 번째 inverter는 두 번째 inverter의 입력(s C₀)을 방전하고, 두 번째 inverter는 맨 끝의 load(64 C₀)를 충전합니다. s = 8이면 두 단계에 각각 9τ씩, 총 18τ가 걸립니다.'],
        draw:bufferSizing
      },{
        alt:['With A high and B low, PB connects the NAND output to VDD and NA connects the NOR output to ground. Widths are marked beside each transistor.','A가 high이고 B가 low일 때 NAND의 출력은 PB를 통해 VDD에, NOR의 출력은 NA를 통해 ground에 연결됩니다. 소자 옆 숫자는 상대적인 폭입니다.'],
        caption:['For A = 1 and B = 0, orange traces the path to VDD and blue the path to ground. A gate bubble marks a PMOS. Input A controls PA and NA; their combined widths are 4 in the NAND and 5 in the NOR, in units of the reference NMOS width.','A = 1, B = 0일 때 주황색은 출력에서 VDD로, 파란색은 출력에서 ground로 이어지는 경로입니다. Gate에 작은 원이 붙은 쪽이 PMOS입니다. 기준 NMOS의 폭을 1로 놓고 입력 A가 제어하는 PA와 NA의 폭을 더하면 NAND는 4, NOR는 5입니다.'],
        draw:()=>svg(489,network(140,true)+network(420,false)+line(280,15,280,476,grid,1.5)
          +line(18,444,542,444,grid,1.4))
      }],
      title:['Find the fastest second stage','두 번째 inverter를 얼마나 키우면 가장 빠를까?'],
      lead:['Change the size, then the load. The solid curve is the whole path; the bars split the selected delay between its two gates.','먼저 두 번째 inverter의 크기를 바꾼 뒤 load도 바꿔 보세요. 실선은 전체 delay, 막대는 선택한 크기에서 각 inverter의 delay를 나타냅니다.'],
      controls:[['s','Second size','두 번째 inverter 크기',2,24,1,8,'×'],['h','Load / C₀','Load / C₀',8,96,1,64,'']],
      render:({s,h},ko)=>{
        const f=x=>2+x+h/x, ideal=Math.sqrt(h), ans='D = '+f(s).toFixed(2)+' τ, '+(ko?'최적 크기 ':'Best size ')+ideal.toFixed(2)+'×';
        // Worst case is 2 + 2 + 96/2. Keep the first stage fixed on screen.
        const a=plot({x:[2,24],y:[0,52],xlabel:'Second size (×)',ylabel:'Delay (τ)',xticks:[2,4,8,12,16,20,24],yticks:[0,10,20,30,40,50],height:393,
          series:[{name:'Path',color:ink,points:curve(2,24,f)},{name:'Stage 1',color:blue,dash:'3 3',points:[[2,3],[24,25]]},
            {name:'Stage 2',color:orange,dash:'6 5',points:curve(2,24,x=>1+h/x)},
            {color:red,width:1.8,dash:'4 5',points:[[s,0],[s,f(s)]]}],
          dots:[{x:s,y:f(s),color:red,r:7},{x:ideal,y:f(ideal),color:violet,r:4}]});
        const scale=384/52;
        const ticks=[0,10,20,30,40,50].map(t=>line(86+t*scale,87,86+t*scale,94,muted,1.5)+text(86+t*scale,114,t,17,muted)).join('');
        return {charts:[a,svg(129,bold(155,25,'Stage 1: '+(1+s)+' τ',blue,18)+bold(360,25,'Stage 2: '+(+(1+h/s).toFixed(2))+' τ',orange,18)+text(510,25,'Total (τ)',17,muted)+effortBar(s,h,65,scale)+ticks)],
          readout:ans,note:ko?'빨간색은 선택한 크기, 보라색은 크기를 연속적으로 바꿀 수 있을 때의 최적값입니다. 두 번째 inverter의 delay만 보면 계속 줄어듭니다.':'Red marks your choice. Violet marks the continuous optimum. The second stage alone never shows a minimum here.'};
      }
    },
    '06': {
      diagrams:[{
        alt:['One rising edge at A produces falling edges at B, D and then A, with rises at C and E in between. A noninverting buffer drives the counter from A.','A에서 전압이 올라가면 B에서는 내려가고 C에서는 올라갑니다. D와 E를 거쳐 A로 돌아오면 이번에는 전압이 내려갑니다. A에 연결된 buffer가 counter를 구동합니다.'],
        caption:['The arrows above the gates show successive transitions, not simultaneous logic levels. A second trip brings A high again. The counter sees the buffer output; only the buffer input adds load to the ring at A.','Gate 위의 화살표는 한 시점의 논리값이 아니라 각 node의 전압이 차례로 어떻게 바뀌는지를 나타냅니다. 한 바퀴 더 돌면 A의 전압이 다시 올라갑니다. Counter는 buffer의 출력에 연결되므로 A에는 buffer의 입력만큼만 load가 추가됩니다.'],
        draw:()=>{
          const y=110, lane=194;
          let b=head(18,31,'(a) One trip around the ring')
            +path('M526 110 V194 H30 V110 H56',ink,2.7)
            +arrow(349,lane,254,lane,ink,2.7)+bold(293,177,'Feedback',muted,18);
          for(let i=0;i<5;i++){
            const x=56+96*i;
            b+=inverter(x,y,44,blue)+line(x+56,y,x+86,y,ink,2.7)
              +bold(x+72,75,'BCDEA'[i]+(i%2?' ↑':' ↓'),i%2?orange:blue,20);
            if(i<4)b+=line(x+86,y,x+96,y,ink,2.7);
          }
          b+=bold(34,75,'A ↑',orange,20)
            +path('M86 194 V313 H166',ink,2.7)+junction(86,194)
            +line(105,220,542,220,grid,1.5)+head(121,251,'(b) Count rising edges')
            +path('M166 279 L230 313 L166 347 Z',orange,2.8,peach)
            +arrow(230,313,333,313,orange,2.8)+bold(196,375,'Buffer',orange,19)
            +rect(333,276,188,74,sky,blue,2,2)+bold(427,375,'Counter',blue,19);
          for(let i=0;i<3;i++){
            const x=352+i*50;
            b+=path('M'+x+' 331 h11 v-23 h24 v23 h15',blue,2.4)
              +arrow(x+11,287,x+11,303,orange,2.6);
          }
          return svg(395,b);
        }
      },{
        alt:['Ten alternating transitions lead from A rising at zero to A falling at 48 ps and rising at 100 ps.','A의 rising edge부터 48 ps 뒤의 falling edge를 거쳐 100 ps 뒤에 다시 rising edge가 나타나는 과정.'],
        caption:['One round trip changes the logic level at A. A second trip restores it. Each section of the timeline ends at the named output transition.','한 바퀴 돌면 A의 논리값이 반대로 바뀌고, 두 바퀴를 돌아야 처음과 같아집니다. 각 막대는 다음 출력이 바뀌기까지 걸리는 시간입니다.'],
        draw:()=>{
          let b=bold(278,26,'One period at A (100 ps)');
          const X=t=>46+4.7*t;
          b+=rect(46,56,48*4.7,80,'#ffead3','none')+rect(X(48),56,52*4.7,80,'#e9f1f9','none');
          b+=logic([[26,127],[46,127],[46,65],[X(48),65],[X(48),127],[516,127],[516,65],[540,65]],127);
          b+=bold(X(24),107,'High (48 ps)',orange)+bold(X(74),93,'Low (52 ps)',blue);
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
      controls:[['n','Inverters','Inverter 개수',3,9,2,5,''],['drive','NMOS drive','NMOS 구동 능력',0.8,1.5,0.05,1,'×'],['load','Switched load','충방전할 load',0.75,1.25,0.01,1,'×']],
      render:({n,drive,load},ko)=>{
        const tf=8*load/drive,tr=12*load,T=n*(tf+tr),high=(T+tf-tr)/2;
        return {charts:[edgeTraces(n,tf,tr)],readout:'T = '+T.toFixed(2)+' ps, f = '+(1000/T).toFixed(2)+' GHz',
          note:ko?'A가 high인 시간은 '+high.toFixed(2)+' ps, low인 시간은 '+(T-high).toFixed(2)+' ps입니다. NMOS의 구동 능력을 높이면 falling delay만 줄어듭니다.':'A stays high for '+high.toFixed(2)+' ps and low for '+(T-high).toFixed(2)+' ps. A faster NMOS shortens only the falling delay.'};
      }
    },
    '07': {
      diagrams:[{
        alt:['Charging the 5 fF capacitor at 0.8 V draws 3.2 fJ. The triangular region under the capacitor voltage represents 1.6 fJ stored and then dissipated on discharge.','5 fF의 capacitor를 0.8 V까지 충전하는 데 전원이 3.2 fJ을 공급합니다. 그래프에서 직선 아래 삼각형의 면적은 충전할 때 저장했다가 방전할 때 열로 소모하는 1.6 fJ입니다.'],
        caption:['The arrows trace conventional current. In (a), the full rectangle is supply energy: the area above the sloping line is pull-up heat, and the area below is stored energy. In (b), the same lower triangle becomes pull-down heat as charge falls from 4 fC to zero.','화살표는 전류가 흐르는 방향입니다. (a)의 직사각형 전체가 전원에서 공급한 에너지입니다. 사선 위쪽은 충전할 때 열로 소모한 에너지이고 아래쪽은 capacitor에 저장한 에너지입니다. (b)에서 전하량이 4 fC에서 0으로 줄어들면서 아래쪽 삼각형에 해당하는 에너지가 방전 경로에서 열로 소모됩니다.'],
        draw:()=>{
          // Both panels use Q on the capacitor, not cumulative transferred
          // charge. They therefore traverse the same V = Q/C line in reverse.
          function pulse(x,up){
            const c=up?orange:blue,p=up?orange:muted,n=up?muted:blue;
            const X=x+109, Y=154, tap=x+212;
            const top=325, bottom=445, left=x+62, right=x+253;
            let b=head(x+16,30,up?'(a) Charge':'(b) Discharge')
              +bold(X,62,'0.8 V',p,18)+rail(X,71,p)+line(X,71,X,90,p,2.7)
              +mos(X,112,true,p)+line(X,134,X,154,p,2.7)
              +line(X,154,X,174,n,2.7)+mos(X,196,false,n)+line(X,218,X,237,n,2.7)+ground(X,237)
              +path('M'+(X-50)+' 112 V196',ink,2.4)+line(x+26,Y,X-50,Y,ink,2.4)
              +junction(X-50,Y)+port(x+26,Y)+bold(x+29,139,up?'0':'1',up?blue:orange,20)
              +path('M'+X+' 154 H'+tap+' V192',c,3)+junction(X,Y,c)
              +cap(tap,197,c)+line(tap,202,tap,237)+ground(tap,237)
              +bold(tap-49,202,'5 fF',c,18)+bold(x+193,99,up?'0 → 0.8 V':'0.8 → 0 V',c,19)
              +arrow(up?X+14:tap,130,up?tap:X+14,130,c,3.1);
            b+=line(x+16,267,x+264,267,grid,1.5)
              +label(x+19,296,'Voltage (V)',ink,18)+text(x+261,296,up?'Supply: 3.2 fJ':'Supply: 0 fJ',18,muted,'end')
              +path('M'+left+' '+bottom+' L'+right+' '+top+' V'+bottom+' Z','none',0,up?peach:sky)
              +line(left,top,right,top,muted,1.4,'4 5')+line(right,top,right,bottom,muted,1.4,'4 5');
            if(up)b+=path('M'+left+' '+top+' H'+right+' L'+left+' '+bottom+' Z','none',0,rose)
              +line(left,top,right,top,red,2.8)
              +bold(left+57,349,'Heat',red,18)+bold(left+57,371,'1.6 fJ',red,18);
            return b+path('M'+left+' '+(top-4)+' V'+bottom+' H'+(right+6),ink,1.7)
              +line(left,bottom,right,top,c,3.2)
              +bold(right-51,408,up?'Stored':'Heat',c,18)+bold(right-51,431,'1.6 fJ',c,18)
              +text(left-10,331,'0.8',18,muted,'end')+text(left-10,451,'0',18,muted,'end')
              +text(left,469,'0',18,muted)+text(right,469,'4',18,muted)
              +arrow(up?left+24:right-24,464,up?right-24:left+24,464,c,2.2)
              +text((left+right)/2,498,'Charge (fC)',19);
          }
          return svg(514,pulse(0,true)+pulse(280,false)+line(280,12,280,505,grid,1.5));
        }
      },{
        alt:['Rising input crosses two threshold levels, creating an interval in which both transistors can conduct.','입력 전압이 올라가면서 두 threshold를 지나는 사이에 두 transistor가 동시에 켜질 수 있는 구간.'],
        caption:['For a 0.8 V supply and threshold magnitudes of 0.25 V, both devices are above threshold from 0.25 to 0.55 V at the input. The shaded interval indicates possible overlap, not a current measurement.','전원 전압이 0.8 V이고 두 threshold의 크기가 0.25 V이면 입력이 0.25 V에서 0.55 V 사이일 때 두 소자 모두 threshold를 넘습니다. 색칠한 구간은 동시에 켜질 수 있는 시간이지 전류를 측정한 값은 아닙니다.'],
        draw:()=>{
          const X=v=>96+410*v/0.8,Y=v=>172-128*v/0.8;
          let b=rect(X(.25),33,X(.55)-X(.25),254,rose,'none')
            +line(83,184,537,184,muted,1.5)+line(83,184,83,31,muted,1.5);
          for(const v of [0,.25,.55,.8]) b+=line(83,Y(v),537,Y(v),grid,1.3)+text(70,Y(v)+5,v,17,muted,'end');
          for(const v of [.25,.55]) b+=line(X(v),Y(v),X(v),287,red,1.5,'5 4');
          b+=poly([[83,Y(0)],[96,Y(0)],[506,Y(.8)],[537,Y(.8)]],ink,3)
            +text(101,22,'Input (V)',18,ink,'start',650)
            +circle(X(.25),Y(.25),5,red,paper,1.2)+circle(X(.55),Y(.55),5,red,paper,1.2)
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
        return {charts:[a,b],readout:total(v).toFixed(3)+' fJ/op, '+speed(v).toFixed(3)+' GHz',
          note:ko?'이 속도에서 연산 한 번을 끝낼 때까지 leakage로 '+(total(v)-dyn(v)).toFixed(3)+' fJ이 소모됩니다. Leakage를 바꿔도 최대 속도는 같다고 가정합니다.':'Leakage costs '+(total(v)-dyn(v)).toFixed(3)+' fJ per operation at this speed. The speed law is held fixed while leakage changes.'};
      }
    },
    '08': {
      diagrams:[{
        alt:['A 2 kΩ resistor charges a 5 fF capacitor. Backward Euler replaces just the capacitor by a resistor of value h/C in parallel with a current source.','2 kΩ 저항을 통해 5 fF의 capacitor를 충전합니다. Backward Euler를 적용하면 capacitor만 저항값이 h/C인 저항과 전류원의 병렬 회로로 바뀝니다.'],
        caption:['The reference arrow for j points into the positive terminal, so j is negative while the source delivers current. Only the shaded branch changes. In (b) the resistor has resistance h/C and conductance C/h. Subtract the upward current (C/h) v[n] from the downward resistor current to get the net capacitor current.','전압원 양극으로 들어가는 방향을 j의 양의 방향으로 정했으므로 전압원이 전류를 공급할 때 j는 음수입니다. 색칠한 부분만 바뀝니다. (b)에서 저항값이 h/C이면 conductance는 C/h입니다. 이 저항을 통해 아래로 흐르는 전류에서 전류원이 위로 보내는 (C/h) v[n]을 빼면 capacitor에 흐르는 전류를 구할 수 있습니다.'],
        draw:()=>{
          const feed=(y,step)=>line(72,y,157,y,ink,2.6)+resistor(193,y,blue)
            +line(229,y,321,y,ink,2.6)+line(72,y,72,y+44,ink,2.6)
            +circle(72,y+69,25,paper,ink,2.5)+bold(72,y+66,'+',ink,20)+bold(72,y+89,'−',ink,20)
            +line(72,y+94,72,y+128,ink,2.5)+ground(72,y+128)
            +junction(72,y)+junction(321,y,orange)
            +bold(72,y-16,'u',blue,20)+bold(193,y-20,'2 kΩ',blue,19)
            +bold(321,y-16,step?'v[n+1]':'v',orange,20)
            +bold(19,y+76,'V',ink,21)+bold(31,y+81,'s',ink,16)
            +arrow(114,y+32,114,y+102,red,2.5)+bold(128,y+74,'j',red,20);
          return svg(488,
            head(18,31,'(a) RC circuit')+rect(251,48,290,158,peach,'none')
            +feed(90,false)
            +arrow(154,122,237,122,blue,2.5)+bold(196,152,'G (u − v)',blue,19)
            +line(321,90,321,153,orange,2.7)+cap(321,158,orange)+line(321,163,321,218,orange,2.7)+ground(321,218)
            +arrow(369,115,369,196,orange,2.5)
            +label(389,147,'5 fF',orange,20)+label(389,177,'C dv/dt',orange,20)
            +line(16,246,544,246,grid,1.5)
            +head(18,276,'(b) Backward Euler, step h')+rect(251,288,290,158,peach,'none')
            +feed(330,true)
            +line(321,330,321,357,orange,2.7)+resistor(321,393,orange,true)+line(321,429,321,458,orange,2.7)+ground(321,458)
            +text(296,400,'h/C',19,orange,'end',650)
            +path('M321 330 H475 V370',orange,2.7)+circle(475,395,25,paper,orange,2.4)
            +arrow(475,412,475,378,orange,2.7)+line(475,420,475,458,orange,2.7)+ground(475,458)
            +bold(393,400,'(C/h) v[n]',orange,18));
        }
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
        const points=[[t,v]],tail=[];
        while(t<40){
          const old=v;
          v=(v+.8*h/10)/(1+h/10);
          if(old<.4&&v>=.4)t50=t+h*(.4-old)/(v-old);
          t+=h;
          if(t<=40)points.push([t,v]);
          else {
            // Only actual solver steps get markers; finish the segment at the window edge.
            const prev=points.at(-1);
            tail.push(prev,[40,old+(v-old)*(40-prev[0])/h]);
          }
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
        return {charts:[plot({x:[0,40],y:[0,.8],xticks:[0,10,20,30,40],yticks:[0,.2,.4,.6,.8],xlabel:'Time (ps)',ylabel:'Capacitor voltage (V)',
          series:[{name:'Backward Euler',color:blue,points,dots:h>=1},{color:blue,points:tail},
            {name:'Exact',color:orange,dash:'5 4',points:curve(0,40,x=>.8*(1-Math.exp(-x/10)))},
            {color:muted,width:1.5,dash:'3 3',points:[[0,.4],[40,.4]]},
            {color:orange,width:2,dash:'4 3',points:[[10*Math.LN2,0],[10*Math.LN2,.4]]},
            {color:red,width:2,dash:'4 3',points:[[t50,0],[t50,.4]]}],
          dots:[{x:t50,y:.4,color:red,r:6},{x:10*Math.LN2,y:.4,color:orange,ring:true,r:8}]}),errorPlot],
          readout:'t₅₀ = '+t50.toFixed(3)+' ps, Δt = +'+err.toFixed(3)+' ps',
          note:ko?(err<=.5?'오차가 0.5 ps 이내입니다.':'Time step을 더 줄여 보세요.')+' RC time constant는 여전히 10 ps입니다.':(err<=.5?'Within 0.5 ps.':'Try a smaller step.')+' The capacitor still has the same 10 ps time constant.'};
      }
    },
    '09': {
      diagrams:[{
        alt:['The A-A′ cut crosses the fin under the gate. Grid lines fill the silicon; a dot marks its interface with the dielectric. The circuit symbol separates gate charging from channel current.','Gate 아래에서 fin을 가로지르는 A-A′ 단면입니다. Si 안에 격자를 그리고 절연막과 맞닿은 면에 점을 찍었습니다. 회로 기호에는 gate를 충전하는 전류와 channel 전류를 따로 표시했습니다.'],
        caption:['At the same terminal biases, a drift-diffusion solver finds potential and carrier densities throughout a mesh. The dot marks one surface location. BSIM-CMG uses surface potentials at the channel ends to model terminal currents and charges. With gate leakage neglected, the gate draws current only as its charge changes. The blue arrow denotes channel conduction.','단자 전압은 같습니다. Drift-diffusion으로 계산할 때는 격자 곳곳의 전위와 전자, 정공 농도를 구합니다. 점은 Si 표면의 한 지점입니다. BSIM-CMG는 channel 양 끝의 표면 전위를 이용해 단자 전류와 전하를 구합니다. Gate leakage를 무시하면 gate 전하가 변할 때만 gate 전류가 흐릅니다. 파란 화살표는 channel 전류입니다.'],
        draw:()=>{
          const oxide='#ebe3f6';
          // Plan and section share the silicon and metal colors. The dashed
          // cutting plane passes through the gate, not either contact.
          let b=head(18,30,'(a) FinFET from above')
            +rect(46,86,468,54,sky,blue,1,2)
            +rect(210,58,140,110,peach,orange,1,2.5)
            +line(211,86,349,86,blue,1.6,'5 5')+line(211,140,349,140,blue,1.6,'5 5')
            +line(280,45,280,181,ink,2,'7 4')+label(290,49,'A')+label(290,190,'A′')
            +bold(118,120,'Source',blue,20)+bold(442,120,'Drain',blue,20)
            +path('M380 63 H365 L340 74',orange,1.7)+label(388,69,'Gate',orange,19)
            +path('M146 165 H165 L181 140',blue,1.7)+text(138,171,'Si fin',19,blue,'end',600)
            +line(18,208,542,208,grid,1.5)+line(280,224,280,485,grid,1.5)
            +head(18,242,'(b) Section A-A′')+head(297,242,'(c) Circuit model');
          b+=rect(27,431,226,48,'#f4f6f8',muted,0,1.6)
            +rect(104,331,72,100,sky,blue,0,2)
            +path('M94 431 V331 Q94 321 104 321 H176 Q186 321 186 331 V431 H176 V331 H104 V431 Z',violet,1.8,oxide)
            +path('M62 431 V303 Q62 289 76 289 H204 Q218 289 218 303 V431 H186 V331 Q186 321 176 321 H104 Q94 321 94 331 V431 Z',orange,2.3,peach)
            +bold(140,312,'Gate',orange,19)
            +[116,128,140,152,164].map(x=>line(x,332,x,430,'#91b4cc',1)).join('')
            +[344,356,369,381,394,406,419].map(y=>line(105,y,175,y,'#91b4cc',1)).join('')
            +rect(109,370,62,22,sky,'none')+bold(140,387,'Si fin',blue,19)
            +path('M104 356 H40 V340',blue,1.8)+circle(104,356,4,blue)
            +bold(33,330,'ψ',blue,22)+bold(44,334,'s',blue,16)
            +bold(140,463,'Isolation',muted,19)
            +path('M181 364 H244 V283',violet,1.6)+circle(181,364,3.4,violet)
            +text(258,275,'Dielectric',18,violet,'end',600);
          b+=path('M459 282 V331 H417 V415 H459 V458',blue,3)
            +line(417,318,417,428,blue,3.5)
            +line(402,323,402,423,orange,3.5)+line(334,373,402,373,orange,2.5)
            +port(459,282,blue)+port(459,458,blue)+port(334,373,orange)
            +bold(436,289,'D',blue,20)+bold(436,465,'S',blue,20)+bold(310,380,'G',orange,20)
            +arrow(328,348,387,348,orange,2.8)+bold(337,328,'dQ',orange,20)+bold(357,332,'g',orange,16)+bold(378,328,'/dt',orange,20)
            +arrow(482,322,482,426,blue,2.8)+bold(505,381,'I',blue,21)+bold(519,385,'ds',blue,16)
            +text(420,490,'Body omitted',18,muted);
          b+=line(18,508,542,508,grid,1.5)+line(280,521,280,579,grid,1.5)
            +bold(140,540,'TCAD mesh')+bold(420,540,'Compact model')
            +text(140,571,'φ, n, p at mesh nodes',20,blue)
            +text(420,571,'ψ at S and D → I, Q',20,blue);
          return svg(590,b);
        }
      },{
        alt:['A short slice at x = L/4 assigns three quarters of its charge to the source. Below, two linear weights split a triangular charge profile.','x = L/4인 지점의 전하량 중 4분의 3을 source에 배분합니다. 아래에는 위치에 따른 가중치와 삼각형 모양의 전하 분포에 적용한 결과를 그렸습니다.'],
        caption:['At L/4, the weights assign −0.03 fC to the source (orange) and −0.01 fC to the drain (blue). In (c), the charge magnitude per unit length decreases linearly from its source value, normalized to one. The two shares are equal at midchannel, but the orange area is larger overall.','L/4 지점에서는 source(주황색)에 −0.03 fC, drain(파란색)에 −0.01 fC를 배분합니다. (c)는 단위 길이당 전하량의 크기가 일정한 기울기로 줄어드는 예입니다. Source 쪽 값을 1로 놓았습니다. Channel 한가운데에서는 반씩 나누지만 전체 면적을 비교하면 주황색이 더 큽니다.'],
        draw:()=>{
          const section=(offset,charge)=>{
            const Y=u=>241-164*u;
            const X=u=>offset+200*u;
            let body=head(offset-25,30,charge?'(c) Charge shares':'(b) Terminal weights');
            // Match unit 04: the blue drain share is u(1−u), the orange
            // source share above it is (1−u)². Only the charge is stacked.
            if(charge) {
              body+=path('M'+X(0)+' 77 L'+X(1)+' 241 H'+X(0)+' Z','none',0,'#ffe2bc')
                +path('M'+X(0)+' 241 Q'+X(.5)+' 159 '+X(1)+' 241 Z','none',0,'#cce2f7');
            }
            body+=line(offset,73,offset,241,muted,1.5)+line(offset,241,offset+200,241,muted,1.5)
                +text(offset-10,247,'0',18,muted,'end')+text(offset-10,83,'1',18,muted,'end')
                +line(X(.5),77,X(.5),charge?197:241,muted,1.4,'4 4')
                +poly(curve(0,1,u=>u*(charge?1-u:1)).map(([u,m])=>[offset+200*u,Y(m)]),blue,2.6)
                +line(X(0),Y(1),X(1),Y(0),orange,2.6,charge?'':'7 4')
                +bold(X(charge ? .17 : .10),charge?172:71,'S',orange)
                +bold(X(charge ? .5 : .90),charge?229:71,'D',blue)
                +text(offset,266,'0',17,muted)+text(X(.5),266,'L/2',17,muted)+text(offset+200,266,'L',17,muted)
                +text(offset+100,294,'Position x',18);
            if(!charge) body+=line(X(0),159,X(.5),159,muted,1.4,'4 4')
                +text(offset-10,165,'½',18,muted,'end')+circle(X(.5),159,5,ink,paper,1.3);
            return body;
          };
          const sample=head(18,30,'(a) One slice of the channel')
            +text(539,30,'−0.04 fC at L/4',20,ink,'end')
            +rect(89,64,380,21,'#f2f6fa',muted,0,1.4)
            +rect(177,59,14,31,red,'none')
            +bold(53,81,'S',orange,20)+bold(505,81,'D',blue,20)
            +text(89,111,'0',18,muted)+text(184,111,'L/4',18,red)
            +text(279,111,'L/2',18,muted)+text(469,111,'L',18,muted)
            +rect(24,132,384,36,orange,'none')+rect(408,132,128,36,blue,'none')
            +bold(216,157,'S: −0.03 fC',paper)+bold(472,157,'D: −0.01 fC',paper,18)
            +line(17,188,543,188,grid,1.5);
          return svg(510,sample+'<g transform="translate(0 197)">'+section(46,false)+section(323,true)
            +line(280,10,280,300,grid)+'</g>');
        }
      }],
      title:['Same conductance, different gate charge','Conductance가 같은데 전하량은 다를 수 있을까?'],
      lead:['Set the oxide capacitance factor to 1.25 and mobility to 0.80. If conductance matches, does charge match too? Shading spans all slider settings.','Oxide capacitance를 1.25배, mobility를 0.80배로 맞춰 보세요. 두 conductance 곡선이 겹칠 때 전하량도 같은지 확인하세요. 옅은 음영은 두 값을 조절해서 얻을 수 있는 범위입니다.'],
      controls:[['c','Oxide capacitance','Oxide capacitance',.6,1.4,.05,1.25,'×'],['mu','Mobility','Mobility',.6,1.4,.05,.8,'×']],
      render:({c,mu},ko)=>{
        const build=(label,base,factor,top,lo,hi)=>{
          return plot({x:[.15,.6],y:[0,top],yticks:[0,1,2,3,4].map(i=>i*top/4),xticks:[.15,.3,.45,.6],
          xlabel:'Overdrive (V)',ylabel:label,height:300,
          series:[{points:[[.15,base*lo*.15],[.6,base*lo*.6],[.6,base*hi*.6],[.15,base*hi*.15]],closed:true,shade:'#e8f1f8',width:0},
            {name:'Modified',color:blue,points:curve(.15,.6,u=>base*factor*u),width:4},
            {name:'Baseline',color:violet,points:curve(.15,.6,u=>base*u),dash:'6 5'},
            {color:muted,width:1.4,dash:'4 5',points:[[.5,0],[.5,top]]}],
          dots:[{x:.5,y:base/2,color:violet,r:9,ring:true},{x:.5,y:base*factor/2,color:blue,r:5}]});
        };
        return {charts:[build('Channel conductance (mS)',2,c*mu,2.4,.6**2,1.4**2),build('Mobile charge magnitude (fC)',4,c,3.6,.6,1.4)],
          readout:'U = 0.5 V, '+(c*mu).toFixed(3)+' mS, '+(2*c).toFixed(2)+' fC',
          note:ko?'Mobility만 바꾸면 위쪽의 파란 선만 움직입니다. 아래쪽 전하량은 같은 overdrive에서 oxide capacitance에만 비례합니다. 파란 점이 보라색 원 안에 오면 기준값과 같습니다.':'Changing mobility alone moves only the blue conductance line. At fixed overdrive, the charge depends only on oxide capacitance. A blue dot centered in the purple ring matches the baseline.'};
      }
    },
    '10': {
      diagrams:[{
        alt:['Two access regions in series with the channel. Model A and B both give 1.3 kΩ at 0.50 V overdrive but predict 2.3 kΩ and 1.8 kΩ respectively at 0.25 V.','Channel과 양쪽 access 영역은 직렬로 연결됩니다. Overdrive가 0.50 V일 때 두 모델의 저항은 1.3 kΩ으로 같지만 0.25 V에서는 A가 2.3 kΩ, B가 1.8 kΩ입니다.'],
        caption:['The blue bar combines access resistance at both ends of the channel. With mobility and access resistance fixed, halving the overdrive doubles only the channel resistance (orange). The bars show resistance, not physical length.','파란 막대는 channel 양쪽의 access resistance를 더한 값입니다. Mobility와 access resistance가 일정하면 overdrive를 절반으로 낮춰도 channel 저항(주황색)만 두 배가 됩니다. 막대의 길이는 소자의 치수가 아니라 저항에 비례합니다.'],
        draw:()=>{
          // Region boundaries indicate where the incremental voltage drops;
          // do not assume equal source and drain access resistance in the fit.
          const row=(y,name,r,ch)=>text(37,y+6,name,19,ink,'middle',650)
            +rect(65,y-18,368,36,'#f0f4f8','none')
            +rect(65,y-18,160*r,36,blue,'none')+rect(65+160*r,y-18,160*ch,36,orange,'none')
            +bold(65+160*r/2,y+6,r.toFixed(1),paper,18)+bold(65+160*(r+ch/2),y+6,ch.toFixed(1),paper,18)
            +bold(490,y+6,(r+ch).toFixed(1),ink,20);
          const contact=(x,name)=>bold(x,67,name,muted,18)+line(x,80,x,104,ink,2.5)
            +port(x,80)+rect(x-25,104,50,24,'#dbe4ea',ink,0,1.8);
          return svg(492,head(18,31,'(a) Resistance between the probes')
            +contact(90,'Source')+contact(470,'Drain')
            +line(280,55,280,77,ink,2.5)+port(280,55)
            +rect(186,77,188,36,'#3c5268',muted,0,1.8)+bold(280,102,'Gate',paper,19)
            +rect(186,113,188,15,'#ebe3f6',violet,0,1.8)
            +rect(32,128,154,37,sky,blue)+rect(374,128,154,37,sky,blue)+rect(186,128,188,37,peach,orange)
            +bold(109,153,'Access',blue)+bold(451,153,'Access',blue)+bold(280,153,'Channel',orange)
            +line(18,187,542,187,grid,1.5)
            +head(18,219,'(b) Overdrive: 0.50 V')+bold(490,219,'Total (kΩ)',muted,18)
            +row(257,'A',.3,1)+row(302,'B',.8,.5)
            +line(18,343,542,343,grid,1.5)+head(18,375,'(c) Overdrive: 0.25 V')+bold(490,375,'Total (kΩ)',muted,18)
            +row(413,'A',.3,2)+row(458,'B',.8,1));
        }
      },{
        alt:['Four simulated inverter cases. With both KP and load increased, the falling delay meets the 20 ps limit but the rising delay does not.','Inverter simulation 네 가지 결과. KP와 load를 함께 늘리면 falling delay는 20 ps 이내이지만 rising delay는 기준을 넘습니다.'],
        caption:['Half-supply propagation delays from the Level 1 simulation. A changed NMOS KP or load is 25% larger than at baseline. Compare each edge separately with the 20 ps limit.','Level 1 simulation에서 입력과 출력이 전원 전압의 절반을 지나는 시점으로 구한 propagation delay입니다. NMOS의 KP와 외부 load를 각각 25%씩 늘렸을 때 두 방향 모두 20 ps 이내인지 비교해 보세요.'],
        draw:()=>{
          const X=t=>129+15*t;
          let b=bold(183,26,'Delay (ps)')+bold(X(20),26,'20 ps limit',red,17)+line(X(0),60,X(24),60,grid,1.5);
          for(const t of [0,5,10,15,20]) b+=line(X(t),60,X(t),337,grid,1.5)+text(X(t),51,t,17,muted);
          [['Baseline',18.3958,18.3958],['KP only',15.8026,18.3993],['Load only',21.6342,21.6342],['Both',18.3929,21.6371]]
            .forEach(([name,fall,rise],i)=>{
              const y=74+69*i;
              b+=text(113,y+29,name,18,ink,'end',600);
              for (const [k,v,c] of [[0,fall,blue],[1,rise,orange]])
                b+=rect(X(0),y+26*k,15*v,22,c,'none')+text(535,y+17+26*k,v.toFixed(2),17,c,'end',650);
            });
          b+=line(X(20),60,X(20),337,paper,5)+line(X(20),60,X(20),337,red,2.3,'6 4');
          return svg(390,b+rect(64,352,26,18,blue,'none')+text(101,367,'Falling output',18,blue,'start')
            +rect(297,352,26,18,orange,'none')+text(334,367,'Rising output',18,orange,'start'));
        }
      }],
      title:['Which bias separates the two models?','두 model을 구별하려면 어느 bias에서 측정할까요?'],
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
        return {charts:[plot({x:[.2,.6],y:[1,3.2],xlabel:'Overdrive (V)',ylabel:'Total resistance (kΩ)',xticks:[.2,.3,.4,.5,.6],
          series:[{color:blue,name:'Candidate',points:curve(.2,.6,fit),width:4},
            {color:orange,name:'Reference',points:curve(.2,.6,ref),dash:'5 4'},
            {color:muted,points:[[u,1],[u,3.2]],width:1.5,dash:'4 4'},
            {color:red,points:[[u,fit(u)],[u,ref(u)]],width:4}],
          dots:[{x:u,y:fit(u),color:blue},{x:u,y:ref(u),color:orange,ring:true}]}),
          difference({label:'Candidate − reference',value:delta,unit:'Ω',span:1300,gain:1200,digits:1,negative:'Candidate lower',positive:'Candidate higher'})],
          readout:'a = '+a.toFixed(3)+' kΩ·V, ΔR = '+(Math.abs(delta)<1e-10?0:delta/1000).toFixed(3)+' kΩ',
          note:why[ko?1:0]};
      }
    }
  };
};
