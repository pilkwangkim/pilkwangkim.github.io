'use strict';
// Draw plates in the article's original coordinate system (560 internal units).
module.exports=(g,a)=>{
  const {svg,line,text,circle,arrow,rect,path,plot,curve}=g;
  const {blue,orange,ink,muted,red,grid,paper}=g.palette;
  const t=(x,y,s,c=ink,w=18)=>text(x,y,s,w,c,'middle',600);
  const add=(k,draw,en,ko,caption,kr)=>a[k].diagrams.push({draw,alt:[en,ko],caption:[caption,kr]});
  function crossings(){
    let b=t(90,26,'Output (V)')+t(480,26,'0.4 V crossing',muted);
    for(const [j,L] of [1,5].entries()){
      const A=4*(L+1), B=400*(L+1.3)/110, end=25;
      const Y=68+182*j,X=x=>64+x*278/end;
      b+=t(198,Y-12,L+' fF load')+line(64,Y,64,Y+112,muted)
        +line(64,Y+96,346,Y+96,muted,1.5,'5 4')+t(34,Y+6,'0.8',muted)+t(34,Y+102,'0.4',muted)
        +line(64,Y,346,Y,grid,1.5)+t(65,Y+131,'0',muted)+t(195,Y+131,'Time (ps)',muted)+t(X(24),Y+131,'24',muted)+line(X(24),Y,X(24),Y+101,grid,1)
        +line(363,Y-17,363,Y+122,grid,1.5);
      for(const [i,z,c] of [[0,A,blue],[1,B,orange]]){
        const y=Y+16+i*65;
        b+=line(64,Y,X(z),Y+96,c,i?3:4,i?'8 4':'')+circle(X(z),Y+96,5,c,paper)
          +t(452,y,(i?'B  ':'A  ')+z.toFixed(2)+' ps',c)
          +rect(384,y+9,141*z/end,13,c,'none',2);
      }
    }
    return svg(400,b);
  }
  add('01',crossings,'Two ramps end at the same threshold; A is first at light load and B at heavy load.','같은 기준 전압에 먼저 도달하는 쪽은 작은 load에서 A, 큰 load에서 B입니다.',
    'Solid blue: A. Dashed orange: B. Both rows use the same time scale. The heavier load makes both slopes shallower.','파란 실선이 A, 주황 점선이 B입니다. 위아래의 시간 축은 같습니다. Load가 커지면 두 소자 모두 전압이 더 천천히 내려갑니다.');
  add('01',()=>plot({x:[0,12],y:[.4,.8],xticks:[0,2,4,6,8,10,12],yticks:[.4,.5,.6,.7,.8],xlabel:'Elapsed time (ps)',ylabel:'Output voltage (V)',
    series:[{points:[[0,.6],[4,.6],[4,.4]],color:muted,dash:'4 4',width:1.5},{name:'100 µA',points:[[0,.8],[4,.6]],color:blue,width:4},{name:'50 µA',points:[[4,.6],[12,.4]],color:orange,width:4}],
    dots:[{x:4,y:.6,color:ink},{x:12,y:.4,color:orange}]}),
    'Voltage falls 0.2 V in 4 ps and another 0.2 V in 8 ps.','처음 0.2 V 내려가는 데는 4 ps, 다음 0.2 V에는 8 ps가 걸립니다.',
    'Same voltage drop and charge in each segment. Halving the current doubles the time spent in the second segment.','전압이 같은 폭으로 내려가면 빠져나간 전하량도 같습니다. 뒤 구간에서는 전류가 절반으로 줄어 시간이 두 배 걸립니다.');
  function access(){
    // Plan view. Clearance is measured between metal edges, not centerlines.
    const pitch=56, left=154, right=left+pitch, w=14, gap=16, rule=32;
    const end=left-w/2-gap, top=83, bottom=top+5*pitch, jog=bottom-pitch;
    const y=top+2*pitch, edge=19;
    const hatch='<defs><pattern id="pin-space" patternUnits="userSpaceOnUse" width="8" height="8"><rect width="8" height="8" fill="#fff5e9"/><path d="M-2 2L2 -2M0 8L8 0M6 10L10 6" stroke="#edba83" stroke-width="1.4"/></pattern></defs>';
    const mark=(x,y)=>rect(x-16,y-16,32,32,blue,'none')+rect(x-6,y-6,12,12,paper,'none');
    const measure=(x1,x2,y,c)=>line(x1,y-7,x1,y+7,c,1.5)+line(x2,y-7,x2,y+7,c,1.5)+line(x1,y,x2,y,c,1.5);
    let b=hatch+line(280,12,280,416,grid,1.5);
    for(const moved of [false,true]){
      const pin=moved?right:left;
      const route='M'+right+' '+top+' V'+(moved?bottom:jog+' H'+pin+' V'+bottom);
      b+='<g transform="translate('+(moved?280:0)+' 0)">'
        +text(18,29,moved?'(b)  Pin shifted':'(a)  Original pin',22,ink,'start',650);
      for(let i=0;i<=1;i++){
        const x=left+i*pitch;
        b+=line(x,54,x,bottom+16,'#d7e2eb',1.4,'5 5');
      }
      b+=rect(edge,y-18-rule,end-edge+rule,36+2*rule,'url(#pin-space)','none')
        +path('M'+edge+' '+(y-18-rule)+' H'+(end+rule)+' v'+(36+2*rule)+' H'+edge,orange,1.5,'none','5 4')
        +rect(edge,y-18,end-edge,36,'#89441d','none')
        +t((edge+end)/2,y+6,'Other net',paper)
        +rect(left-16,top-16,pitch+32,32,blue,'none')
        +text(112,top+6,'Source',19,blue,'end',600)
        +measure(left,right,53,muted)+t(right+17,58,'p',muted,19)
        +path(route,blue,w)+mark(pin,bottom)
        +line(edge,bottom+22,260,bottom+22,'#9db3c6',1.5)
        +text(26,bottom+7,'Target',19,blue,'start',600);
      if(!moved){
        b+=line(left,top+16,left,jog-8,red,3,'6 5')
          +circle(left,y,13,paper,red,2.3)
          +line(left-6,y-6,left+6,y+6,red,3)+line(left-6,y+6,left+6,y-6,red,3);
      }else{
        b+=path('M138 '+(bottom-16)+' h32 v32 h-32 Z',muted,1.8,'none','4 3')
          +arrow(left+15,bottom,right-18,bottom,muted,2.5);
      }
      b+=t(140,413,moved?'5p (straight)':'6p (two bends)',blue,20)+'</g>';
    }
    b+=line(18,432,542,432,grid,1.5)+rect(24,448,35,20,'url(#pin-space)',orange,0,1.3)
      +text(69,465,'Required clearance',18,ink,'start')+line(293,458,328,458,red,3,'6 4')
      +text(338,465,'Rejected shortcut',18,ink,'start');
    return svg(484,b);
  }
  add('01',access,'A neighboring wire blocks the left track. Moving the lower pin to the right saves one horizontal segment.','윗단의 넓은 금속 패드에서 아래쪽 pin까지 연결한 평면도입니다. Pin을 오른쪽으로 옮기면 옆으로 꺾어 가던 구간이 사라집니다.',
    'The hatched strip must stay clear of other metal. The dashed shortcut misses the brown wire but violates its spacing rule. Blue shows legal routes in this example; p is the distance between adjacent tracks.','빗금 친 영역에는 다른 신호선을 놓을 수 없습니다. 왼쪽의 빨간 점선은 갈색 배선에 닿지 않지만 간격이 너무 짧습니다. 파란색은 간격을 지킨 경로이고, p는 이웃한 두 track 사이의 거리입니다.');
  function switches(){
    // A conducting path has finite impedance. Only the middle case carries steady current.
    let b='';
    for(let i=0;i<3;i++) {
      const x=95+185*i, c=[orange,red,blue][i];
      const pc=i===2?muted:orange,nc=i===0?muted:blue;
      if(i)b+=line(x-92,13,x-92,358,grid,1.3);
      b+=t(x,30,'In: '+(i*.4).toFixed(1)+' V',ink,20)
        +t(x,73,'0.8 V',muted)+line(x-19,83,x+19,83,ink,2.5)
        +line(x,83,x,111,pc,2.8)+line(x,159,x,188,pc,2.8)
        +line(x,188,x,217,nc,2.8)+line(x,265,x,288,nc,2.8)
        +line(x-15,288,x+15,288)+line(x-9,294,x+9,294)+line(x-4,300,x+4,300)
        +line(x,188,x+57,188,c,2.8)+circle(x,188,5,c)+circle(x+57,188,4,paper,c,2)
        +t(x+48,177,'Out',ink,17)+t(x,340,['High','DC path','Low'][i],c,21);
      for(const [y,p] of [[135,true],[241,false]]) {
        const on=p?i!==2:i!==0, col=p?pc:nc;
        if(on)b+=rect(x-8,y-24,16,48,p?'#ffe8cb':'#d6e9fa',col,0,2.4);
        else b+=line(x,y-24,x+22,y+16,muted,2.7)+circle(x,y-24,4,paper,muted,2)+circle(x,y+24,4,paper,muted,2);
        b+=text(x-19,y+6,p?'PMOS':'NMOS',17,col,'end',600);
        if(i===1)b+=arrow(x+25,y-24,x+25,y+24,red,3);
      }
    }
    return svg(366,b);
  }
  add('02',switches,'A conducting pull-up, a DC path through both channels, and a conducting pull-down.','왼쪽은 PMOS만, 가운데는 두 소자 모두, 오른쪽은 NMOS만 켜져 있습니다.',
    'A shaded bar represents a conducting channel with finite resistance. A gap marks an off device. Once the output settles, only the middle circuit carries DC current in this model.','색을 채운 직사각형은 저항이 있는 channel이고, 선이 끊어진 곳은 꺼진 소자입니다. 이 모델에서는 출력 전압이 더 이상 변하지 않을 때 가운데 회로에만 전류가 흐릅니다.');
  const current=v=>{const d=Math.min(.15,v);return 1000*(.15*d-d*d/2)*(1+.05*v)};
  const net=v=>current(.8-v)-current(v);
  add('02',()=>plot({x:[.08,.72],y:[-3,3],xticks:[.1,.2,.3,.4,.5,.6,.7],yticks:[-3,-2,-1,0,1,2,3],xlabel:'Trial output (V)',ylabel:'Net charging current (µA) at 0.4 V input',
    series:[{name:'Output rises',points:curve(.08,.4,net),color:orange,width:4},{name:'Output falls',points:curve(.4,.72,net),color:blue,width:4}],dots:[.1,.4,.7].map(x=>({x,y:net(x),color:x===.4?red:x<.4?orange:blue}))}),
    'Net current changes sign at 0.4 V.','출력 전압이 0.4 V를 지날 때 두 전류의 차이가 부호를 바꿉니다.',
    'The middle part of the output range, with the input held fixed. Both sides push the output toward the red dot.','입력을 고정하고 출력 전압 범위 중 가운데 부분을 확대했습니다. 어느 쪽에서 시작해도 출력 전압이 빨간 점에 가까워집니다.');
  function levels(){
    const X=v=>38+605*v,{ol,il,ih,oh}=a['02'].noiseLimits();
    const strip=(y,l,h)=>rect(X(0),y,484,37,'#e9eff5','none')
      +rect(X(0),y,X(l)-X(0),37,blue,'none')+rect(X(h),y,X(.8)-X(h),37,orange,'none');
    const label=(x,y,sub,v,c)=>text(x,y,'V',20,c,'start',600)
      +text(x+14,y+5,sub,15,c,'start',600)+text(x+43,y,v.toFixed(3)+' V',19,c,'start',600);
    let b=t(280,29,'Driver output',ink,21)+strip(84,ol,oh)+strip(232,il,ih)
      +t(280,109,'Outside output limits',muted)+t(139,257,'Low',paper,20)+t(421,257,'High',paper,20)
      +t(280,344,'Receiver input',ink,21);
    for(const [l,h,c,x] of [[ol,il,blue,159],[oh,ih,orange,401]]){
      b+=line(X(l),70,X(l),182,c,1.45,'5 4')+line(X(h),182,X(h),278,c,1.45,'5 4')
        +arrow(X(l),182,X(h),182,c,3.2)+t(x,166,Math.abs(h-l).toFixed(3)+' V',c,20)
        +label(c===blue?X(l)-22:X(l)-101,61,c===blue?'OL':'OH',l,c)
        +label(c===blue?X(h)-118:X(h)-2,303,c===blue?'IL':'IH',h,c);
    }
    return svg(362,b);
  }
  add('02',levels,'Output guarantees lie inside the receiver input ranges.','출력 전압의 허용 범위가 다음 gate에서 받아들일 수 있는 입력 범위 안에 들어갑니다.',
    'The two strips share a 0 to 0.8 V scale. Both margins are positive. The arrows show how far a low can rise or a high can fall before reaching its input limit.','두 줄 모두 왼쪽 끝이 0 V, 오른쪽 끝이 0.8 V입니다. Low일 때는 전압이 얼마나 더 올라가도 되는지, high일 때는 얼마나 더 내려가도 되는지 화살표로 표시했습니다.');
  add('03',()=>a['03'].render({r:20,c:5},false).charts[1],
    'Between crossings the equal-area rectangle rises above the horizontal line for the two DC probes.','두 신호가 기준 전압을 지나는 시각 사이에서 색칠한 부분과 면적이 같은 직사각형을 그리면 윗변이 두 DC 전류의 평균선보다 높습니다.',
    '20 ps ramp, 5 fF load. The red rectangle counts only charge removed between crossings. Its height is the time average. The purple line averages two fixed bias readings.','입력 상승 시간은 20 ps, load는 5 fF입니다. 빨간 직사각형의 넓이는 두 신호가 기준 전압을 지나는 시각 사이에 빠져나간 전하량이고, 높이는 그동안의 평균 전류입니다. 보라색 선은 미리 정한 두 전압 조건에서 잰 전류의 평균입니다.');
  add('03',()=>plot({x:[0,84],y:[10,35],xticks:[2,20,40,60,80],yticks:[10,15,20,25,30,35],xlabel:'Full input ramp (ps)',ylabel:'Delay at 5 fF (ps)',
    series:[{name:'Two DC probes',points:[[0,25.89],[84,25.89]],color:red,dash:'6 4'},{name:'ngspice',points:[[2,13.51],[20,18.40],[80,34.10]],color:blue,dots:true}]}),
    'At constant load a two-point estimate crosses the simulated delays.','Load가 같아도 입력이 빨리 올라갈 때는 delay를 실제보다 길게, 천천히 올라갈 때는 짧게 예측합니다.',
    'Only the dots are simulations. Joining them guides the eye. The horizontal estimate uses no information about the ramp.','시뮬레이션 결과는 파란 점 세 개입니다. 추세를 보기 쉽게 선으로 연결했습니다. 빨간 점선으로 그린 추정값에는 입력이 올라가는 시간이 반영되지 않습니다.');
  add('04',()=>plot({x:[20,80],y:[-20,60],xticks:[20,30,40,50,60,70,80],yticks:[-20,0,20,40,60],xlabel:'Time (ps)',ylabel:'Gate current (µA)',
    series:[{name:'Drain 20 ps later',color:blue,points:[[20,0],[30,0],[30,60],[50,60],[50,-20],[70,-20],[70,0],[80,0]]},
    {name:'Both rise together',color:orange,dash:'6 4',points:[[20,0],[30,0],[30,40],[50,40],[50,0],[80,0]]}]}),
    'Equal changes of gate charge with or without a negative pulse.','음의 전류가 흐르는 구간이 있어도 최종 전하 변화량은 같습니다.',
    'Both voltages rise by 0.8 V in 20 ps. When the drain starts at 50 ps the negative pulse subtracts from the positive area.','두 전압 모두 20 ps 동안 0.8 V 올라갑니다. Drain 전압이 50 ps에 오르기 시작하면 음의 전류 구간만큼 앞에서 공급한 전하량이 줄어듭니다.');
  function slices(){
    let b=text(18,28,'Channel charge per length  |q(x)|',21,ink,'start',600);
    for(let i=0;i<2;i++){
      const x=30+i*273, width=224, h=158, base=244;
      const p='M'+x+' '+base;
      // u*(1-u) is exactly a quadratic Bezier with its middle control point at (1/2,1/2).
      const profile=p+' v-'+h+(i?' l224 158':' h224 v158')+' Z';
      const area=p+(i?' q112 -79 224 0':' l224 -158 v158')+' Z';
      b+=t(x+112,66,i?'(b)  Triangular':'(a)  Uniform',ink,20)
        +path(profile,orange,2.5,'#ffe2bc')+path(area,blue,2.5,'#6b9bce')
        +line(x,base,x+width,base,ink,2)+line(x,base,x,base-h,ink,2)
        +t(x+20,271,'0',muted)+t(x+width-6,271,'L',muted)+t(x+112,271,'Position x',muted)
        +t(x+112,310,i?'Drain share: 1/3':'Drain share: 1/2',blue,20);
    }
    return svg(374,b+line(20,328,540,328,grid,1.4)
      +rect(43,342,24,17,'#6b9bce',blue)+text(78,357,'Drain: x/L',19,blue,'start',600)
      +rect(282,342,24,17,'#ffe2bc',orange)+text(317,357,'Source: 1 − x/L',19,orange,'start',600));
  }
  add('04',slices,'Blue is the drain share of the total area: half for uniform density and one third for a triangular profile.','전체 면적 가운데 파란색이 차지하는 비율은 균일한 분포에서 절반, 삼각형 분포에서 1/3입니다.',
    'At each position, split the height using the weights above. In (b) most of the charge is near the source, where the drain weight is small.','각 위치에서 그래프의 높이를 앞에서 구한 두 비율에 따라 나눴습니다. (b)에서는 전하가 source 근처에 몰려 있어 drain에 배정하는 몫이 작습니다.');
};
