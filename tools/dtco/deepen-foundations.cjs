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
      const A=4*(L+1), B=400*(L+1.3)/110, end=1.08*Math.max(A,B);
      const Y=68+182*j,X=x=>64+x*278/end;
      b+=t(198,Y-12,L+' fF load')+line(64,Y,64,Y+112,muted)
        +line(64,Y+96,346,Y+96,muted,1.5,'5 4')+t(34,Y+6,'0.8',muted)+t(34,Y+102,'0.4',muted)
        +line(64,Y,346,Y,grid,1.5)+t(65,Y+131,'0',muted)+t(188,Y+131,'Time (ps)',muted)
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
    'Solid blue: A. Dashed orange: B. The time scale changes between rows. Compare the two slopes within each row.','파란 실선이 A, 주황 점선이 B입니다. 위아래의 시간 축 범위가 다르니 같은 줄 안에서 두 기울기를 비교하세요.');
  add('01',()=>plot({x:[0,12],y:[.38,.82],xticks:[0,2,4,6,8,10,12],yticks:[.4,.5,.6,.7,.8],xlabel:'Elapsed time (ps)',ylabel:'Output voltage (V)',
    series:[{points:[[0,.6],[4,.6],[4,.38]],color:muted,dash:'4 4',width:1.5},{name:'100 µA',points:[[0,.8],[4,.6]],color:blue,width:4},{name:'50 µA',points:[[4,.6],[12,.4]],color:orange,width:4}],
    dots:[{x:4,y:.6,color:ink},{x:12,y:.4,color:orange}]}),
    'Voltage falls 0.2 V in 4 ps and another 0.2 V in 8 ps.','처음 0.2 V 내려가는 데는 4 ps, 다음 0.2 V에는 8 ps가 걸립니다.',
    'Same voltage drop and charge in each segment. Halving the current doubles the time spent in the second segment.','전압이 같은 폭으로 내려가면 빠져나간 전하량도 같습니다. 뒤 구간에서는 전류가 절반으로 줄어 시간이 두 배 걸립니다.');
  function access(){
    let b='';
    for(let i=0;i<2;i++){
      const x=i*273;b+=t(x+143,28,i?'Pin moved':'Original pin')
        +rect(x+26,48,232,211,'#f4f7fa',grid,7)+rect(x+99,49,88,209,'#fbe5ec','none')
        +line(x+143,50,x+143,258,red,14)
        +t(x+77,145,'Other',red,16)+t(x+77,165,'net',red,16);
      const pin=i?220:177;
      b+=line(x+pin,83,x+pin,216,i?orange:blue,4,i?'':'5 5')+circle(x+pin,83,6,i?orange:blue)
        +rect(x+pin-9,207,18,18,i?orange:blue,'none')+t(x+pin,247,'Pin',i?orange:blue);
    }
    return svg(309,b+rect(67,278,27,17,'#fbe5ec','none')+text(103,293,'Spacing required around the other net',18,red,'start'));
  }
  add('01',access,'Moving the pin to the right clears the spacing band around another wire.','Pin을 오른쪽으로 옮기면 옆 배선과 필요한 간격을 확보할 수 있습니다.',
    'One metal layer. A net is a set of terminals to be connected. The dashed approach violates spacing even without touching the red wire.','금속층 하나를 위에서 본 그림입니다. 서로 연결해야 하는 단자들을 net이라고 합니다. 점선 경로는 빨간 배선에 닿지 않아도 최소 간격을 지키지 못합니다.');
  function switches(){
    let b='';
    for(const i of [0,1,2]) {
      const x=86+189*i;
      if(i)b+=line(x-92,12,x-92,301,grid,1.5);
      b+=t(x+6,28,'Input '+(i*.4).toFixed(1)+' V')+t(x,67,'VDD',muted)+line(x-18,76,x+18,76)+line(x,76,x,95)
        +line(x,135,x,201)+line(x,241,x,264)+line(x-14,264,x+14,264)+line(x-8,270,x+8,270)
        +line(x,168,x+58,168)+circle(x,168,5,ink)+t(x+44,158,'Out',ink,17)
        +t(x,302,['High','Both on','Low'][i],i===1?red:i===0?orange:blue);
      for(const [y,p] of [[115,true],[221,false]]) {
        const on=p?i!==2:i!==0, c=on?(p?orange:blue):muted;
        b+=circle(x,y-20,4,paper,c,2)+circle(x,y+20,4,paper,c,2)+line(x,y-16,x+(on?0:23),y+16,c,3)
          +t(x-46,y+6,p?'PMOS':'NMOS',c,16);
        if(on)b+=arrow(x+23,y-17,x+23,y+17,c,2.6);
      }
    }
    return svg(322,b);
  }
  add('02',switches,'PMOS only, both channels, and NMOS only for three gate biases.','입력에 따라 PMOS만, 둘 다, NMOS만 켜지는 세 경우입니다.',
    'A closed switch marks a conducting channel, not a short. Arrows show possible current direction. At either settled rail the current is zero in this model.','스위치를 닫은 표시는 channel이 생겼다는 뜻이지 저항이 0이라는 뜻은 아닙니다. 화살표는 전류가 흐를 수 있는 방향입니다. 출력이 전원 전압이나 ground에 도달하면 이 모델에서 전류는 0입니다.');
  const current=v=>{const d=Math.min(.15,v);return 1000*(.15*d-d*d/2)*(1+.05*v)};
  const net=v=>current(.8-v)-current(v);
  add('02',()=>plot({x:[.08,.72],y:[-3,3],xticks:[.1,.2,.3,.4,.5,.6,.7],yticks:[-3,-2,-1,0,1,2,3],xlabel:'Trial output (V)',ylabel:'Net charging current (µA)   ·   input 0.4 V',
    series:[{name:'Output rises',points:curve(.08,.4,net),color:orange,width:4},{name:'Output falls',points:curve(.4,.72,net),color:blue,width:4}],dots:[.1,.4,.7].map(x=>({x,y:net(x),color:x===.4?red:x<.4?orange:blue}))}),
    'Net current changes sign at 0.4 V.','출력 전압이 0.4 V를 지날 때 두 전류의 차이가 부호를 바꿉니다.',
    'The middle part of the output range, with the input held fixed. Both sides push the output toward the red dot.','입력을 고정하고 출력 전압 범위 중 가운데 부분을 확대했습니다. 어느 쪽에서 시작해도 출력 전압이 빨간 점에 가까워집니다.');
  function levels(){
    const X=v=>42+595*v,ol=.0374,il=.3609,ih=.4391,oh=.7626;
    let b=t(280,28,'Driver output (V)')+t(280,303,'Receiver input (V)');
    for(const [y,l,h] of [[80,ol,oh],[212,il,ih]]){
      const dir=y===80?-1:1;
      b+=rect(42,y,476,36,'#edf1f5','none')+rect(42,y,X(l)-42,36,blue,'none')+rect(X(h),y,518-X(h),36,orange,'none')
        +t(X(l)+(dir<0?35:-31),y+24+dir*36,(dir<0?'VOL  ':'VIL  ')+l.toFixed(3),blue)
        +t(X(h)-(dir<0?35:-31),y+24+dir*36,(dir<0?'VOH  ':'VIH  ')+h.toFixed(3),orange);
      for(const v of [l,h])b+=line(X(v),y+(dir===1?36:0),X(v),163,dir===1?muted:ink,1.4,'4 4');
    }
    return svg(320,b+t(280,105,'No promise',muted)+t(108,237,'Low',paper)+t(452,237,'High',paper)
      +arrow(X(ol),163,X(il),163,blue,3)+arrow(X(oh),163,X(ih),163,orange,3)+t(159,151,'+0.324 V',blue)+t(401,151,'−0.324 V',orange));
  }
  add('02',levels,'Output guarantees lie inside the receiver input ranges.','출력 전압의 허용 범위가 다음 gate에서 받아들일 수 있는 입력 범위 안에 들어갑니다.',
    'The two strips share a 0 to 0.8 V scale. The arrows start at the worst guaranteed output and end at the corresponding input limit.','두 줄 모두 왼쪽 끝이 0 V, 오른쪽 끝이 0.8 V입니다. 화살표는 출력 범위에서 가장 불리한 값부터 다음 입력의 한계까지 그렸습니다.');
  add('03',()=>a['03'].render({r:20,c:5},false).charts[1],
    'Shaded net current and equal-area rectangle between the two midpoint crossings.','두 신호가 각각 기준 전압을 지나는 시각 사이에서 전류 곡선 아래의 면적과 점선 직사각형의 넓이가 같습니다.',
    '20 ps input ramp, 5 fF load. The unshaded current after the output midpoint still discharges the load but does not enter this delay.','입력은 20 ps 동안 올라가고 load는 5 fF입니다. 출력이 절반을 지난 뒤에도 전류는 흐르지만 그 구간은 delay에 포함하지 않습니다.');
  add('03',()=>plot({x:[0,84],y:[0,40],xticks:[2,20,40,60,80],yticks:[0,10,20,30,40],xlabel:'Full input ramp (ps)',ylabel:'Delay at 5 fF (ps)',
    series:[{name:'Two DC probes',points:[[0,25.89],[84,25.89]],color:red,dash:'6 4'},{name:'ngspice',points:[[2,13.51],[20,18.40],[80,34.10]],color:blue,dots:true}]}),
    'At constant load a two-point estimate crosses the simulated delays.','Load가 같아도 입력이 빨리 올라갈 때는 delay를 실제보다 길게, 천천히 올라갈 때는 짧게 예측합니다.',
    'Only the dots are simulations. Joining them guides the eye. The horizontal estimate uses no information about the ramp.','시뮬레이션 결과는 파란 점 세 개입니다. 추세를 보기 쉽게 선으로 연결했습니다. 빨간 점선으로 그린 추정값에는 입력이 올라가는 시간이 반영되지 않습니다.');
  add('04',()=>plot({x:[20,80],y:[-30,70],xticks:[20,30,40,50,60,70,80],yticks:[-20,0,20,40,60],xlabel:'Time (ps)',ylabel:'Gate current (µA)',
    series:[{name:'Drain 20 ps later',color:blue,points:[[20,0],[30,0],[30,60],[50,60],[50,-20],[70,-20],[70,0],[80,0]]},
    {name:'Both rise together',color:orange,dash:'6 4',points:[[20,0],[30,0],[30,40],[50,40],[50,0],[80,0]]}]}),
    'Equal changes of gate charge with or without a negative pulse.','음의 전류가 흐르는 구간이 있어도 최종 전하 변화량은 같습니다.',
    'Both voltages rise by 0.8 V in 20 ps. When the drain starts at 50 ps the negative pulse subtracts from the positive area.','두 전압 모두 20 ps 동안 0.8 V 올라갑니다. Drain 전압이 50 ps에 오르기 시작하면 음의 전류 구간만큼 앞에서 공급한 전하량이 줄어듭니다.');
  function slices(){
    let b=t(280,27,'Channel charge magnitude per length');
    for(let i=0;i<2;i++){
      const x=34+i*268;
      b+=t(x+110,63,i?'Triangular':'Uniform')+path('M'+x+' 209v-125'+(i?'l222 125':'h222v125')+'Z',blue,2,'#e4eef8');
      for(let j=0;j<45;j++){
        const u=(j+.5)/45,h=125*(i?1-u:1);
        b+=rect(x+222*j/45,209-u*h,222/45+.2,h*u,orange,'none');
      }
      b+=line(x,209,x+222,209,ink)+t(x+24,235,'Source',muted,16)+t(x+202,235,'Drain',muted,16)+t(x+111,273,i?'Drain share: 1/3':'Drain share: 1/2',orange);
    }
    return svg(292,b);
  }
  add('04',slices,'Orange area is the integral of the local charge magnitude times the drain weight.','각 지점의 전하량에 drain 가중치를 곱해 더한 값이 주황색 면적입니다.',
    'At the drain the weight is largest. In the triangular example the charge density there vanishes. Orange is a weighted share, not a physical layer.','Drain 쪽 끝에서 가중치는 가장 크지만 삼각형 분포에서는 그곳의 전하 밀도가 0입니다. 주황색은 계산에 쓰는 면적이지 별도의 물질층이 아닙니다.');
};
