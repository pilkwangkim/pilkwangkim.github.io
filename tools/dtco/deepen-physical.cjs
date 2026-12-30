// Worked examples for the layout, timing and implementation articles.
'use strict';
module.exports = ({svg,rect,line,text,arrow,circle,poly,logic,palette},a)=>{
  const {ink,blue,orange,red,violet,grid,paper,muted}=palette;
  const pale='#e8f1fa', peach='#ffead3', sand='#efe7f9', gray='#eef2f5';
  const label=(x,y,s,c=ink,size=18)=>text(x,y,s,size,c,'middle',600);
  const left=(x,y,t,c=ink,size=18)=>text(x,y,t,size,c,'start',600);
  const add=(id,draw,alt,caption,index=a[id].diagrams.length)=>a[id].diagrams.splice(index,0,{draw,alt,caption});

  function nand(){
    let b=label(280,28,'NAND2   ·   diffusion nodes');
    for(const [y,tag,wash,c] of [[79,'PMOS',peach,orange],[195,'NMOS',pale,blue]]){
      b+=left(15,y+36,tag,c)+rect(90,y,445,60,wash,c,3);
    }
    for(const [x,t] of [[225,'A'],[401,'B']]){
      b+=rect(x-14,61,28,213,sand,violet,1,2)+label(x,52,t,violet,20);
    }
    for(const [x,y,name,c] of [[152,116,'VDD',orange],[313,116,'Y',orange],[475,116,'VDD',orange],
      [152,232,'Y',blue],[313,232,'X',blue],[475,232,'GND',blue]]) b+=label(x,y,name,c,21);
    return svg(322,b+label(313,175,'Gates',violet)+label(280,305,'X   ·   internal node between the two NMOS',ink,17));
  }
  add('11',nand,
    ['From left to right, the diffusion regions connect to VDD, Y and VDD above and to Y, X and ground below.',
     '위쪽 diffusion은 왼쪽부터 VDD, Y, VDD에 연결되고 아래쪽은 Y, X, ground에 연결됩니다.'],
    ['In this example the PMOS devices share the output region Y and the NMOS devices share the internal node X. The gate order is illustrative. Wiring between regions with the same label is omitted.',
     'PMOS 두 개는 출력 Y를, NMOS 두 개는 내부 node X를 공유합니다. Gate 순서는 한 가지 예입니다. 같은 이름의 영역을 잇는 배선은 생략했습니다.']);

  function heightBudget(){
    let b=label(280,28,'Across a row   ·   lengths in nm');
    for(const [i,parts] of [[0,[36,24,24,24,36]],[1,[36,18,12,18,36]]]){
      let x=32,y=78+114*i;
      const total=parts.reduce((t,v)=>t+v,0);
      b+=left(x,y-14,total+' nm   /   '+(total/24)+' tracks');
      parts.forEach((p,j)=>{
        const w=p*3.4;
        b+=rect(x,y,w,52,[gray,pale,sand,peach,gray][j],paper)
          +label(x+w/2,y+33,p,[muted,blue,violet,orange,muted][j],20);
        x+=w;
      });
      if(i) b+=line(x,175,521.6,175,red,2)+line(x,169,x,181,red)+line(521.6,169,521.6,181,red)
        +label((x+521.6)/2,161,'24',red);
    }
    for(const [x,c,t] of [[25,muted,'Edges'],[155,blue,'n sheet'],[298,violet,'Gap'],[402,orange,'p sheet']])
      b+=rect(x,276,16,16,c,'none',2)+left(x+24,290,t,c);
    return svg(311,b);
  }
  add('12',heightBudget,
    ['A 144 nm row and a 120 nm row with the same edge allocations but different sheet widths and separation.',
     '양 끝의 공간은 같고 sheet의 폭과 간격이 서로 다른 144 nm, 120 nm짜리 두 줄입니다.'],
    ['Read left to right across the cell height. The 24 nm reduction comes from both channels and the gap between them. The widths are illustrative.',
     '왼쪽에서 오른쪽으로 cell 높이를 따라가 보세요. Channel 두 개의 폭과 그 사이의 간격을 합해 24 nm를 줄인 예입니다.']);

  function downstream(){
    const x=u=>62+4.68*u,y=v=>286-9.1*v;
    let b=left(18,26,'Capacitance downstream (fF)');
    for(let u=0;u<100;u+=25){
      const v=25-u/5;
      b+=rect(x(u),y(v),117,y(0)-y(v),pale,blue,0,1.6);
    }
    for(let v=0;v<=25;v+=5){
      b+=text(46,y(v)+6,v,17,muted,'end')+line(x(0),y(v),x(100),y(v),grid,1,'4 5');
    }
    for(let u=0;u<=100;u+=25) b+=label(x(u),310,u,muted,17);
    b+=line(x(0),y(25),x(100),y(5),orange,3.6);
    for(let u=12.5;u<100;u+=25){
      const v=25-u/5;
      b+=circle(x(u),y(v),5.4,orange,paper,1.5)+label(x(u),y(v)+30,v,orange,17);
    }
    b+=label(288,339,'Position along wire (µm)')
      +rect(36,361,18,16,pale,blue)+left(64,375,'Four sections',blue)
      +line(302,369,342,369,orange,3.6)+left(353,375,'Uniform line',orange);
    return svg(392,b);
  }
  add('13',downstream,
    ['Four constant levels descend above a line that slopes from 25 fF down to the 5 fF receiver.',
     '계단 모양 아래쪽에서 직선이 25 fF부터 receiver의 5 fF까지 일정하게 내려갑니다.'],
    ['Multiply the area under each profile by the wire resistance per length. Each dot gives the downstream capacitance at the middle of a section. The 5 fF receiver is always ahead of us.',
     '각 그래프 아래의 면적에 단위 길이당 배선 저항을 곱하면 됩니다. 점은 각 구간의 한가운데에서 본 오른쪽 전체의 capacitance입니다. 배선 끝의 receiver 5 fF가 항상 포함됩니다.'],1);

  add('14',()=>a['14'].render({s:13.5,c:6.6},false).charts[1],
    ['Four interpolation weights for 13.5 ps and 6.6 fF: 15%, 60%, 5% and 20%.',
     '13.5 ps, 6.6 fF 조건에서 네 점에 적용하는 가중치는 15%, 60%, 5%, 20%입니다.'],
    ['Rows list the four simulation points. Bar length is the fraction of each delay used in the sum, not the delay itself.',
     '네 줄은 시뮬레이션한 네 가지 조건입니다. 막대 길이는 delay 자체가 아니라 각 delay에 곱하는 가중치입니다.']);
  function sampled(){
    const x=t=>128+1.04*t;
    let b='';
    for(const [t,y,v,c] of [[0,35,0,blue],[300,35,300,blue],[20,175,20,orange],[320,175,320,orange],[140,175,140,violet],[360,175,360,ink]]){
      b+=line(x(t),y,x(t),t===0||t===300?91:306,c,1.35,'4 5')
        +label(x(t),y===35?25:328,v,c,16);
    }
    for(const [y,name,c] of [[92,'Launch',blue],[158,'Capture',orange],[224,'D',violet],[290,'Q',ink]]){
      b+=left(12,y-10,name,c)+line(x(-25),y,x(395),y,grid);
      if(y<200){
        const t=y===92?0:20;
        b+=logic([[-25,y],[t,y],[t,y-36],[t+150,y-36],[t+150,y],[t+300,y],[t+300,y-36],[395,y-36]].map(([t,u])=>[x(t),u]),y);
      }else{
        const t=y===224?140:360;
        b+=logic([[x(-25),y],[x(t),y],[x(t),y-36],[x(395),y-36]],y);
      }
    }
    for(const [t,y] of [[20,224],[320,188]]) b+=circle(x(t),y,6.3,y===224?blue:orange,paper,1.5);
    return svg(376,b+label(280,359,'Time from launch (ps)'));
  }
  add('15',sampled,
    ['The receiving register samples low at 20 ps and high at 320 ps. Its Q changes at 360 ps, not when D rises at 140 ps.',
     '받는 쪽 register가 20 ps에 low, 320 ps에 high를 읽습니다. Q는 D가 올라가는 140 ps가 아니라 360 ps에 바뀝니다.'],
    ['A successful transfer. The upper traces are the two clocks; D and Q both belong to the receiving register. Dots on D mark samples, not transitions.',
     '정상적인 전달 예입니다. 위의 두 파형은 clock이며 D와 Q는 모두 받는 쪽 register의 신호입니다. D 위의 점은 입력을 읽는 순간을 표시합니다.'],1);

  function io(){
    let b=label(280,31,'One cycle   ·   aligned references');
    const x=t=>40+60*t;
    for(const [i,split,name] of [[0,1.6,'Input pin to register'],[1,6.4,'Register to output pin']]){
      const y=84+i*127;
      b+=left(40,y-15,name);
      for(const [j,t,w] of [[0,0,split],[1,split,8-split]]){
        const ext=i===j;
        b+=rect(x(t),y,60*w,46,ext?sand:pale,ext?violet:blue,1)
          +label(x(t+w/2),y+30,w.toFixed(1)+' ns',ext?violet:blue);
      }
      for(const u of [0,split,8]) b+=text(x(u),y+69,u,17,muted);
    }
    return svg(341,b+rect(69,306,16,16,sand,violet)+left(95,320,'External I/O',violet)
      +rect(295,306,16,16,pale,blue)+left(321,320,'Inside block',blue));
  }
  add('16',io,
    ['Two independent 8 ns path budgets, each reserving 1.6 ns outside the block.',
     '서로 다른 두 경로에서 8 ns 중 각각 1.6 ns를 block 외부에 할당합니다.'],
    ['Input and output constraints act at opposite ends of different paths. Times in ns are relative to an aligned launch reference.',
     '입력 경로에서는 block에 신호가 도착하기 전까지, 출력 경로에서는 신호가 block을 떠난 뒤에 보라색 구간만큼 시간이 필요합니다. 가로축은 두 clock의 기준 시각이 같다고 가정했을 때의 시간(ns)입니다.']);

  function legalize(){
    let b='';
    const x=i=>30+50*i;
    for(const [i,tag] of ['Two spare sites, neither beside U','Move X by one site','Resize U and insert a buffer'].entries()){
      const y=59+109*i;
      b+=left(30,y-20,tag);
      for(let j=0;j<10;j++) b+=rect(x(j),y,50,50,gray,paper);
      const cells=[[0,2,'Driver',muted],[2,2+(i===2),'U',blue],[i?5:4,2,'X',violet],[8,2,'Y',muted]];
      if(i===2) cells.push([7,1,'Buf',orange]);
      for(const [j,n,t,c] of cells){
        b+=rect(x(j)+1,y+1,n*50-2,48,c,'none',3)+label(x(j+n/2),y+32,t,paper);
      }
      for(let j=0;j<=10;j++) b+=line(x(j),y+51,x(j),y+58,muted,1.7);
    }
    return svg(350,b);
  }
  add('17',legalize,
    ['A ten-site row. Shifting X makes room to widen U by one site and insert a one-site buffer.',
     '열 칸짜리 줄에서 X를 옮기면 U를 한 칸 키우고 buffer 한 개를 넣을 수 있습니다.'],
    ['Each tick interval is one placement site. Gray gaps are unused sites. The buffer belongs to a different signal; neighboring cells need not be electrically connected.',
     '눈금 한 칸이 site 하나이며 밝은 회색은 빈자리입니다. Buffer는 다른 신호에 쓰입니다. 서로 이웃한 cell이 반드시 전기적으로 연결되는 것은 아닙니다.']);
};
