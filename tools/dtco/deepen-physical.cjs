// Worked examples for the layout, timing and implementation articles.
'use strict';
module.exports = ({svg,rect,line,text,arrow,circle,poly,logic,palette},a)=>{
  const {ink,blue,orange,red,violet,grid,paper,muted}=palette;
  const pale='#e8f1fa', peach='#ffead3', sand='#efe7f9', gray='#eef2f5';
  const label=(x,y,s,c=ink,size=18)=>text(x,y,s,size,c,'middle',600);
  const left=(x,y,t,c=ink,size=18)=>text(x,y,t,size,c,'start',600);
  const add=(id,draw,alt,caption,index=a[id].diagrams.length)=>a[id].diagrams.splice(index,0,{draw,alt,caption});

  function nand(){
    const p=111,n=285;
    let b='';
    for(const [y,rail,tag,c,wash] of [[p,37,'VDD',orange,'#fff2e4'],[n,359,'VSS',blue,'#edf4fa']]){
      b+=text(85,rail+6,tag,18,ink,'end',600)+text(85,y+6,y===p?'PMOS':'NMOS',18,c,'end',600)
        +rect(104,y-32,392,64,wash,c,0,1.7)+rect(103,rail-10,394,20,muted,'none')
        +line(456,rail,456,y,muted,15);
    }
    for(const [x,end,name] of [[218,169,'A'],[382,496,'B']]){
      b+=rect(x-15,p-48,30,n-p+96,'#d7c9e9',violet)
        +line(end,208,x,208,violet,14)+label(end+(name==='A'?-21:21),215,name,violet,21);
    }
    // A metal jog crosses gate A without making contact. X needs no wire.
    b+=line(144,37,144,p,muted,15)
      +poly([[300,p],[300,166],[114,166],[114,n],[151,n]],blue,14)
      +label(334,p+7,'Y',blue,21)+label(180,n+7,'Y',blue,21)
      +label(300,n+7,'X',ink,21)
      +line(300,n-16,300,n-54,muted,1.5)+label(300,n-63,'Shared',ink);
    for(const [x,y] of [[144,p],[456,p],[456,n],[300,p],[151,n],[218,208],[382,208]])
      b+=rect(x-10,y-10,20,20,paper,ink,0,2)+rect(x-5,y-5,10,10,ink,'none');
    return svg(435,b+rect(58,397,18,18,'#d7c9e9',violet)+left(87,413,'Gates',violet)
      +rect(194,397,18,18,paper,ink)+rect(198,401,10,10,ink,'none')+left(224,413,'Contact')
      +line(365,406,392,406,blue,12)+left(406,413,'Output',blue));
  }
  add('11',nand,
    ['The output wire joins the shared PMOS drain to the left NMOS drain. The two NMOS share X between gates A and B.',
     '가운데 PMOS drain과 왼쪽 NMOS drain은 배선으로 연결됩니다. Gate A와 B 사이의 X는 두 NMOS가 공유합니다.'],
    ['NAND2, top view. Read the upper strip as VDD, Y, VDD and the lower one as Y, X, VSS. The blue wire crosses gate A without a contact. The NMOS pair shares the diffusion at X, so no wire is needed there.',
     'NAND2를 위에서 보면 위쪽은 왼쪽부터 VDD, Y, VDD이고 아래쪽은 Y, X, VSS입니다. 파란색 배선이 gate A와 교차하는 곳에는 contact이 없어 서로 연결되지 않습니다. 두 NMOS는 X에서 diffusion을 공유하므로 따로 배선을 놓을 필요가 없습니다.']);
  function heightBudget(){
    const scale=3.4,origin=35,right=origin+144*scale;
    let b='';
    for(const [i,parts] of [[0,[36,24,24,24,36]],[1,[36,18,12,18,36]]]){
      let x=origin,y=62+177*i;
      const total=parts.reduce((t,v)=>t+v,0);
      b+=left(x,y-29,(i?'(b)  ':'(a)  ')+(total/24)+' tracks ('+total+' nm)',ink,21);
      parts.forEach((p,j)=>{
        const w=p*scale,c=[muted,blue,violet,orange,muted][j];
        b+=rect(x,y,w,68,[gray,pale,sand,peach,gray][j],paper,0,0);
        if(j===1||j===3){
          for(let k=0;k<3;k++) b+=rect(x,y+8+21*k,w,10,c,'none',2);
        }else if(j!==2) b+=label(x+w/2,y+40,'Edge',muted,18);
        b+=line(x,y+73,x,y+83,muted,1.5)+line(x,y+78,x+w,y+78,muted,1.3)
          +label(x+w/2,y+103,p,c,19);
        x+=w;
      });
      b+=line(x,y+73,x,y+83,muted,1.5)+line(origin,y+68,origin,y,muted,1.5)
        +line(x,y,x,y+68,muted,1.5);
      if(i) b+=line(right,144,right,y+68,muted,1.5,'4 5')
        +line(x+2,y+34,right,y+34,muted,1.5)
        +label((x+right)/2,y+22,'24',ink,19);
    }
    for(const [x,c,t] of [[35,blue,'n sheet'],[190,violet,'Gap'],[294,orange,'p sheet']])
      b+=rect(x,373,16,14,c,'none')+left(x+24,387,t,c);
    return svg(406,b+text(right,387,'Unit: nm',18,muted,'end'));
  }
  add('12',heightBudget,
    ['Across the row, the widths change from 36, 24, 24, 24, 36 nm to 36, 18, 12, 18, 36 nm.',
     '왼쪽부터 각 구간의 폭이 36, 24, 24, 24, 36 nm에서 36, 18, 12, 18, 36 nm로 바뀝니다.'],
    ['The cell height runs left to right in this cross-section. Keeping both edge allowances fixed, two 6 nm reductions in sheet width and a 12 nm reduction in the gap save one 24 nm track.',
     '이 단면에서는 가로 길이가 cell 높이입니다. 양 끝에 남겨 둔 공간은 그대로 두고, n형과 p형 sheet의 폭을 각각 6 nm씩, 사이 간격을 12 nm 줄이면 track 하나에 해당하는 24 nm를 줄일 수 있습니다.']);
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
    ['Multiply the area under each profile by wire resistance per length. Dots mark midpoints. Every segment carries the charge for the 5 fF receiver.',
     '각 그래프 아래의 면적에 단위 길이당 배선 저항을 곱합니다. 점은 구간의 중간 지점부터 배선 끝까지 남은 capacitance를 표시합니다. 어느 구간에서도 receiver의 5 fF가 포함됩니다.'],1);

  function requestPulse(){
    const fall=156,rise=390,hi=74,lo=170;
    return svg(240,
      rect(rise-36,44,72,153,sand,'none')
      +label(fall,30,'Assert',ink,21)+label(rise,30,'Release',violet,21)
      +arrow(fall,40,fall,hi-7,muted)+arrow(rise,40,rise,hi-7,violet)
      +left(22,129,'Y',ink,23)
      +line(55,hi,fall,hi,orange,5)+line(fall,hi,fall,lo,ink,3)
      +line(fall,lo,rise,lo,blue,5)+line(rise,lo,rise,hi,ink,3)+line(rise,hi,529,hi,orange,5)
      +label((rise+fall)/2,145,'Write active',blue,20)
      +label(106,106,'High',orange)+label(478,106,'High',orange)
      +arrow(55,215,467,215,muted,1.7)+left(481,222,'Time',muted));
  }
  add('13',requestPulse,
    ['A low pulse on Y starts on the falling edge. A shaded band marks only the rising edge.',
     'Y가 내려가면서 low 펄스가 시작됩니다. 다시 올라가는 쪽에만 음영이 있습니다.'],
    ['The NAND pulls Y low through two NMOS devices to request a write. The shaded edge releases the request. The RC calculation uses the pull-up resistance for that edge.',
     'NAND의 NMOS 두 개를 통해 Y가 low로 내려가면 쓰기를 요청합니다. 음영을 넣은 곳에서 요청을 해제합니다. 이때는 출력 전압이 올라가므로 RC 계산에 pull-up 저항을 씁니다.']);

  function contactBoundary(){
    // Cut along source to drain. The two reference planes touch opposite
    // faces of the same contact, not two contacts in series.
    let b=rect(22,70,348,154,'#f9fafc','none')
      +rect(22,224,348,88,gray,muted)
      +rect(47,224,89,40,pale,blue)+rect(237,224,114,40,pale,blue)
      +label(92,251,'Source',blue)+label(294,251,'Drain',blue)
      +label(196,296,'Substrate',muted)
      +rect(136,214,101,10,peach,orange)+rect(136,166,101,48,sand,violet)
      +label(186,197,'Gate',violet)
      +rect(68,96,48,128,muted,'none')+rect(34,69,116,27,muted,'none')
      +rect(269,96,50,128,peach,orange)+rect(242,69,130,27,muted,'none')
      +label(305,50,'Local metal',muted)
      +label(432,151,'Contact',orange,19)+label(432,177,'40 Ω',orange,20)
      +line(319,158,383,158,orange,1.6);
    for(const [tag,y,col] of [['T',96,violet],['B',224,blue]]){
      b+=line(245,y,458,y,col,2.4,'7 4')+circle(294,y,5,col)
        +label(478,y+7,tag,col,21);
    }
    return svg(401,b+left(31,350,'T',violet,21)+left(65,350,'Contact inside transistor model')
      +left(31,384,'B',blue,21)+left(65,384,'Contact in extracted circuit'));
  }
  add('13',contactBoundary,
    ['The drain contact extends from B at the semiconductor to T at the underside of the local metal.',
     'Drain 쪽 contact는 반도체 표면의 B에서 local metal 아랫면의 T까지 이어집니다.'],
    ['Cross-section along the channel. Choose one reference plane at the drain. Moving the terminal from T to B moves the same 40 Ω from the transistor model into the extracted circuit.',
     'Channel을 따라 자른 단면입니다. Drain 단자를 T에서 B로 옮기면 contact 저항 40 Ω을 transistor 모델에서 빼서 layout에서 추출한 회로에 넣습니다.']);

  add('14',()=>a['14'].render({s:13.5,c:6.6},false).charts[1],
    ['Four interpolation weights for 13.5 ps and 6.6 fF: 15%, 60%, 5% and 20%.',
     '13.5 ps, 6.6 fF 조건에서 네 점에 적용하는 가중치는 15%, 60%, 5%, 20%입니다.'],
    ['Rows list the four simulation points. Bar length is the fraction of each delay used in the sum, not the delay itself.',
     '네 줄은 시뮬레이션한 네 가지 조건입니다. 막대 길이는 delay 자체가 아니라 각 delay에 곱하는 가중치입니다.']);
  function sampled(){
    const x=t=>137+1.01*t;
    let b='';
    // Clock arrival at each register, then the sampled input and the delayed
    // output at the capture register. Only the horizontal traces encode level.
    for(const t of [0,300]) b+=line(x(t),36,x(t),103,muted,1.4,'4 4')+label(x(t),25,t,muted,18);
    for(const [t,y] of [[20,133],[140,232],[320,133],[360,315]]){
      b+=line(x(t),y,x(t),391,muted,1.4,'4 4')+label(x(t),414,t,muted,18);
    }
    for(const [y,name] of [[96,'Launch'],[176,'Capture'],[275,'D'],[355,'Q']]){
      b+=left(17,y-12,name,ink,19)+line(x(-25),y,x(395),y,grid,1.2);
      if(y<200){
        const t=y===96?0:20;
        b+=logic([[-25,y],[t,y],[t,y-36],[t+150,y-36],[t+150,y],[t+300,y],[t+300,y-36],[395,y-36]].map(([t,u])=>[x(t),u]),y);
      }else{
        const t=y===275?140:360;
        b+=logic([[x(-25),y],[x(t),y],[x(t),y-36],[x(395),y-36]],y);
      }
    }
    b+=circle(x(20),275,7,blue,paper,1.6)+circle(x(320),239,7,orange,paper,1.6)
      +label(x(20)+43,261,'D = 0',blue,18)+label(x(320)-42,225,'D = 1',orange,18);
    return svg(468,b+label(280,450,'Time from launch (ps)',ink,19));
  }
  add('15',sampled,
    ['The receiving register samples low at 20 ps and high at 320 ps. Its Q changes at 360 ps, not when D rises at 140 ps.',
     '받는 쪽 register가 20 ps에 low, 320 ps에 high를 읽습니다. Q는 D가 올라가는 140 ps가 아니라 360 ps에 바뀝니다.'],
    ['The upper traces are the two clocks. D and Q belong to the receiving register. The dots mark the value sampled at each rising clock edge. Orange is high and blue is low.',
     '위의 두 파형은 clock입니다. 아래 D와 Q는 받는 쪽 register의 입력과 출력입니다. 점은 clock이 상승할 때마다 읽은 값입니다. 주황색은 high, 파란색은 low입니다.'],1);

  function io(){
    let b='';
    const x=t=>40+60*t;
    for(const [i,split,name] of [[0,1.6,'Input pin to register'],[1,6.4,'Register to output pin']]){
      const y=116+i*214,p=x(split);
      b+=left(24,y-83,(i?'(b)  ':'(a)  ')+name,ink,21)
        +line(40,y-32,520,y-32,grid,2)
        +line(p,y-47,p,y+58,muted,1.6,'4 4')+rect(p-6,y-38,12,12,paper,muted,0,2)
        +label(p,y-50,i?'Output':'Input',muted,18);
      const q=i?40:520;
      b+=rect(q-23,y-58,46,48,'#edf4fa',blue,0,2)
        +label(q,y-27,'FF',blue,18)+arrow(i?63:p+6,y-32,i?p-6:497,y-32,blue,2.5)
        +arrow(i?p+6:40,y-32,i?520:p-6,y-32,violet,2.5);
      for(const [j,t,w] of [[0,0,split],[1,split,8-split]]){
        const ext=i===j;
        b+=rect(x(t),y,60*w,46,ext?sand:pale,ext?violet:blue)
          +label(x(t+w/2),y+30,w.toFixed(1)+' ns',ext?violet:blue,19);
      }
      for(const u of [0,split,8]) b+=text(x(u),y+81,u+' ns',18,muted);
    }
    return svg(489,b+line(24,445,536,445,grid,1.5)
      +rect(67,459,16,16,sand,violet)+left(93,474,'External I/O',violet)
      +rect(304,459,16,16,pale,blue)+left(330,474,'Inside block',blue));
  }
  add('16',io,
    ['Two 8 ns budgets. Input data arrives at the pin at 1.6 ns. Output data is due at its pin by 6.4 ns.',
     '두 경로의 주기는 각각 8 ns입니다. 입력은 1.6 ns에 pin에 도착하고, 출력은 6.4 ns까지 pin에 도착해야 합니다.'],
    ['The dashed line locates the block boundary in each 8 ns budget. With aligned clock references, the same 1.6 ns external allowance falls before the input pin or after the output pin, on separate paths.',
     '점선은 각 경로에서 신호가 block 경계를 지나는 시각입니다. 두 clock의 기준 시각이 같다면 8 ns 중 외부에 할당한 1.6 ns는 입력 경로에서는 pin에 도착하기 전, 출력 경로에서는 pin을 지난 뒤에 해당합니다.']);
  function legalize(){
    const x=i=>30+50*i;
    let b='';
    for(const [i,tag] of ['Two free sites, neither next to U','Move X one site to the right','Widen U and place the buffer'].entries()){
      const y=81+i*142;
      b+=left(29,y-47,['(a)  ','(b)  ','(c)  '][i]+tag,ink,21)
        +rect(x(0),y,500,63,'#f7f9fb',grid);
      for(let j=0;j<10;j++){
        if(!i) b+=text(x(j+.5),y-12,j+1,17,muted);
        b+=line(x(j),y-6,x(j),y+70,grid,1.5);
      }
      b+=line(x(10),y-6,x(10),y+70,grid,1.5);
      // Hatch only the unoccupied sites, with integral offsets at both edges.
      for(const j of [[6,7],[4,7],[]][i]){
        for(let k=-54;k<50;k+=10){
          const l=Math.max(k,0),r=Math.min(k+63,50);
          b+=line(x(j)+l,y+l-k,x(j)+r,y+r-k,'#c4d0d9',1.5);
        }
      }
      const cells=[[0,2,'Driver',muted,gray],[2,2+(i===2),'U',blue,pale],
        [i?5:4,2,'X',violet,sand],[8,2,'Y',muted,gray]];
      if(i===2) cells.push([7,1,'Buf',orange,peach]);
      for(const [j,n,t,c,wash] of cells){
        b+=rect(x(j)+1,y+1,n*50-2,61,wash,c,0,1.7)+label(x(j+n/2),y+39,t,c,t==='Buf'?18:20);
      }
      if(i===1) b+=arrow(x(5),y-19,x(6),y-19,violet,2.5);
      if(i===2) b+=line(x(4),y+4,x(4),y+59,blue,1.5,'5 4')
        +arrow(x(4)+1,y-19,x(5)-1,y-19,blue,2.5);
    }
    return svg(468,b+line(x(4),445,x(5),445,blue,2)+line(x(4),440,x(4),450,blue)
      +line(x(5),440,x(5),450,blue)+left(x(5)+14,451,'One site',blue));
  }
  add('17',legalize,
    ['Shifting X to sites 6 and 7 frees site 5 for U. The buffer fits in site 8.',
     'X를 6번과 7번 자리에 옮기면 U가 5번 자리까지 쓸 수 있고 8번 자리에는 buffer가 들어갑니다.'],
    ['Hatching marks free sites. The arrows show the shift of X and the extension of U. The buffer is on a different signal. Placement next to another cell does not imply an electrical connection.',
     '빗금은 빈자리입니다. X를 오른쪽으로 한 칸 옮기면 그만큼 U를 키울 수 있습니다. Buffer는 다른 신호에 쓰입니다. Cell이 나란히 있다고 해서 서로 연결된 건 아닙니다.']);
};
