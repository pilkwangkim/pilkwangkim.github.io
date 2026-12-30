'use strict';
module.exports = ({svg,line,arrow,rect,circle,text,poly,curve,palette},a)=>{
  const {orange,blue,red,violet,ink,muted,paper,grid}=palette;
  const label=(x,y,s,c=ink,z=18)=>text(x,y,s,z,c,'middle',600);
  const columns=[250,450];
  function array(){
    let b=label(82,31,'Address: 10',violet)+arrow(82,42,82,64,violet,2.5)
      +rect(12,64,140,279,'#f1edf7',violet,6)
      +label(47,191,'Row',violet,17)+label(54,212,'decoder',violet,17);
    for(const x of columns){
      for(const d of [-65,65]){
        b+=label(x+d,32,d<0?'BL':'BLB',muted)+line(x+d,45,x+d,367,muted,2.3);
      }
      b+=rect(x-83,367,166,40,'#f1edf7',violet,6)+label(x,393,'Sense amp',violet)
        +arrow(x,407,x,430,ink)+label(x,454,x===250?'0':'1',x===250?blue:orange,23);
    }
    for(let i=0;i<4;i++){
      const active=i===2, c=active?orange:blue,y=76+71*i;
      b+=label(121,y+6,'WL'+i,c,17)+line(152,y,450,y,c,active?3.4:2);
      for(const x of columns){
        b+=circle(x,y,4,c)+line(x,y,x,y+14,c,2.6)
          +rect(x-40,y+14,80,38,active?'#fff2df':'#f0f4f7',active?orange:muted,4)
          +label(x,y+40,active?(x===250?'0':'1'):'6T',active?(x===250?blue:orange):muted,active?21:17);
        for(const s of [-1,1]){
          b+=line(x+65*s,y+33,x+40*s,y+33,muted)+circle(x+65*s,y+33,3.8,muted);
        }
      }
    }
    return svg(468,b);
  }
  function read(){
    let b='';
    for(const [x,t] of [[112,'Precharge'],[253,'Evaluate'],[361,'Sense'],[483,'Restore']])
      b+=label(x,30,t,t==='Sense'?violet:ink,17);
    for(const x of [174,361,407]){
      b+=line(x,44,x,323,x===361?violet:muted,1.7,'5 5');
    }
    for(const [y,t] of [[110,'WL'],[213,'BL'],[314,'Q']]){
      b+=label(31,y-19,t,y===213?muted:ink)+line(66,y,539,y,grid,1.5)
        +line(66,y-57,539,y-57,grid,1.5);
    }
    b+=poly([[66,110],[174,110],[182,53]],blue,3.4)+line(182,53,399,53,orange,3.4)
      +poly([[399,53],[407,110],[539,110]],blue,3.4)
      +poly([[66,156],[181,156],[235,161],[361,170],[407,173],[428,173],[458,159],[475,156],[539,156]],red,3.4)
      +line(66,156,539,156,orange,2.6,'7 5')+label(505,144,'BLB',orange)
      +label(269,202,'BL falls',red)
      +poly([[66,314],[176,314],[190,301],[204,298],[399,300],[409,311],[424,314],[539,314]],blue,3.4)
      +label(266,282,'Q stays low',blue)
      +circle(361,170,5,red,paper,1.5)+circle(361,156,5,orange,paper,1.5)
      +arrow(66,342,539,342,muted)+label(296,367,'Time',muted);
    return svg(381,b);
  }
  function write(){
    const gu=.10,C=2,V=.8,xc=8*Math.log(6),X=t=>64+t*15.5,Y=v=>306-v*280;
    const voltage=(t,ga)=>V*(gu+ga*Math.exp(-t*(gu+ga)/C))/(gu+ga);
    let b=label(280,28,'Fixed pull-up: 0.10 mS    ·    C = 2 fF')
      +text(20,62,'Q̅ voltage (V)',18,ink,'start',600);
    for(let j=0;j<=4;j++){
      const v=j*.2;
      b+=line(X(0),Y(v),X(30),Y(v),grid,1.4)+text(52,Y(v)+6,v.toFixed(1),17,muted,'end');
    }
    for(let t=0;t<=30;t+=5) b+=text(X(t),331,t,17,muted);
    for(const [ga,c] of [[.05,violet],[.15,blue]]){
      b+=poly(curve(0,30,t=>voltage(t,ga)).map(([t,v])=>[X(t),Y(v)]),c,3.5);
    }
    b+=line(64,82,64,306,muted)+line(64,306,529,306,muted)
      +line(X(0),Y(.4),X(30),Y(.4),red,2.3,'6 5')
      +line(X(xc),Y(.4),X(xc),306,red,1.7,'5 4')+circle(X(xc),Y(.4),6,red,paper,1.5)
      +label(224,243,'14.33 ps',red)+label(446,112,'0.05 mS',violet)
      +label(464,240,'0.15 mS',blue)+label(288,361,'Time after access turns on (ps)');
    return svg(382,b);
  }
  a['22'].diagrams.push(
    {draw:array,
      alt:['Binary address 10 selects WL2. Two sense amplifiers read 0 and 1 from a four-word, two-bit array.',
        '두 bit씩 네 단어를 저장하는 array에서 이진수 주소 10이 WL2를 선택하면 왼쪽과 오른쪽에서 각각 0과 1을 읽습니다.'],
      caption:['Each box is one bit cell built from six transistors (6T). Only WL2 is high. Dots mark connections; each column has its own two wires and readout.',
        '작은 상자 하나가 transistor 여섯 개(6T)로 만든 한 bit짜리 cell입니다. WL2만 high입니다. 점은 배선이 연결된 곳입니다. 각 열에 배선 두 가닥과 읽기 회로가 하나씩 있습니다.']},
    {draw:read,
      alt:['WL rises after precharge. BL drops below BLB and Q rises slightly. WL falls before the bitlines are restored.',
        'Precharge 후 WL이 올라가면 BL은 BLB보다 낮아지고 Q는 조금 올라갑니다. WL을 내린 뒤 bitline을 다시 충전합니다.'],
      caption:['Read with Q = 0. The violet marker shows when the sense amplifier compares BL and BLB. Small voltage changes are exaggerated; this is a timing sketch, not a simulated waveform.',
        'Q가 0일 때의 read입니다. 보라색 점선에서 sense amplifier가 BL과 BLB의 전압을 비교합니다. 순서를 보여 주려고 작은 전압 차이를 확대해 그렸습니다. 시뮬레이션 파형은 아닙니다.']},
    {draw:write,
      alt:['Access conductance of 0.15 mS pulls the initially high node below 0.4 V after 14.33 ps. At 0.05 mS it stays above the reference.',
        'Access conductance가 0.15 mS이면 처음에 high였던 node가 14.33 ps에 0.4 V를 통과합니다. 0.05 mS이면 기준 전압보다 높은 상태로 남습니다.'],
      caption:['BLB is held at 0 V. The curve labels give access conductance. Both traces keep the pull-up fixed and omit feedback even after crossing 0.4 V. A crossing alone does not establish a successful write.',
        'BLB를 0 V로 고정했습니다. 곡선 옆 숫자는 access conductance입니다. 두 경우 모두 pull-up의 세기를 고정했고, 0.4 V를 통과한 뒤에도 feedback을 반영하지 않았습니다. 기준 전압을 지났다는 사실만으로 write 성공 여부를 판단할 수는 없습니다.']}
  );
};
