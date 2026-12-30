'use strict';
module.exports = ({svg,line,arrow,rect,circle,path,text,poly,curve,palette},a)=>{
  const {orange,blue,red,violet,ink,muted,paper,grid}=palette;
  const label=(x,y,s,c=ink,z=18)=>text(x,y,s,z,c,'middle',600);
  function array(){
    const columns=[264,449];
    let b=label(87,30,'Address: 10',ink,21)+arrow(87,39,87,63,ink,2.5)
      +rect(18,63,138,299,'#f3f7fa',muted,1,1.7)
      +rect(19,212,136,74,'#fff2e4','none')+rect(156,212,386,74,'#fff7ed','none')
      +label(87,390,'Row decoder',muted,19);
    for(const x of columns){
      for(const s of [-1,1]){
        const u=x+62*s;
        b+=label(u,30,s<0?'BL':'BLB',ink,20)+line(u,43,u,382,muted,2.3)
          +path('M'+u+' 382H'+(x+34*s)+'V403',muted,2.3);
      }
      b+=path('M'+(x-65)+' 403h130l-65 66Z',ink,2.4,'#edf4fa')
        +label(x-25,428,'+',ink,22)+label(x+25,428,'−',ink,22)
        +arrow(x,470,x,491,ink,2.6)
        +label(x,517,x===columns[0]?'0':'1',x===columns[0]?blue:orange,24);
    }
    for(let i=0;i<4;i++){
      const active=i===2,c=active?orange:blue,y=83+74*i;
      b+=label(45,y+6,i.toString(2).padStart(2,'0'),active?orange:muted,20)
        +path('M68 '+(y-5)+'l5 5 -5 5',active?orange:muted,2)+label(115,y+6,'WL'+i,c,18)+line(156,y,449,y,paper,8)+line(156,y,449,y,c,active?3.6:2);
      for(const x of columns){
        b+=circle(x,y,4,c)+line(x,y,x,y+13,c,2.5)
          +rect(x-33,y+13,66,39,active?paper:'#f3f7fa',active?orange:muted,1,active?2.5:1.6)
          +label(x,y+39,active?(x===columns[0]?'0':'1'):'6T',active?(x===columns[0]?blue:orange):muted,active?22:18);
        for(const s of [-1,1]){
          const low=active&&s===(x===columns[0]?-1:1);
          b+=(low?arrow:line)(x+62*s,y+33,x+33*s,y+33,low?red:muted,low?3.5:2.3)
            +circle(x+62*s,y+33,4,low?red:muted);
        }
      }
    }
    return svg(530,b+label(87,439,'Sense amps',ink,19)+label(87,516,'Word',ink,20));
  }
  function read(){
    const start=182,sense=356,end=410;
    let b=rect(start,48,end-start,334,'#f6f9fc','none');
    for(const [x,t] of [[121,'Precharge'],[254,'Evaluate'],[sense,'Sense'],[480,'Restore']])
      b+=label(x,29,t,t==='Sense'?violet:ink,18);
    for(const x of [start,sense,end])b+=line(x,42,x,384,x===sense?violet:muted,x===sense?2.3:1.4,'5 5');
    for(const [y,t] of [[124,'WL'],[250,'BL'],[374,'Q']]){
      b+=label(31,y-23,t,ink,19)+line(65,y,538,y,grid,1.3)+line(65,y-65,538,y-65,grid,1.3);
    }
    // Show sequence and polarity, not a shared quantitative voltage scale.
    b+=line(65,124,start,124,blue,3.5)+line(start,124,192,59,muted,3)
      +line(192,59,400,59,orange,3.5)+line(400,59,end,124,muted,3)+line(end,124,538,124,blue,3.5)
      +path('M182 185C202 188 251 199 356 211L410 216H424Q454 185 482 185Z','none',0,'#e9dff5')
      +path('M65 185H182C202 188 251 199 356 211L410 216H424Q454 185 482 185H538',red,3.4)
      +line(65,185,538,185,orange,2.8,'7 5')
      +label(510,170,'BLB',orange)+label(461,240,'BL',red)
      +line(sense,185,sense,211,violet,4)
      +circle(sense,185,5,orange,paper,1.5)+circle(sense,211,5,red,paper,1.5)
      +text(369,205,'ΔV',18,violet,'start',650)
      +path('M65 374H182Q195 351 221 353L400 357Q409 374 428 374H538',blue,3.5)
      +label(264,335,'Q stays low',blue,18)
      +arrow(65,402,538,402,muted)+label(300,429,'Time',muted,19);
    return svg(443,b);
  }
  function write(){
    const gu=.10,C=2,V=.8,xc=8*Math.log(6),X=t=>64+t*15.5,Y=v=>294-200*v/V;
    const voltage=(t,ga)=>V*(gu+ga*Math.exp(-t*(gu+ga)/C))/(gu+ga);
    let b=label(280,28,'Fixed pull-up: 0.10 mS    ·    C = 2 fF')
      +text(20,62,'Q̅ voltage (V)',18,ink,'start',600);
    for(let j=0;j<=4;j++){
      const v=j*.2;
      b+=line(X(0),Y(v),X(30),Y(v),grid,1.4)+text(52,Y(v)+6,v.toFixed(1),17,muted,'end');
    }
    for(let t=0;t<=30;t+=5) b+=text(X(t),331,t,17,muted);
    b+=line(X(0),82,X(0),306,muted)+line(X(0),306,X(30),306,muted);
    for(const [ga,c] of [[.05,violet],[.15,blue]]){
      b+=poly(curve(0,30,t=>voltage(t,ga)).map(([t,v])=>[X(t),Y(v)]),c,3.5);
    }
    b+=line(X(0),Y(.4),X(30),Y(.4),red,2.3,'6 5')
      +line(X(xc),Y(.4),X(xc),306,red,1.7,'5 4')+circle(X(xc),Y(.4),6,red,paper,1.5)
      +label(224,234,'14.33 ps',red)+label(446,122,'0.05 mS',violet)
      +label(464,266,'0.15 mS',blue)+label(288,361,'Time after access turns on (ps)');
    return svg(382,b);
  }
  a['22'].diagrams.push(
    {draw:array,
      alt:['Binary address 10 selects WL2. Two sense amplifiers read 0 and 1 from a four-word, two-bit array.',
        '두 bit짜리 word 네 개를 저장하는 array에서 이진수 주소 10이 WL2를 선택하면 왼쪽과 오른쪽에서 각각 0과 1을 읽습니다.'],
      caption:['Each small box stores one bit in six transistors (6T). WL2 selects the orange row. Red arrows show which bitline discharges in each column. Each sense amplifier compares BL (+) with BLB (−), giving 0 on the left and 1 on the right. Dots mark connections.',
        '작은 상자 하나가 transistor 여섯 개(6T)로 한 bit를 저장하는 cell입니다. WL2가 주황색 행을 선택하면 빨간 화살표가 있는 bitline이 방전됩니다. 각 열 아래의 sense amplifier가 BL(+)과 BLB(−)의 전압을 비교하면 왼쪽에서는 0, 오른쪽에서는 1을 읽습니다. 점은 배선이 연결된 곳입니다.']},
    {draw:read,
      alt:['WL rises after precharge. BL drops below BLB and Q rises slightly. WL falls before the bitlines are restored.',
        'Precharge 후 WL이 올라가면 BL은 BLB보다 낮아지고 Q는 조금 올라갑니다. WL을 내린 뒤 bitline을 다시 충전합니다.'],
      caption:['Reading a stored 0. At the violet marker, BL is below BLB. The gap ΔV is the voltage on BLB minus that on BL. The low node Q rises briefly. Small voltage changes are exaggerated.',
        '저장된 0을 읽는 과정입니다. 보라색 점선으로 표시한 시점에 BL은 BLB보다 전압이 낮습니다. 이때 BLB 전압에서 BL 전압을 뺀 값이 ΔV입니다. Q의 전압도 잠시 올라갑니다. 작은 전압 변화는 실제보다 크게 그렸습니다.']},
    {draw:write,
      alt:['Access conductance of 0.15 mS pulls the initially high node below 0.4 V after 14.33 ps. At 0.05 mS it stays above the reference.',
        'Access conductance가 0.15 mS이면 처음에 high였던 node가 14.33 ps에 0.4 V를 통과합니다. 0.05 mS이면 기준 전압보다 높은 상태로 남습니다.'],
      caption:['BLB is held at 0 V. The curve labels give access conductance. Both traces keep the pull-up fixed and omit feedback even after crossing 0.4 V. A crossing alone does not establish a successful write.',
        'BLB를 0 V로 고정했습니다. 곡선 옆 숫자는 access conductance입니다. 두 경우 모두 pull-up의 세기를 고정했고, 0.4 V를 통과한 뒤에도 feedback을 반영하지 않았습니다. 기준 전압을 지났다는 사실만으로 write 성공 여부를 판단할 수는 없습니다.']}
  );
};
