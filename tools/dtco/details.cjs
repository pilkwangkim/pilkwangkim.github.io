// Enlarged views of terminal charge, fan-out and the layout/netlist boundary.
'use strict';
module.exports = ({svg,rect,line,text,arrow,circle,path,palette},a)=>{
  const {ink,blue,orange,red,violet,grid,paper,muted}=palette;
  const txt=(x,y,t,c=ink,size=18)=>text(x,y,t,size,c,'middle',600);
  function terms(){
    const name=(x,y,i,c)=>text(x,y,'C',22,c,'start',600)+text(x+16,y+6,i,16,c,'start',600);
    const gate=62, drain=280, source=498;
    const capacitor=(l,r,y,i,v,c)=>{
      const x=(l+r)/2;
      return line(l,y,x-6,y,l===gate?blue:muted,2.7)+line(x+6,y,r,y,muted,2.7)
        +line(x-6,y-22,x-6,y+22,c,4)+line(x+6,y-22,x+6,y+22,c,4)
        +name(x-57,y-39,i,c)+text(x-12,y-39,'= '+v+' fF',19,c,'start',600);
    };
    let b='';
    for(const [x,label,c,h] of [[gate,'Gate',blue,233],[drain,'Drain',muted,125],[source,'Source',muted,263]]){
      b+=txt(x,29,label,c,20)+line(x,51,x,h,c,2.7)+circle(x,51,5,paper,c,2.4)+circle(x,125,5,c);
    }
    b+=capacitor(gate,drain,125,'gd',.5,blue)+capacitor(drain,source,125,'ds',.2,muted)
      +capacitor(gate,source,233,'gs',1,blue)+circle(source,233,5,muted)
      +line(480,263,516,263,muted)+line(486,270,510,270,muted)+line(492,277,504,277,muted)
      +line(25,294,535,294,grid,1.6)+name(111,330,'gg',ink)+txt(168,330,'=')+name(193,330,'gs',blue)
      +txt(250,330,'+')+name(275,330,'gd',blue)+txt(384,330,'=  1.5 fF',ink,21);
    return svg(352,b);
  }
  function branches(){
    // Equal-size gate symbols: this is fan-out, not driver resizing.
    function inv(x,y,col){
      const fill=col===orange?'#fff2e4':col===blue?'#edf4fa':paper;
      return path('M'+x+' '+(y-19)+' l37 19 -37 19 Z',col,2.5,fill)
        +circle(x+42.5,y,5.5,paper,col,2.3);
    }
    const labels=(y,name,load)=>text(18,y,name,21,ink,'start',650)
      +text(524,y,'Input load: '+load+' × C',20,blue,'end',600)+text(525,y+5,'in',16,blue,'start',600);
    const stage=(y)=>line(23,y,89,y,ink,2.5)+inv(89,y,blue)
      +line(137,y,318,y,ink,2.5)+inv(318,y,orange)+arrow(366,y,530,y,orange,2.7)
      +txt(105,y-33,'Driver',blue,19)+txt(347,y-33,'Next stage',orange,19)
      +txt(458,y-19,'Ring',orange,18);
    let b=labels(32,'(a) FO1',1)+stage(107)
      +line(17,152,543,152,grid,1.5)
      +labels(188,'(b) FO4',4)+stage(263)
      +line(228,263,228,425,ink,2.5)+circle(228,263,4.5);
    for (const y of [317,371,425]) {
      b+=line(228,y,318,y,ink,2.5)+inv(318,y,muted)
        +line(366,y,389,y,muted,2.2)+circle(389,y,3.5,paper,muted,1.9);
      if(y<425)b+=circle(228,y,4.5);
    }
    return svg(461,b+path('M401 306 H410 V436 H401',muted,1.6)
      +text(422,366,'3 replica',19,muted,'start',600)+text(422,391,'inverters',19,muted,'start',600));
  }
  function views(){
    const head=(y,t)=>text(22,y,t,21,ink,'start',650);
    const via=(x,y)=>rect(x-11,y-11,22,22,paper,ink,0,2)+rect(x-6,y-6,12,12,ink,'none');
    let b=head(32,'(a)  LEF pins and DEF route');
    for(let y=78;y<=198;y+=30) b+=line(22,y,538,y,grid,1.2,'5 4');
    for(let x=190;x<=370;x+=45) b+=line(x,60,x,216,grid,1.2,'5 4');
    for(const [x,name,X,Y,pin] of [[24,'U1',133,108,'Y'],[406,'U2',427,168,'A']]){
      b+=rect(x,58,130,158,'#edf4fa',blue,0,2)
        +txt(x+65,89,name,blue,20)+rect(X-13,Y-13,26,26,'#c8addd',violet,0,1.8)
        +txt(X+(pin==='Y'?-33:33),Y+7,pin,violet,20);
    }
    b+=line(133,108,280,108,violet,12)+line(280,168,427,168,violet,12)
      +line(280,108,280,168,orange,12)+via(280,108)+via(280,168)
      +line(34,248,62,248,violet,10)+txt(117,254,'Metal 1',violet,18)
      +line(217,248,245,248,orange,10)+txt(302,254,'Metal 2',orange,18)
      +via(427,248)+txt(477,254,'Via',ink)
      +line(22,280,538,280,grid,1.5)+head(316,'(b)  SPEF network');
    const y=386;
    b+=line(71,y,489,y,ink,2.5)+txt(63,y-19,'U1/Y',blue,19)+txt(497,y-19,'U2/A',blue,19)
      +circle(71,y,5,paper,blue,2.5)+circle(489,y,5,paper,blue,2.5);
    for(const [x,t] of [[191,'R1'],[369,'R2']]){
      b+=rect(x-30,y-10,60,20,paper,ink,0,2)+txt(x,y-22,t,ink,19);
    }
    for(const [x,t] of [[102,'C1'],[280,'C2'],[458,'C3']]){
      b+=line(x,y,x,430,ink,2.2)+circle(x,y,4)
        +line(x-16,430,x+16,430,orange,3)+line(x-16,440,x+16,440,orange,3)
        +line(x,440,x,469)+line(x-14,469,x+14,469)+line(x-9,475,x+9,475)+line(x-4,481,x+4,481)
        +txt(x+40,441,t,orange,19);
    }
    return svg(506,b);
  }
  a['04'].diagrams.push({draw:terms,
    alt:['Three capacitors join three transistor terminals.','소자의 세 단자 사이에 연결한 capacitor 세 개.'],
    caption:['Only two branches meet the gate. The drain–source branch adds output charge without a direct contribution to Cgg.','Gate에는 두 갈래만 연결됩니다. Drain과 source 사이의 capacitor는 출력의 전하량에 영향을 주지만 Cgg에는 직접 들어가지 않습니다.']});
  a['06'].diagrams.push({draw:branches,
    alt:['A driver feeds one equal-size inverter in FO1 and four in FO4. The three extra inverters in FO4 have open outputs.','FO1에서는 같은 크기의 inverter 하나를, FO4에서는 네 개를 구동합니다. 추가한 세 inverter의 출력은 다른 곳에 연결하지 않습니다.'],
    caption:['Only the orange inverter continues the ring. Three gray replicas raise the input load from 1 × Cin to 4 × Cin without adding stages to the loop. The totals exclude wire capacitance and the driver’s own output capacitance.','Ring에서 신호가 다음 단계로 전달되는 경로에는 주황색 inverter만 있습니다. 회색 inverter 세 개를 더 연결하면 입력 쪽 load는 1 × Cin에서 4 × Cin으로 늘지만 ring의 단계 수는 그대로입니다. 여기에는 배선과 driver 자체의 output capacitance는 포함하지 않았습니다.']});
  a['16'].diagrams.push({draw:views,
    alt:['Two vias join horizontal and vertical wire segments between U1/Y and U2/A. A lumped model uses two resistors and three capacitors.','U1의 Y에서 U2의 A까지 두 via를 지나는 배선과 저항 두 개, capacitor 세 개로 나타낸 RC 회로입니다.'],
    caption:['In this example the route changes layers twice. The extracted network keeps the same endpoints. Its resistor count need not match the number of wire segments or vias.','이 예에서 배선은 via를 거쳐 다른 metal layer로 올라갔다가 다시 내려옵니다. RC 회로로 나타내도 양 끝 pin은 그대로입니다. 저항 개수가 배선 구간 수나 via 개수와 꼭 같아야 하는 건 아닙니다.']});
};
