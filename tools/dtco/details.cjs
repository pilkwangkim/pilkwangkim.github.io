// Enlarged views of terminal charge, fan-out and the layout/netlist boundary.
'use strict';
module.exports = ({svg,rect,line,text,arrow,circle,path,palette},a)=>{
  const {ink,blue,orange,red,violet,grid,paper,muted}=palette;
  const txt=(x,y,t,c=ink,size=18)=>text(x,y,t,size,c,'middle',600);
  function terms(){
    const cap=(x,y,u,w)=>line(x,y,x+u,y)+line(x+u,y-19,x+u,y+19,w,3)+line(x+u+10,y-19,x+u+10,y+19,w,3);
    const g=txt(78,33,'Gate',blue)+txt(296,33,'Drain',red)+txt(478,33,'Source',orange)
       +line(78,64,78,232)+line(296,64,296,133)+line(478,64,478,232)
       +circle(78,64,5,blue)+circle(296,64,5,red)+circle(478,64,5,orange)
       +cap(78,133,103,red)+line(191,133,296,133)+cap(296,133,86,orange)+line(392,133,478,133)
       +circle(296,133,4,red)+circle(78,133,4,blue)+circle(478,133,4,orange)
       +cap(78,232,195,blue)+line(283,232,478,232)+txt(186,101,'Cgd = 0.5 fF',red)+txt(387,101,'Cds = 0.2 fF',orange)+txt(278,201,'Cgs = 1 fF',blue)
       +line(454,255,502,255)+line(460,262,496,262)+line(468,269,488,269)+line(478,232,478,255)
       +txt(285,287,'Cgg = Cgs + Cgd',blue);
    return svg(309,g);
  }
  function branches(){
    function inv(x,y,col){
      return path('M'+x+' '+(y-16)+' l32 16 -32 16 Z',col,2.4,paper)+circle(x+37,y,5,paper,col,2.2);
    }
    let g='';
    for(const x of [0,280]){
      const y=157;
      g+=txt(x+140,32,x===0?'One receiver':'One + three replicas')+
         line(x+8,y,x+24,y)+inv(x+24,y,blue)+line(x+66,y,x+174,y)+circle(x+123,y,4)+
         inv(x+174,y,orange)+arrow(x+216,y,x+267,y,orange)+txt(x+60,120,'Driver',blue)
         +txt(x+141,289,x?'4 × Cin':'1 × Cin',blue,20);
      if(x)for(const Y of [61,109,205]){
        g+=line(x+123,y,x+123,Y)+line(x+123,Y,x+174,Y)+inv(x+174,Y,muted)+line(x+216,Y,x+234,Y,muted);
      }
      if(x)g+=circle(x+123,109,4);
    }
    return svg(308,g+line(280,48,280,294,grid,2)+txt(140,247,'Ring continues in orange',orange,16)+txt(420,247,'Gray: replicas only',muted,16));
  }
  function views(){
    const one=(x,y,k,pin,left=false)=>rect(x,y,102,61,'#ebf2fa',blue,4)+txt(x+51,y+22,k,blue)
     +rect(x+(left?0:87),y+32,15,15,orange,orange)+txt(x+(left?28:71),y+46,pin,orange);
    const obj=(x,name)=>rect(x-12,281,42,22,paper,red,1)+txt(x+9,271,name,red,17);
    const branch=(x,c)=>line(x,292,x,341)+circle(x,292,4)+line(x-17,341,x+17,341,orange,3)+line(x-17,350,x+17,350,orange,3)
       +line(x,350,x,373)+line(x-15,373,x+15,373)+line(x-8,380,x+8,380)+txt(x+36,355,c,orange,17);
    return svg(410,txt(280,29,'One net: U1/Y to U2/A',ink,20)+one(22,72,'U1','Y')+one(436,127,'U2','A',true)
      +path('M116 111 H252 V166 H443',orange,6)
      +rect(246,105,12,12,paper,ink)+rect(246,160,12,12,paper,ink)
      +txt(315,114,'Via',muted)+txt(279,65,'LEF pins + DEF route',blue)
      +line(15,204,545,204,grid)+txt(280,238,'SPEF: extracted RC',blue)
      +txt(54,298,'U1/Y',blue)+txt(504,298,'U2/A',blue)+line(84,292,476,292)
      +obj(185,'R1')+obj(353,'R2')+branch(106,'C1')+branch(280,'C2')+branch(450,'C3'));
  }
  a['04'].diagrams.push({draw:terms,
    alt:['Three capacitors join three transistor terminals.','소자의 세 단자 사이에 연결한 capacitor 세 개.'],
    caption:['Only two branches meet the gate. The drain–source branch adds output charge without a direct contribution to Cgg.','Gate에는 두 갈래만 연결됩니다. Drain과 source 사이의 capacitor는 출력의 전하량에 영향을 주지만 Cgg에는 직접 들어가지 않습니다.']});
  a['06'].diagrams.push({draw:branches,
    alt:['One stage in a ring, with and without replica loads.','Ring의 한 단계에 복제한 입력을 연결하기 전과 후.'],
    caption:['The orange inverter remains on the loop. The three gray inverters load its driver without adding three more stages to the loop.','주황색 inverter만 다음 단계로 신호를 전달합니다. 회색 세 개를 더 연결해도 한 바퀴를 도는 동안 거치는 단계 수는 그대로입니다.']});
  a['16'].diagrams.push({draw:views,
    alt:['A routed net with two vias and a possible lumped RC representation.','Via 두 개를 지나는 배선을 RC 회로로 나타낸 예.'],
    caption:['The endpoints keep their names. The resistance and capacitance of the route now affect when the signal reaches the receiver. The RC sections need not correspond one-to-one to drawn segments.','양 끝 pin의 이름은 그대로입니다. 배선의 저항과 capacitance까지 반영해야 신호가 도착하는 시각을 알 수 있습니다. 회로의 각 구간과 도면의 선분이 일대일로 대응할 필요는 없습니다.']});
};
