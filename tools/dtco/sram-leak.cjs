'use strict';

module.exports = (g,a) => {
  const {svg,plot,line,arrow,rect,circle,text,palette}=g;
  const {ink,muted,blue,orange,red,violet,paper,grid}=palette;
  const label=(x,y,s,color=ink,size=18)=>text(x,y,s,size,color,'middle',650);
  const ground=(x,y)=>line(x-13,y,x+13,y)+line(x-8,y+5,x+8,y+5)+line(x-4,y+10,x+4,y+10);

  // Show only the selected discharge path and the competing off-state paths.
  // The two access gates in each row share a wordline, not a bitline.
  function row(y,selected){
    // In each row the conducting pull-down is driven by the other storage
    // node. Omit the remaining three inverter devices, not the feedback wire.
    const wl=selected?orange:blue,current=selected?red:violet;
    const c=selected?1:-1,x=a=>c>0?a:560-a;
    const wire=(u,v,w,z,col=ink)=>line(x(u),y+v,x(w),y+z,col,2.4);
    const access=u=>line(u,y+26,u,y+46,wl,2.4)
      +line(u-16,y+46,u+16,y+46,wl,3)+line(u-20,y+54,u+20,y+54,ink,4)
      +line(u-15,y+54,u-15,y+65)+line(u+15,y+54,u+15,y+65);
    const dash=selected?'':'5 4';
    return label(280,y+16,selected?'Selected  ·  WL high':'Unselected  ·  WL low',wl,19)
      +line(98,y+26,462,y+26,wl,2.6)+access(98)+access(462)
      +wire(33,65,83,65)+wire(113,65,174,65,blue)
      +wire(386,65,447,65,orange)+wire(477,65,527,65)
      +circle(33,y+65,4,ink)+circle(527,y+65,4,ink)
      +circle(x(174),y+65,4.5,blue)+circle(x(386),y+65,4.5,orange)
      +label(x(222),y+71,selected?'Q low':'Q̅ low',blue,18)
      +label(x(331),y+71,selected?'Q̅ high':'Q high',orange,18)
      +wire(174,65,174,90,blue)+wire(174,90,187,90,blue)
      +wire(174,114,187,114,blue)+wire(174,114,174,132,blue)
      +line(x(187),y+86,x(187),y+118,blue,4)+line(x(195),y+89,x(195),y+115,orange,3)
      +wire(386,65,386,102,orange)+wire(386,102,195,102,orange)
      +ground(x(174),y+132)
      +line(x(51),y+83,x(155),y+83,current,3,dash)
      +arrow(x(155),y+83,x(155),y+128,current,3,dash)
      +label(x(96),y+115,selected?'Read':'Leakage',current,18);
  }
  a['22'].diagrams.push({
    alt:['The selected cell discharges BL through its low Q node. Two unselected cells storing the opposite bit leak from BLB through their low complementary nodes.',
      '선택한 cell에서는 Q가 low라 BL이 방전됩니다. 반대 값을 저장한 아래 두 cell에서는 WL이 low여도 BLB에서 전류가 조금씩 빠져나갑니다.'],
    caption:['Three cells share BL and BLB. Red shows the selected read path. Violet dashes show leakage through two nominally off access transistors. Each low node connects to ground through an NMOS controlled by the opposite high node. Only that pull-down is shown inside each cell.',
      '세 cell이 BL과 BLB를 공유합니다. 선택한 행에서 흐르는 read 전류는 빨간색으로, 선택하지 않은 두 행에서 꺼진 access transistor를 통해 새는 전류는 보라색 점선으로 표시했습니다. 각 cell 내부에서는 low인 node와 ground를 잇는 pull-down NMOS만 그렸습니다. 반대쪽 node가 high라 이 NMOS는 켜져 있습니다.'],
    draw:()=>svg(535,label(33,28,'BL',ink,20)+label(527,28,'BLB',ink,20)
      +rect(44,37,472,154,'#fff7ed','none')
      +line(33,39,33,520,muted,3)+line(527,39,527,520,muted,3)
      +line(49,358,511,358,grid,1.5)
      +row(40,true)+row(203,false)+row(369,false))
  });

  a['22b']={
    diagrams:[],
    title:['Can the sense amplifier see the bit in time?','읽는 시점에 두 bitline의 전압 차이가 충분할까요?'],
    lead:['Both bitlines start at 0.8 V with 20 fF each. The selected cell draws 60 µA from BL. Change the total leakage from the other rows on each side, then move the sensing time. Currents stay constant for these first 24 ps.',
      '두 bitline의 시작 전압은 0.8 V이고 capacitance는 각각 20 fF입니다. BL에서 선택한 cell로 60 µA가 흐릅니다. BL과 BLB에서 선택하지 않은 행으로 새는 전류를 각각 조절한 뒤, 전압 차이를 읽는 시점도 옮겨 보세요. 처음 24 ps 동안은 각 전류가 일정하다고 가정합니다.'],
    controls:[
      ['l','BL leakage','BL leakage',0,20,1,0,'µA'],
      ['b','BLB leakage','BLB leakage',0,20,1,12,'µA'],
      ['t','Sensing time','전압 차이를 읽는 시점',10,24,1,20,'ps']
    ],
    render:({l,b,t},ko)=>{
      // µA · ps / fF = mV. Compute ΔV directly so equality at 50 mV is exact.
      const bl=x=>.8-(60+l)*x/20000, blb=x=>.8-b*x/20000;
      const delta=x=>(60+l-b)*x/20, mv=delta(t), pass=mv>=50;
      const common={x:[0,24],xticks:[0,4,8,12,16,20,24],xlabel:'Time after WL rises (ps)',height:337};
      const sample=(lo,hi)=>({color:muted,width:1.5,dash:'4 5',points:[[t,lo],[t,hi]]});
      const volts=plot({...common,y:[.69,.8],yticks:[.69,.71,.73,.75,.77,.8],ylabel:'Bitline voltage (V)',
        series:[sample(.69,.8),{name:'BL',color:blue,points:[[0,.8],[24,bl(24)]]},
          {name:'BLB',color:orange,points:[[0,.8],[24,blb(24)]]},
          {color:violet,width:3.5,points:[[t,bl(t)],[t,blb(t)]]}],
        dots:[{x:t,y:bl(t),color:blue,r:6},{x:t,y:blb(t),color:orange,r:6}]});
      const difference=plot({...common,y:[0,100],yticks:[0,25,50,75,100],ylabel:'BLB minus BL (mV)',
        series:[sample(0,100),{name:'Voltage difference',color:violet,points:[[0,0],[24,delta(24)]]},
          {name:'Required: 50 mV',color:red,dash:'7 5',points:[[0,50],[24,50]]}],
        dots:[{x:t,y:mv,color:violet,r:6}]});
      const readout='BLB − BL = '+(mv>=0?'+':'')+mv.toFixed(2)+' mV '+(pass?'≥':'<')+' 50 mV';
      const note=ko?(pass?'읽는 시점에 50 mV 이상입니다.':'읽는 시점에 50 mV에 못 미칩니다.')
          +' BL과 BLB에서 같은 크기의 전류가 추가로 빠져나가면 두 전압은 모두 낮아지지만 전압 차이는 그대로입니다.'
        :(pass?'The difference reaches at least 50 mV by the sensing time.':'The difference is still below 50 mV at the sensing time.')
          +' Adding equal leakage on both sides lowers both voltages without changing their difference.';
      return {charts:[volts,difference],readout,note};
    }
  };
};
