'use strict';

module.exports = (g,a) => {
  const {svg,plot,line,arrow,rect,circle,text,palette}=g;
  const {ink,muted,blue,orange,red,violet,paper,grid}=palette;
  const label=(x,y,s,color=ink,size=18)=>text(x,y,s,size,color,'middle',650);
  const ground=(x,y)=>line(x-13,y,x+13,y)+line(x-8,y+5,x+8,y+5)+line(x-4,y+10,x+4,y+10);

  // Show only the selected discharge path and the competing off-state paths.
  // The two access gates in each row share a wordline, not a bitline.
  function row(y,selected){
    const wl=selected?orange:blue, current=selected?red:violet;
    const node=selected?176:384, dir=selected?1:-1;
    const access=x=>line(x,y+27,x,y+46,wl,2.4)
      +line(x-15,y+46,x+15,y+46,wl,3)
      +line(x-19,y+54,x+19,y+54,ink,3.5)
      +line(x-14,y+54,x-14,y+64)+line(x+14,y+54,x+14,y+64);
    let s=label(280,y+17,selected?'Selected · WL high':'Unselected · WL low',wl)
      +line(113,y+27,447,y+27,wl,2.4)+access(113)+access(447)
      +line(45,y+64,99,y+64)+line(127,y+64,176,y+64)
      +line(384,y+64,433,y+64)+line(461,y+64,515,y+64)
      +circle(45,y+64,4,ink)+circle(515,y+64,4,ink)
      +circle(176,y+64,5,selected?blue:orange)+circle(384,y+64,5,selected?orange:blue)
      +label(222,y+70,selected?'Q low':'Q high',selected?blue:orange)
      +label(338,y+70,selected?'Q̅ high':'Q̅ low',selected?orange:blue)
      +line(node,y+69,node,y+105,ink,2)
      +rect(node-7,y+77,14,19,paper,ink,1,2)+ground(node,y+105);
    const start=selected?61:499, end=node-dir*17;
    s+=arrow(start,y+79,end,y+79,current,2.6,selected?'':'5 4')
      +arrow(end,y+79,end,y+104,current,2.6,selected?'':'5 4')
      +label(selected?107:453,y+104,selected?'Read':'Leakage',current,17);
    return s;
  }
  a['22'].diagrams.push({
    alt:['The selected cell discharges BL through its low Q node. Two unselected cells storing the opposite bit leak from BLB through their low complementary nodes.',
      '선택한 cell에서는 Q가 low라 BL이 방전됩니다. 반대 값을 저장한 아래 두 cell에서는 WL이 low여도 BLB에서 전류가 조금씩 빠져나갑니다.'],
    caption:['All three rows share the same two bitlines. Red shows the read current. The violet arrows show leakage through nominally off access transistors. Only the pull-down on the low side of each cell is shown.',
      '세 행이 같은 BL과 BLB를 공유합니다. 빨간 화살표는 read 전류, 보라색 점선은 꺼진 access transistor를 통해 흐르는 leakage current입니다. 각 cell 내부에서는 low인 쪽의 pull-down만 표시했습니다.'],
    draw:()=>svg(437,label(45,28,'BL',blue,20)+label(515,28,'BLB',orange,20)
      +line(45,39,45,425,muted,3)+line(515,39,515,425,muted,3)
      +line(67,164,493,164,grid,1.5)+line(67,297,493,297,grid,1.5)
      +row(38,true)+row(171,false)+row(304,false))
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
