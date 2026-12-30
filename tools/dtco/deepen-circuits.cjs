'use strict';

// Same units as the worked examples: ps, V, mA, kΩ, fF. Keep plate 1 as the cover.
module.exports = (g, a) => {
  const {svg,plot,line,rect,circle,text,curve,poly,logic,palette} = g;
  const {blue,orange,red,ink,muted,grid,paper} = palette;
  const label=(x,y,t,c=ink,size=18)=>text(x,y,t,size,c,'middle',650);
  const insert=(id,index,plate)=>a[id].diagrams.splice(index,0,plate);

  insert('05',1,{
    alt:['Discharging through 2 kΩ, a 5 fF node reaches half supply in 6.93 ps, a 10 fF node in 13.86 ps.',
      '2 kΩ의 저항을 통해 방전할 때 전압이 절반이 되기까지 5 fF에서는 6.93 ps, 10 fF에서는 13.86 ps가 걸립니다.'],
    caption:['The dots mark equal voltage drops, not equal amounts of charge. A larger capacitor must give up twice as much charge to reach the same midpoint.',
      '두 점에서 전압은 같지만 빠져나간 전하량은 다릅니다. 전압이 절반으로 내려가려면 오른쪽 점에 해당하는 capacitor에서 두 배의 전하가 빠져나가야 합니다.'],
    draw:()=>{
      const loads=[{c:5,color:blue},{c:10,color:orange}];
      const t50=c=>2*c*Math.LN2;
      return plot({x:[0,35],y:[0,.8],xticks:[0,5,10,15,20,25,30,35],yticks:[0,.2,.4,.6,.8],
        xlabel:'Time after input step (ps)',ylabel:'Output voltage (V)',height:350,
        series:[{points:[[0,.4],[35,.4]],color:muted,width:1.6,dash:'4 4'},
          ...loads.map(({c,color})=>({color,dash:'4 4',width:1.8,points:[[t50(c),0],[t50(c),.4]]})),
          ...loads.map(({c,color})=>({color,name:c+' fF · '+t50(c).toFixed(2)+' ps',
            points:curve(0,35,t=>.8*Math.exp(-t/(2*c)))}))],
        dots:loads.map(({c,color})=>({x:t50(c),y:.4,color,r:6}))});
    }
  });

  insert('06',2,{
    alt:['A small voltage deviation decays for a local gain magnitude of 1.8 and grows for 2.2 in the three-stage model.',
      '세 단계 ring에서 평형점 부근의 gain 크기가 1.8이면 전압 변화가 잦아들고 2.2이면 진폭이 커집니다.'],
    caption:['One oscillatory mode at a single node, in units of the initial deviation. The vertical scale measures a departure from equilibrium, not a fraction of the supply voltage.',
      '한 node에서 전압이 평형값에서 얼마나 벗어나는지 처음 변화량을 기준으로 표시했습니다. 세로축은 전원 전압에 대한 비율이 아닙니다.'],
    draw:()=>plot({x:[0,10],y:[-3,3],xticks:[0,2,4,6,8,10],yticks:[-3,-2,-1,0,1,2,3],
      xlabel:'Time in stage time constants (t / τ)',ylabel:'Voltage deviation / initial deviation',height:380,
      series:[1.8,2.2].map((A,i)=>({color:i?orange:blue,dash:i?'':'7 4',
        name:'A = '+A+(i?' · growing':' · decaying'),
        points:curve(0,10,u=>Math.exp((A/2-1)*u)*Math.cos(Math.sqrt(3)*A*u/2),380)}))})
  });

  insert('07',1,{
    alt:['Two traces give the same five samples. A dip and recharge between samples one and two adds a third supply pulse.',
      '두 파형을 같은 다섯 시점에서 읽은 값은 같지만, 아래 파형은 중간에 한 번 더 방전됐다가 충전됩니다.'],
    caption:['Dashed lines mark sampling instants. Each dot marks one complete low-to-high transition. The red one occurs between two high samples.',
      '점선은 논리값을 읽는 시점입니다. Low에서 high까지 완전히 충전할 때마다 점을 찍었습니다. 빨간 점 양쪽에서 읽은 값은 모두 high입니다.'],
    draw:()=>{
      const X=t=>58+t*111;
      let b=label(275,26,'Clock samples');
      [0,1,1,0,1].forEach((v,i)=>{
        b+=label(X(i),55,v)+line(X(i),65,X(i),309,muted,1.25,'4 5')+text(X(i),334,i,17,muted);
      });
      b+=rect(X(1.35),205,X(1.65)-X(1.35),103,'#fbe5ec','none');
      for(const j of [0,1]){
        const y=151+144*j, z=y-73;
        const points=[[36,y],[X(.5),y],[X(.5),z]];
        if(j)points.push([X(1.35),z],[X(1.35),y],[X(1.65),y],[X(1.65),z]);
        points.push([X(2.5),z],[X(2.5),y],[X(3.5),y],[X(3.5),z],[526,z]);
        b+=text(23,z+5,'1',17,orange)+text(23,y+5,'0',17,blue)+logic(points,y);
        for(const t of [.5,3.5])b+=circle(X(t),z,6,orange,paper,1.4);
        if(j)b+=circle(X(1.65),z,6,red,paper,1.4);
        b+=rect(X(3)-34,z+7,68,24,paper,'none')+label(X(3),z+25,j?'3 rises':'2 rises',j?red:ink,17);
      }
      b+=line(15,180,535,180,grid,1.5)+label(X(1.5),199,'Glitch',red,16);
      return svg(384,b+text(280,365,'Time (ns)',18));
    }
  });

  insert('08',2,{
    alt:['The DC residual crosses zero at 0.4 V. Adding capacitor current moves the first 10 ps step solution down to about 0.293 V.',
      'DC에서는 0.4 V에서 전류가 균형을 이루지만 capacitor를 충전하는 첫 10 ps를 계산하면 약 0.293 V에서 균형을 이룹니다.'],
    caption:['At 0.4 V, the red segment is the 0.2 mA missing from the charging budget. At the lower root, enough current remains after supplying the nonlinear load.',
      '0.4 V에서 빨간 선의 길이는 충전에 부족한 전류 0.2 mA입니다. 전압을 낮추면 비선형 load에 전류를 공급하고도 충전에 필요한 만큼 남습니다.'],
    draw:()=>{
      const dc=x=>.5*(x-.8)+1.25*x*x;
      const root=(Math.sqrt(3)-1)/2.5;
      return plot({x:[0,.55],y:[-.42,.6],xticks:[0,.1,.2,.3,.4,.5],yticks:[-.4,-.2,0,.2,.4,.6],
        xlabel:'Trial voltage (V)',ylabel:'Current residual (mA)',height:369,
        series:[{name:'DC · 0.400 V',points:curve(0,.55,dc),color:blue},
          {name:'Step · 0.293 V',points:curve(0,.55,v=>dc(v)+.5*v),color:orange},
          {points:[[.4,0],[.4,.2]],color:red,width:3.5}],
        dots:[{x:root,y:0,color:orange,r:6},{x:.4,y:0,color:blue,r:6},{x:.4,y:.2,color:red,r:5}]});
    }
  });

  insert('09',1,{
    alt:['Two equal-thickness dielectric layers drop 0.2 and 0.4 volts. A uniform replacement has the same endpoint voltages but a different internal potential.',
      '두께가 같은 두 절연막에서 전압이 각각 0.2 V와 0.4 V만큼 내려갑니다. 전체 capacitance가 같은 균일한 막과 비교하면 양 끝의 전압은 같지만 내부 전위는 다릅니다.'],
    caption:['The slope changes at the interface, even though the potential is continuous. Both structures store 1.2 fC on the positive plate at this bias.',
      '두 막이 만나는 곳에서 전위는 연속이지만 기울기는 달라집니다. 이 전압에서 양극에 쌓이는 전하량은 두 구조 모두 1.2 fC입니다.'],
    draw:()=>{
      const X=x=>69+x*222, Y=v=>272-300*v;
      let b=rect(X(0),46,222,226,'#eaf2fb','none')+rect(X(1),46,222,226,'#ffead3','none')
        +rect(X(0)-8,46,8,226,ink,'none')+rect(X(2),46,8,226,ink,'none')
        +label(X(.5),71,'Layer 1 · 6 fF',blue)+label(X(1.5),71,'Layer 2 · 3 fF',orange)
        +text(15,26,'Potential (V)',19,ink,'start',650);
      for(const v of [0,.2,.4,.6])b+=line(X(0),Y(v),X(2),Y(v),grid,1.45)+text(49,Y(v)+6,v,17,muted,'end');
      b+=line(X(1),131,X(1),Y(0),muted,1.4,'4 5')+line(X(0),Y(.6),X(2),Y(0),muted,2.6,'7 6')
        +poly([[X(0),Y(.6)],[X(1),Y(.4)],[X(2),Y(0)]],ink,3.5)+circle(X(1),Y(.4),6,ink,paper,1.5)
        +label(X(1),124,'0.4 V',ink,17);
      for(let i=0;i<=2;i++)b+=text(X(i),296,['0','d','2d'][i],17,muted);
      return svg(382,b+text(X(1),323,'Position between plates',18)
        +line(41,353,76,353,ink,3.5)+text(86,359,'Two layers',17,ink,'start',650)
        +line(267,353,302,353,muted,2.6,'7 6')+text(312,359,'Uniform dielectric',17,muted,'start',650));
    }
  });

  insert('10',1,{
    alt:['The candidate parameter lines for the two bias conditions intersect at 0.3 kΩ of access resistance and a slope of 0.5 kΩ·V.',
      '서로 다른 bias에서 얻은 두 직선의 교점은 access resistance가 0.3 kΩ이고 기울기 계수가 0.5 kΩ·V인 지점입니다.'],
    caption:['Every point on the blue line fits the first reading; every point on the orange line fits the second. Only the red intersection fits both. The vertical gap is a difference in a, not a resistance error.',
      '파란 선은 첫 측정값에 맞는 조합, 주황색 선은 두 번째 측정값에 맞는 조합입니다. 두 값에 모두 맞는 건 빨간 교점뿐입니다. 두 선의 높이 차이는 저항의 오차가 아니라 각 측정값에서 역산한 a의 차이입니다.'],
    draw:()=>plot({x:[0,1.3],y:[0,.7],xticks:[0,.3,.6,.9,1.2],yticks:[0,.1,.2,.3,.4,.5,.6,.7],height:383,
      xlabel:'Access resistance (kΩ)',ylabel:'Channel coefficient a (kΩ·V)',
      series:[{name:'0.50 V · 1.3 kΩ',points:curve(0,1.3,r=>.5*(1.3-r)),color:blue},
        {name:'0.25 V · 2.3 kΩ',points:curve(0,1.3,r=>.25*(2.3-r)),color:orange},
        {color:red,width:1.75,dash:'5 4',points:[[0,.5],[.3,.5],[.3,0]]}],
      dots:[{x:.3,y:.5,color:red,r:7}]})
  });
};
