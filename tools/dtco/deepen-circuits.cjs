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
    caption:['Only the oscillatory component is present for these initial voltages. A vertical reading of −1 means the first node is 1 mV below equilibrium.',
      '처음에 세 node의 전압을 조절해 진동 성분만 남겼습니다. 세로축에서 −1은 첫 번째 node의 전압이 평형값보다 1 mV 낮다는 뜻입니다.'],
    draw:()=>plot({x:[0,10],y:[-3,3],xticks:[0,2,4,6,8,10],yticks:[-3,-2,-1,0,1,2,3],
      xlabel:'Time in stage time constants (t / τ)',ylabel:'Voltage deviation / initial deviation',height:380,
      series:[1.8,2.2].map((A,i)=>({color:i?orange:blue,dash:i?'':'7 4',
        name:'A = '+A+(i?' · growing':' · decaying'),
        points:curve(0,10,u=>Math.exp((A/2-1)*u)*Math.cos(Math.sqrt(3)*A*u/2),380)}))})
  });

  insert('07',1,{
    alt:['An OR gate briefly has two low inputs. Its output falls and rises again between two high samples, so the same five samples can hide a third charging event.',
      'OR의 두 입력이 잠시 모두 low가 되면 출력이 두 측정 시점 사이에서 내려갔다가 다시 올라갑니다. 다섯 번 읽은 값은 같아도 실제로는 한 번 더 충전할 수 있습니다.'],
    caption:['In (a), A falls before B rises. The shaded interval is long enough here for the output to fall completely. In (b), dashed lines mark samples and dots mark full recharges. The extra red dot costs another 3.2 fJ at 5 fF and 0.8 V.',
      '(a)에서는 A가 먼저 내려가고 B가 뒤늦게 올라갑니다. 색칠한 구간이 충분히 길어 출력이 완전히 방전된다고 가정했습니다. (b)의 점선은 출력값을 읽는 시점이고 점은 완전히 충전한 시점입니다. 빨간 점에서 5 fF의 capacitor를 0.8 V까지 한 번 더 충전하므로 3.2 fJ이 더 듭니다.'],
    draw:()=>{
      // Zoom from t = 1 to 2 ns. The OR symbol and its rows share the
      // same names; the expanded traces and the overview share event times.
      const X=t=>58+t*111, Z=t=>242+284*(t-1);
      let b=text(17,29,'(a) OR inputs from 1 to 2 ns',21,ink,'start',650)
        +rect(Z(1.35),50,Z(1.65)-Z(1.35),131,'#fbe5ec','none')
        +g.path('M61 74 Q105 74 132 111 Q105 148 61 148 Q84 111 61 74 Z',ink,2.5,'#edf4fa')
        +line(36,92,69,92,ink,2.4)+line(36,130,69,130,ink,2.4)+line(132,111,158,111,ink,2.4)
        +label(22,98,'A')+label(22,136,'B')+label(173,117,'Y')
        +label(216,75,'A')+label(216,121,'B')+label(216,167,'Y')
        +logic([[242,55],[Z(1.35),55],[Z(1.35),83],[526,83]],83)
        +logic([[242,129],[Z(1.65),129],[Z(1.65),101],[526,101]],129)
        +logic([[242,147],[Z(1.35),147],[Z(1.35),175],[Z(1.65),175],[Z(1.65),147],[526,147]],175)
        +line(16,198,544,198,grid,1.5)
        +text(17,228,'(b) What the clock samples',21,ink,'start',650);
      [0,1,1,0,1].forEach((v,i)=>{
        b+=label(X(i),261,v,v?orange:blue,20)+line(X(i),270,X(i),428,muted,1.25,'4 5')+text(X(i),456,i,18,muted);
      });
      b+=rect(X(1.35),360,X(1.65)-X(1.35),68,'#fbe5ec','none');
      for(const j of [0,1]){
        const y=332+90*j, z=y-49;
        const points=[[36,y],[X(.5),y],[X(.5),z]];
        if(j)points.push([X(1.35),z],[X(1.35),y],[X(1.65),y],[X(1.65),z]);
        points.push([X(2.5),z],[X(2.5),y],[X(3.5),y],[X(3.5),z],[526,z]);
        b+=text(20,z+5,'1',17,orange)+text(20,y+5,'0',17,blue)+logic(points,y);
        for(const t of [.5,3.5])b+=circle(X(t),z,6,orange,paper,1.4);
        if(j)b+=circle(X(1.65),z,6,red,paper,1.4);
        b+=rect(X(3)-46,z+7,92,24,paper,'none')+label(X(3),z+25,j?'3 rises':'2 rises',j?red:ink,18);
      }
      b+=line(17,349,155,349,grid,1.5)+line(295,349,543,349,grid,1.5)+label(X(1.5),355,'Glitch',red,18);
      return svg(501,b+text(280,485,'Time (ns)',19));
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
    alt:['A positive and a negative plate enclose two equally thick dielectric layers. At the interface, the potential is 0.4 V instead of the 0.3 V in a uniform replacement.',
      '양극과 음극 사이에 두께가 같은 절연막을 두 겹 넣었습니다. 한가운데의 전위는 두 겹일 때 0.4 V이고, 균일한 절연막 한 겹으로 바꾸면 0.3 V입니다.'],
    caption:['The plates are 0.6 V apart. The 6 fF layer drops 0.2 V and the 3 fF layer drops 0.4 V. A uniform dielectric with the same total capacitance gives the same positive plate charge of 1.2 fC but a different potential inside.',
      '두 전극의 전압 차이는 0.6 V입니다. 6 fF인 절연막에는 0.2 V, 3 fF인 절연막에는 0.4 V가 걸립니다. 전체 capacitance가 같도록 균일한 절연막 한 겹으로 바꿔도 양극의 전하량은 1.2 fC로 같지만, 내부 전위는 달라집니다.'],
    draw:()=>{
      // Preserve the same x coordinate in the material section and in the
      // profile. Opposite plate charges, no metal at the internal interface.
      const X=x=>70+x*220, Y=v=>389-300*v;
      let b=text(18,29,'(a) Two dielectric layers',21,ink,'start',650)
        +text(536,29,'Total: 2 fF',19,muted,'end')
        +rect(X(0),49,220,76,'#edf4fa','none')+rect(X(1),49,220,76,'#fff2e4','none')
        +rect(X(0)-11,49,11,76,ink,'none')+rect(X(2),49,11,76,ink,'none')
        +line(X(1),49,X(1),125,muted,1.6)
        +label(39,94,'+',ink,24)+label(539,94,'−',ink,24)
        +label(X(.5),80,'Layer 1 · 6 fF',blue,20)+label(X(1.5),80,'Layer 2 · 3 fF',orange,20)
        +text(X(.5),110,'Drop: 0.2 V',19,blue)+text(X(1.5),110,'Drop: 0.4 V',19,orange)
        +text(18,169,'(b) Potential (V)',21,ink,'start',650)
        +line(X(1),125,X(1),Y(0),muted,1.4,'5 5');
      for(const v of [0,.2,.4,.6])b+=line(X(0),Y(v),X(2),Y(v),grid,1.45)+text(54,Y(v)+6,v,18,muted,'end');
      b+=line(X(0),Y(.6),X(0),Y(0),muted,1.6)+line(X(0),Y(0),X(2),Y(0),muted,1.6)
        +line(X(0),Y(.6),X(2),Y(0),muted,2.6,'7 6')
        +poly([[X(0),Y(.6)],[X(1),Y(.4)],[X(2),Y(0)]],ink,3.5)+circle(X(1),Y(.4),6,ink,paper,1.5)
        +circle(X(1),Y(.3),5,paper,muted,2.3)
        +text(307,Y(.4)-11,'0.4 V',19,ink,'start',650)+text(276,Y(.3)+23,'0.3 V',19,muted,'end',600);
      for(let i=0;i<=2;i++)b+=text(X(i),415,['0','d','2d'][i],19,muted);
      return svg(501,b+text(X(1),443,'Position between plates',19)
        +line(41,474,76,474,ink,3.5)+text(86,480,'Two layers',19,ink,'start',650)
        +line(267,474,302,474,muted,2.6,'7 6')+text(312,480,'Uniform dielectric',19,muted,'start',650));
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
