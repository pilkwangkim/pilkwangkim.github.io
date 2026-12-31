'use strict';

module.exports = ({svg,plot,difference,line,arrow,rect,circle,path,text,curve,poly,logic,palette}) => {
  const {blue,orange,red,violet,ink,muted,grid,paper}=palette;
  const paleBlue='#e1edf8', paleOrange='#ffead3';
  const label=(x,y,t,c=ink)=>text(x,y,t,18,c,'middle',600);
  const gate=(x,y,l,c=blue,inv=false)=>{
    const d=Math.sign(l), h=Math.abs(l)*.48, a=x+l;
    return path('M'+x+' '+(y-h)+' L'+a+' '+y+' L'+x+' '+(y+h)+' Z',c,2.5,c===blue?paleBlue:paleOrange)+(inv?circle(a+5*d,y,5,paper,c,2.5):'');
  };
  const dot=(x,y,c=ink)=>circle(x,y,4,c);
  const heading=(x,y,t,c=ink)=>text(x,y,t,21,c,'start',650);
  const ground=(x,y,c=ink)=>line(x-14,y,x+14,y,c,2.4)+line(x-9,y+6,x+9,y+6,c,2.4)+line(x-4,y+12,x+4,y+12,c,2.4);
  const shunt=(x,y,c,h=29)=>dot(x,y,c)+line(x,y,x,y+h,c,2.3)
    +line(x-14,y+h,x+14,y+h,c,3)+line(x-14,y+h+8,x+14,y+h+8,c,3)
    +line(x,y+h+8,x,y+h+24,c,2.3)+ground(x,y+h+24,c);
  const sub=(x,y,a,b,c=ink,z=20,tail='',index='')=>{
    const indexSpan=s=>'<tspan dy="5" font-size="'+Math.round(z*.8)+'">'+s+'</tspan>';
    return text(x,y,a,z,c,'middle',600).replace('</text>',indexSpan(b)
      +(tail?'<tspan dy="-5">'+tail+'</tspan>':'')+(index?indexSpan(index):'')+'</text>');
  };
  const guide=(x0,y0,x1,y1,c=muted,name='')=>({name,points:[[x0,y0],[x1,y1]],color:c,width:2,dash:'6 4'});

  // 18 • independent cuts through the very same two piecewise-linear curves.
  const f=[1,1.5,2,2.5,3], pw=[[4,7,12,19,28],[6,8,11,15,21]];
  const interp=(x,xs,ys)=>{
    const i=xs.findIndex(v=>v>=x);
    return i===0?ys[0]:ys[i-1]+(ys[i]-ys[i-1])*(x-xs[i-1])/(xs[i]-xs[i-1]);
  };
  function pfChart(budget,freq){
    const s=pw.map((p,i)=>({name:i?'Filter B':'Filter A',color:i?orange:blue,points:f.map((v,j)=>[v,p[j]]),dots:true}));
    const d=[];
    if(budget!=null){
      s.push(guide(1,budget,3,budget,red,'Power limit'));
      pw.forEach(p=>{const x=interp(budget,p,f);s.push(guide(x,0,x,budget,red)); d.push({x,y:budget,color:red});});
    }
    if(freq!=null){
      s.push(guide(freq,0,freq,30,violet,'Frequency target'));
      pw.forEach(p=>{const y=interp(freq,f,p);s.push(guide(1,y,freq,y,violet));d.push({x:freq,y,color:violet});});
    }
    const fixed=budget==null&&freq==null;
    if(fixed){
      s.push(guide(1,9.5,1.75,9.5,red),guide(1.75,0,1.75,9.5,red));
      d.push({x:1.75,y:9.5,color:red,r:7});
    }
    // Hollow rings mark feasible samples even when the red interpolation dot coincides.
    if(budget!=null)pw.forEach((p,i)=>{
      const j=p.filter(w=>w<=budget).length-1;
      d.push({x:f[j],y:p[j],color:i?orange:blue,r:9,ring:true});
    });
    return plot({x:[1,3],y:[0,30],xticks:f,yticks:[0,5,10,15,20,25,30],xlabel:'Clock frequency (GHz)',ylabel:'Power (mW)',series:s,dots:d,height:390,
      annotate:fixed?(X,Y)=>rect(91,93,181,33,paper,'none')+
        label(181,117,'1.75 GHz, 9.5 mW',red)+line(190,127,X(1.75)-5,Y(9.5)-10,red,1.8):null});
  }
  function layoutComparison(){
    // Change the via model, not the metal or the placement coordinates.
    const pin=(x,y,s)=>rect(x-30,y-18,60,36,'#edf4fa',ink,2,1.8)+label(x,y+6,s);
    const via=(x,y,c)=>rect(x-7,y-7,14,14,paper,c,0,2.4)+rect(x-3,y-3,6,6,c,'none');
    const row=(y,i)=>{
      const c=i?orange:blue,top=y-45,w=4;
      let b=heading(18,y-93,['(a)  Original layout','(b)  Same layout','(c)  New layout'][i])
        +text(542,y-93,['Original vias','Lower via resistance','Buffer removed'][i],19,c,'end',600);
      b+=line(91,top,469,top,grid,1.4,'5 5')+line(91,y,469,y,grid,1.4,'5 5');
      if(i<2){
        b+=rect(238,top-32,84,64,'#edf4fa',grid,0)
          +poly([[78,y],[145,y],[145,top],[256,top]],ink,w)
          +poly([[304,top],[415,top],[415,y],[482,y]],ink,w)
          +gate(256,top,48,blue)+label(280,y+13,'Buffer',blue);
        for(const x of [145,415])b+=via(x,top,c)+via(x,y,c);
      }else{
        b+=path('M238 '+(top-32)+'h84v64h-84Z',muted,1.6,paper,'5 4')
          +label(280,top+6,'Vacant',muted)+line(78,y,482,y,ink,w);
      }
      return b+pin(48,y,'SRC')+pin(512,y,'DST');
    };
    return svg(463,row(120,0)+line(18,154,542,154,grid)+row(278,1)+line(18,312,542,312,grid)+row(436,2));
  }
  const comparison={
    diagrams:[
      {alt:['Power curves for A and B crossing between the second and third samples.','A와 B의 power 곡선이 두 번째와 세 번째 점 사이에서 교차합니다.'],
       caption:['A uses less power below 1.75 GHz. Above the red crossing, the same clock frequency costs less power on B.','1.75 GHz 미만에서는 A가, 빨간 점을 지나면 B가 같은 clock frequency에서 전력을 덜 씁니다.'],draw:()=>pfChart()},
      {alt:['Two matching routes with a buffer, followed by a direct route with the buffer removed.','위 두 배선에는 같은 위치에 buffer가 있고 맨 아래 배선은 buffer 없이 바로 연결됩니다.'],
       caption:['The four small squares mark vias. From (a) to (b), only the via resistance changes. In (c) the new route frees the buffer site. Check timing again before accepting the change.','작은 정사각형 네 개가 via입니다. (a)와 (b)는 via의 저항만 다릅니다. (c)처럼 배선을 바꾸면 buffer 자리가 비지만, 새 배선으로도 timing을 만족하는지 다시 확인해야 합니다.'],draw:layoutComparison}
    ],
    title:['Which curve wins at your operating point?','어느 조건에서 A와 B의 순위가 바뀔까요?'],
    lead:['Compare 7 mW with 15 mW on the upper chart. The lower chart fixes speed instead.','위에서는 7 mW와 15 mW일 때를 비교해 보세요. 아래에서는 속도를 고정하고 전력을 비교합니다.'],
    controls:[['p','Power limit','전력 한도',6,21,.5,15,'mW'],['f','Frequency target','목표 주파수',1,3,.05,2.5,'GHz']],
    render:(v,ko)=>{
      const [a,b]=pw.map(p=>interp(v.p,p,f)),[c,d]=pw.map(p=>interp(v.f,f,p));
      const pct=(x,y,up,down)=>Math.abs(x-y)<1e-9?(ko?'같습니다':'unchanged'):
        (100*Math.abs(y/x-1)).toFixed(1)+'% '+(y>x?up:down);
      return {charts:[pfChart(v.p),pfChart(null,v.f)],
        readout:'A / B : '+a.toFixed(3)+' / '+b.toFixed(3)+' GHz, '+c.toFixed(2)+' / '+d.toFixed(2)+' mW',
        note:ko?'전력 한도가 같을 때 B의 주파수는 A와 '+(Math.abs(a-b)<1e-9?'같습니다':'비교해 '+pct(a,b,'높습니다','낮습니다'))+'. 같은 주파수에서 B의 소비 전력은 A와 '+(Math.abs(c-d)<1e-9?'같습니다':'비교해 '+pct(c,d,'많습니다','적습니다'))+'.':
          'B versus A: frequency at equal power is '+pct(a,b,'higher','lower')+'; power at equal frequency is '+pct(c,d,'higher','lower')+'.'};
    }
  };

  // 19 • two paths with a shared net, then a discrete constrained selection.
  function branches(){
    // Both delays start at the driver input and terminate after a gate.
    // The shunts represent input loads, not additional discrete capacitors.
    const panel=(y,b)=>{
      const lower=y+112,mid=y+56,c=b?orange:blue;
      const endpoint=(row,id)=>arrow(454,row,501,row,ink,2.6)+text(508,row+7,id,22,ink,'start',650);
      return heading(18,y-49,b?'(b)  Buffered receiver':'(a)  Direct drive')
        +text(542,y-49,'b = '+b,20,b?orange:blue,'end',650)
        +line(17,mid,45,mid)+gate(45,mid,52)+label(68,mid+49,'Driver',blue)
        +line(97,mid,132,mid,blue,3)+dot(132,mid,blue)
        +path('M394 '+y+'H132V'+lower+'H'+(b?185:394),blue,3)
        +shunt(318,y,blue,19)+sub(264,y+33,'C','in',blue,20,'(u)')
        +gate(394,y,60)+text(414,y+7,'u',22,blue,'middle',650)
        +label(424,y+51,'Sized gate',blue)+endpoint(y,'D₁')
        +(b?gate(185,lower,50,orange)+label(208,lower+50,'Buffer',orange)
          +line(235,lower,394,lower,orange,3):'')
        +shunt(318,lower,c,19)+label(272,lower+33,'Load',c)
        +path('M394 '+(lower-29)+' L454 '+lower+' L394 '+(lower+29)+' Z',ink,2.5,'#edf2f6')
        +label(428,lower+51,'Fixed gate')+endpoint(lower,'D₂');
    };
    return svg(548,panel(78,0)+line(18,274,542,274,grid)+panel(352,1));
  }
  const d1=u=>40+60/u, d2=(u,b)=>68+8*u-b*(7+3*u);
  const designs=Array.from({length:8},(_,i)=>{
    const u=1+Math.floor(i/2),b=i%2;
    return {u,b,area:u+b,p:4+1.5*u+2*b,d:Math.max(d1(u),d2(u,b))};
  });
  const sensitivity={
    diagrams:[
      {alt:['The driver feeds a gate of size u above and a fixed gate below. Only (b) inserts a buffer before the lower load. Both paths end at gate outputs.','같은 driver에 위쪽은 크기가 u인 gate를, 아래쪽은 크기가 고정된 gate를 연결했습니다. (b)에서만 아래쪽 load 앞에 buffer를 넣었습니다. 두 경로 모두 gate 출력에서 끝납니다.'],
       caption:['Follow the blue net from the driver. Increasing u adds input capacitance in both circuits. In (b) the buffer takes over the lower load (orange). D₂ includes the delay of the fixed gate in both cases.','파란 배선은 앞단 driver가 직접 구동합니다. 두 회로 모두 u를 키우면 위쪽 gate의 input capacitance가 늘어납니다. (b)에서는 buffer가 주황색으로 표시한 load를 구동합니다. D₂에는 두 경우 모두 아래쪽 gate의 delay가 포함됩니다.'],draw:branches},
      {alt:['The unbuffered delays cross at size 1.5. At size 2 the buffered second path takes 71 ps versus 70 ps for the first.','Buffer가 없으면 크기 1.5에서 두 경로의 delay가 같습니다. 크기 2에서 buffer를 넣으면 두 번째 경로는 71 ps, 첫 번째 경로는 70 ps가 걸립니다.'],
       caption:['At each integer size, compare D₁ with D₂ for the chosen circuit. The longer path sets the block delay. At size 2, even with a buffer, D₂ still takes 1 ps longer than D₁.','각 정수 크기에서 buffer 유무에 따라 D₂를 고른 뒤 D₁과 비교합니다. 둘 중 더 큰 값이 block delay입니다. 크기가 2일 때는 buffer를 넣어도 D₂가 D₁보다 1 ps 더 깁니다.'],
       draw:()=>{const chart=plot({x:[1,4],y:[50,105],xticks:[1,2,3,4],xlabel:'Size u',ylabel:'Path delay (ps)',series:[
          {name:'D₁',color:blue,points:curve(1,4,d1)},
          {name:'D₂ (no buffer)',color:red,points:curve(1,4,u=>d2(u,0))},
          {name:'D₂ (buffered)',color:orange,dash:'7 4',points:curve(1,4,u=>d2(u,1))},
          guide(1,80,4,80,violet,'80 ps target')],
          dots:[1,2,3,4].flatMap(x=>[d1(x),d2(x,0),d2(x,1)].map((y,i)=>({x,y,color:[blue,red,orange][i],r:i===2?9:5,ring:i===2})))});
          return svg(400,chart+line(16,346,544,346,grid)+label(70,379,'u = 2')+
            label(214,379,'D₁: '+d1(2)+' ps',blue)+label(420,379,'D₂ buffered: '+d2(2,1)+' ps',orange));
       }}
    ],
    title:['Which sizes fit?','어떤 조합이 조건을 만족할까요?'],
    lead:['Gray points exceed the site limit. The orange staircase marks the best delay at each available power. Move the red power cap.','회색 점은 필요한 site 수가 너무 많습니다. 주황색 계단은 각 전력 한도에서 가능한 최단 delay입니다. 전력 한도를 바꾸면서 빨간 점이 어디로 움직이는지 확인해 보세요.'],
    controls:[['a','Available sites','사용 가능한 site 수',1,5,1,3],['p','Power limit','전력 한도',5.5,12,.5,8,'mW']],
    render:(v,ko)=>{
      const fits=designs.filter(q=>q.area<=v.a).sort((a,b)=>a.p-b.p);
      const front=fits.filter((q,i)=>fits.slice(0,i).every(o=>o.d>q.d));
      const best=front.filter(q=>q.p<=v.p).pop(),steps=[];
      front.forEach((q,i)=>steps.push([q.p,q.d],[front[i+1]?.p??12.5,q.d]));
      const dots=designs.map(q=>({x:q.p,y:q.d,color:q.area>v.a?'#bbc6ce':front.includes(q)?orange:blue,r:6}));
      dots.push({x:best.p,y:best.d,r:8,color:red});
      return {charts:[plot({x:[5,12.5],y:[65,105],xlabel:'Power (mW)',ylabel:'Block delay (ps)',series:[
        {name:'Best at budget',points:steps,color:orange},guide(v.p,65,v.p,105,red,'Power limit'),guide(5,80,12.5,80,violet,'80 ps target')],dots})],
        readout:'u = '+best.u+', b = '+best.b+', '+best.p+' mW, '+best.d+' ps',
        note:best.d<=80?(ko?'빨간 점은 80 ps 목표도 만족합니다.':'The red point meets the 80 ps target.'):(ko?'빨간 점이 가장 빠르지만 80 ps 목표를 만족하지 못합니다.':'Even the fastest affordable point in red misses 80 ps.')};
    }
  };

  // 20 • explicit capacitor ownership and the discrete gate-size crossover.
  function chain(){
    const resistor=(x,y,c)=>rect(x-24,y-9,48,18,paper,c,0,2.5);
    // In (b), each shunt combines only capacitors tied to the very same node.
    const y=103,z=348;
    return svg(485,
      heading(18,28,'(a)  Inverters and wire π model')+text(542,28,'Capacitance in fF',18,muted,'end')
      +rect(130,47,155,193,'#fff2e4','none')
      +label(46,62,'X1',blue)+label(391,62,'Xs',blue)+sub(207,75,'R','w',orange)
      +line(12,y,24,y)+gate(24,y,45,blue,true)+line(79,y,365,y,ink,2.5)
      +resistor(207,y,orange)+gate(365,y,45,blue,true)+line(420,y,518,y,ink,2.5)
      +shunt(99,y,blue,37)+shunt(158,y,orange,37)+shunt(257,y,orange,37)+shunt(319,y,blue,37)
      +shunt(451,y,blue,37)+shunt(518,y,violet,37)
      +sub(99,216,'C','p',blue)+label(158,217,'1',orange)+label(257,217,'1',orange)
      +label(319,217,'2s',blue)+sub(451,216,'sC','p',blue)+sub(518,216,'C','L',violet)
      +line(18,254,542,254,grid)+heading(18,286,'(b)  Charging the wire')
      +heading(330,286,'Discharging output')+line(315,271,315,467,grid)
      +line(25,z,266,z,ink,2.5)+line(25,z-14,25,z+14,ink,3)+sub(31,z-29,'V','DD',ink,18)
      +resistor(80,z,blue)+label(80,z-23,'R',blue)
      +resistor(204,z,orange)+sub(204,z-24,'R','w',orange)
      +shunt(139,z,blue)+shunt(266,z,orange)
      +arrow(154,z+8,154,z+25,blue,2.6)+arrow(281,z+8,281,z+25,orange,2.6)
      +label(139,441,'Near',muted)+label(266,441,'Far',muted)
      +sub(139,468,'C','p',blue,20,' + 1')
      +label(266,468,'1 + 2s',orange)
      +line(361,z,494,z,ink,2.5)+shunt(494,z,violet)
      +line(361,z,361,z+53,blue,2.4)+rect(352,z+9,18,35,paper,blue,0,2.4)+ground(361,z+53,blue)
      +label(361,z-23,'R/s',blue)+arrow(460,z-14,395,z-14,violet,2.6)
      +label(427,441,'Output',muted)
      +sub(427,468,'sC','p',violet,20,' + C','L'));
  }
  const delay=(s,cl,rw)=>Math.LN2*(4*(3+2*s)+rw*(2*s+1)+4*(1+cl/s));
  // Only the first inverter and the wire change models (ps, kΩ, fF).
  function twoNode(s,cl,rw){
    const near=2,far=1+2*s;
    const a=4*(near+far)+rw*far,b=4*rw*near*far;
    const h=(a+Math.sqrt(a*a-4*b))/2,l=b/h;
    let lo=0,hi=10*h;
    for(let i=0;i<60;i++){
      const t=(lo+hi)/2;
      if((h*Math.exp(-t/h)-l*Math.exp(-t/l))/(h-l)>.5)lo=t;
      else hi=t;
    }
    return (lo+hi)/2+Math.LN2*4*(1+cl/s);
  }
  function budgetPlot(rows){
    // Offset vertically so both marks are readable even far from zero.
    const X=v=>245+162*Math.asinh(v/.05)/Math.asinh(20/.05);
    let b=heading(14,28,'Time left at 44 ps (ps)')
      +text(546,28,'Expanded near zero',20,muted,'end')
      +circle(88,61,7,paper,ink,3)+text(104,68,'One pole',21,ink,'start')
      +circle(268,61,7,ink)+text(284,68,'Two nodes',21,ink,'start')
      +rect(73,90,172,166,'#fbeaf0','none')+rect(245,90,172,166,'#e7f1fa','none');
    for(const v of [-20,-1,-.1,0,.1,1,20]){
      b+=line(X(v),90,X(v),256,v?grid:ink,v?1.5:2.5)
        +text(X(v),281,String(v).replace('-','−'),20,ink);
    }
    rows.forEach(({size,slack},i)=>{
      const y=130+86*i;
      b+=text(36,y+7,'X'+size,23,ink,'middle',650)
        +line(73,y,417,y,muted,1,'3 5')
        +line(X(slack[0]),y-17,X(slack[1]),y+17,ink,2.8);
      slack.forEach((v,j)=>{
        const col=v<0?red:blue,cy=y-17+j*34;
        b+=circle(X(v),cy,8,j?col:paper,col,3)
          +text(533,cy+7,(v<0?'−':'+')+Math.abs(v).toFixed(3),22,col,'end',650);
      });
    });
    return svg(325,b+text(159,313,'Late',22,red,'middle',650)+text(331,313,'Pass',22,blue,'middle',650));
  }
  const diff=(cl,rw)=>delay(3,cl,rw)-delay(2,cl,rw);
  function sizeCross(rw=.6,load=null){
    const s=[{name:'1 kΩ',color:blue,points:curve(4,20,x=>diff(x,1))},
      {name:+rw.toFixed(2)+' kΩ',color:orange,points:curve(4,20,x=>diff(x,rw)),dash:'8 4'},
      guide(4,0,20,0,muted,'Tie')];
    const d=load===null?[{x:15,y:0,color:blue},{x:13.8,y:0,color:orange}]:
      [{x:load,y:diff(load,1),color:blue},{x:load,y:diff(load,rw),color:orange,r:9,ring:true}];
    if(load!==null)s.push(guide(load,-4,load,6,red,'Selected load'));
    // Only in this load interval do the two wire options prefer different sizes.
    const low=Math.min(15,12+3*rw),high=Math.max(15,12+3*rw);
    if(high-low>1e-9)s.unshift({points:[[low,0],[low,6],[high,6],[high,-4],[low,-4],[low,0]],shade:'#f1eaf9',width:0});
    const chart=plot({x:[4,20],y:[-4,6],xticks:[4,8,12,16,20],yticks:[-4,-2,0,2,4,6],xlabel:'Final load (fF)',ylabel:'Delay of X3 minus delay of X2 (ps)',series:s,dots:d});
    if(load!==null)return chart;
    return svg(340,chart+label(467,70,'X2 faster',ink)+label(117,195,'X3 faster',ink));
  }
  const capstone={
    diagrams:[
      {alt:['Two inverters, with two 1 fF shunt capacitors on a wire and separate gate and load capacitors.','두 inverter 사이 배선 양 끝에 각각 1 fF가 있고 gate와 최종 load의 capacitor는 따로 표시했습니다.'],
       caption:['Capacitances in fF. For a falling input, X1 charges both ends of the wire. Only the far pair charges through the wire resistance. As the far end rises, Xs discharges the output through its own pull-down.','Capacitance의 단위는 fF입니다. 입력 전압이 내려가면 X1이 배선 양쪽 끝을 충전합니다. 이때 배선 저항을 거쳐 충전되는 건 오른쪽 끝의 capacitor 두 개뿐입니다. 이쪽 전압이 올라가면 Xs의 pull-down을 통해 출력이 방전됩니다.'],draw:chain},
      {alt:['The X3 minus X2 delay crosses zero at 15 fF for 1 kΩ and 13.8 fF for 0.6 kΩ.','X3와 X2의 delay 차이가 0이 되는 load는 1 kΩ에서 15 fF, 0.6 kΩ에서 13.8 fF입니다.'],
       caption:['Below zero, X3 wins. In the shaded interval from 13.8 to 15 fF the choice of wire changes the preferred size. The dots mark ties.','0 아래에서는 X3가 더 빠릅니다. 색칠한 13.8~15 fF 구간에서 배선 저항을 바꾸면 순위가 뒤집힙니다. 두 점에서는 각각 X2와 X3의 delay가 같습니다.'],draw:()=>sizeCross()}
    ],
    title:['What should drive the last load?','마지막 gate의 크기는 얼마가 좋을까요?'],
    lead:['The top plot compares two estimates of time left: 44 ps minus delay. A pair straddling zero means the models disagree on passing. The other plots use only the one-pole estimate. The shaded band spans the sweep.','맨 위 그래프는 44 ps에서 delay를 뺀 값입니다. 두 점이 0을 사이에 두고 갈리면 어느 모델로 계산하느냐에 따라 통과 여부가 달라집니다. 아래 그래프들은 한 개의 지수함수로 근사한 결과입니다. 음영은 설정에 따른 delay 범위입니다.'],
    controls:[['c','Final load','최종 load',4,20,.1,14,'fF'],['r','Wire resistance','배선 저항',.2,1.4,.05,.6,'kΩ']],
    render:(v,ko)=>{
      const points=(r,c=v.c)=>[1,2,3,4].map(x=>[x,delay(x,c,r)]);
      // All four sizes, both wires and all load settings fit on this axis.
      const range=[25,75];
      const best=points(v.r).sort((a,b)=>a[1]-b[1])[0],delta=diff(v.c,v.r);
      const ties=points(v.r).filter(([,y])=>Math.abs(y-best[1])<1e-9);
      const ref=diff(v.c,1),shift=delta-ref;
      const compare=difference({label:'Delay: X3 − X2',value:Math.abs(delta)<1e-9?0:delta,
        reference:Math.abs(ref)<1e-9?0:ref,unit:'ps',span:6,digits:3,
        negative:'X3 faster',positive:'X2 faster'});
      const change=Math.abs(shift)<1e-9?(ko?'기준 배선과 같은 저항입니다.':'The wire resistance matches the reference.'):
        (ko?'1 kΩ일 때보다 X3 − X2가 '+Math.abs(shift).toFixed(3)+' ps '+(shift<0?'줄었습니다.':'늘었습니다.'):
          'Compared with 1 kΩ, X3 − X2 '+(shift<0?'decreases':'increases')+' by '+Math.abs(shift).toFixed(3)+' ps.');
      const cross=+(12+3*v.r).toFixed(2);
      // A sub-ps difference can occupy less than a pixel on a phone.
      // Classify the actual delays, not their rounded labels or coordinates.
      const timing=(X,Y,bottom)=>points(v.r).map(([x,t])=>
        text(X(x),bottom+57,t<=44?'Pass':'Late',21,t<=44?blue:red,'middle',650)).join('');
      const rows=[2,3].map(size=>({size,slack:[delay,twoNode].map(fn=>44-fn(size,v.c,v.r))}));
      const flips=rows.filter(({slack:[a,b]})=>(a>=0)!==(b>=0)).map(r=>'X'+r.size).join(', ');
      const verdict=flips?(ko?flips+': 모델에 따라 통과 여부가 달라집니다. ':flips+': the models disagree on passing. '):
        (ko?'X2와 X3 모두 모델을 바꿔도 판정은 같습니다. ':'Both models give the same verdict for each size. ');
      return {charts:[budgetPlot(rows),plot({x:[1,4],y:range,yticks:[25,35,45,55,65,75],height:376,xticks:[1,2,3,4],ylabel:'One pole: delay by size (ps)',annotate:timing,series:[
        {points:[...points(1.4,20),...points(.2,4).reverse()],closed:true,shade:'#e8f1f8',width:0},
        {name:'Original',points:points(1),dots:true,color:blue},{name:'Selected wire',points:points(v.r),dots:true,color:orange,dash:'7 4'},
        {points:[[1,44],[4,44]],name:'44 ps budget',color:red,dash:'4 4',width:1.8},
        {name:'Fastest size',points:[],color:red,markerOnly:true},
        ...[1,2,3,4].map(x=>({color:violet,width:3,points:[[x,delay(x,v.c,1)],[x,delay(x,v.c,v.r)]]}))],
        dots:ties.map(([x,y])=>({x,y,color:red,r:7}))}),sizeCross(v.r,v.c),compare],
        readout:ties.map(([x])=>'X'+x).join(' = ')+' : '+best[1].toFixed(3)+' ps, X3 − X2 : '+(Math.abs(delta)<1e-9?0:delta).toFixed(3)+' ps',
        note:verdict+change+(ko?' 지수함수 하나로 근사한 X2와 X3의 delay는 load가 '+cross+' fF일 때 같습니다. 이보다 크면 X3가 더 빠릅니다.':
          ' With one pole X2 and X3 tie at '+cross+' fF. Above that load X3 is faster than X2.')};
    }
  };

  // 21 • exactly the same 32 gate delays regrouped into four illustrative dies.
  function dies(){
    // Each gate occupies its own delay on a common time axis. A row is a path,
    // so the end of the eighth segment is the arrival time, not an average.
    const data=[-2,1,2,-1],X=t=>49+3.77*t;
    let b='';
    for(const grouped of [false,true]){
      const y=grouped?275:30;
      b+=heading(18,y,grouped?'(b)  Grouped offsets':'(a)  Mixed offsets')
        +text(538,y,'Arrival (ps)',18,muted,'end',600);
      for(const v of [0,25,50,75,100]){
        b+=line(X(v),y+13,X(v),y+169,grid,1.4)+text(X(v),y+191,v,17,muted);
      }
      for(let row=0;row<4;row++){
        let time=0;
        const z=y+16+row*39;
        b+=text(13,z+22,'D'+(row+1),18,muted,'start');
        for(let i=0;i<8;i++){
          const t=data[grouped?row:(i+row)%4],end=time+12.5+t;
          b+=rect(X(time),z,X(end)-X(time),32,t<0?paleBlue:paleOrange,paper,0,1.6)
            +text(X((time+end)/2),z+22,(t>0?'+':'−')+Math.abs(t),18,t<0?blue:orange,'middle',600);
          time=end;
        }
        b+=text(538,z+23,time,20,time>110?red:ink,'end',650);
      }
      b+=line(X(110),y+10,X(110),y+(grouped?98:175),red,2,'4 4')
        +(grouped?line(X(110),y+122,X(110),y+175,red,2,'4 4'):'')
        +text(X(110),y+191,'110',17,red,'middle',650);
    }
    return svg(504,b+line(18,243,542,243,grid)+text(280,491,'Time from launch (ps)',19,ink,'middle',600));
  }
  const sd=rho=>Math.sqrt(32*(1+7*rho));
  const density=(x,rho)=>Math.exp(-.5*((x-100)/sd(rho))**2)/(Math.sqrt(2*Math.PI)*sd(rho));
  const cdf=(t,rho)=>{
    const z=(t-100)/sd(rho),x=Math.abs(z),u=1/(1+.2316419*x);
    const tail=Math.exp(-.5*x*x)/Math.sqrt(2*Math.PI)*u*(.31938153+u*(-.356563782+u*(1.781477937+u*(-1.821255978+u*1.330274429))));
    return z>=0?1-tail:tail;
  };
  const bell=(r,t)=>plot({x:[50,150],y:[0,.08],xlabel:'Path delay (ps)',ylabel:'Probability density (1/ps)',series:[
    {points:curve(t,150,x=>density(x,r)),shade:paleOrange,width:0},
    {name:'ρ = 0',points:curve(50,150,x=>density(x,0)),color:blue},
    {name:'ρ = '+r.toFixed(2),points:curve(50,150,x=>density(x,r)),color:orange,dash:'7 4'},
    guide(t,0,t,.08,red,'Deadline')],dots:[{x:t,y:density(t,r),color:orange}]});
  const variation={
    diagrams:[
      {alt:['The same 32 individual gate offsets grouped in two different ways produce different path delays.','같은 gate offset 32개를 두 방식으로 나누자 path delay가 달라집니다.'],
       caption:['Each row is one die. A segment lasts 12.5 ps plus the offset printed on it. Regrouping the same offsets makes the third path cross the 110 ps deadline (red). These four dies illustrate grouping, not a population distribution.','한 줄이 die 하나입니다. 각 구간의 길이는 12.5 ps에 구간 안에 적힌 값을 더한 시간입니다. (b)에서는 같은 값들을 다르게 묶었더니 세 번째 die에서만 빨간 선(110 ps)을 넘습니다. 이 예시의 die 네 개로 전체 분포를 추정할 수는 없습니다.'],draw:dies},
      {alt:['Two bell curves centered at 100 ps have different areas beyond a 110 ps deadline.','중심이 100 ps인 두 분포에서 110 ps를 넘는 면적이 다릅니다.'],
       caption:['The shaded tail under the orange curve represents late arrivals at ρ = 0.50. The blue curve has much less area beyond the same 110 ps deadline.','주황색 곡선 아래 색칠한 부분은 ρ = 0.50일 때 110 ps를 넘길 확률에 해당합니다. 같은 기준으로 비교하면 파란색 곡선에서 늦게 도착하는 비율이 훨씬 작습니다.'],draw:()=>bell(.5,110)}
    ],
    title:['How much of the spread is shared?','같은 die 안에서 gate delay가 얼마나 비슷하게 변할까요?'],
    lead:['Move the correlation while holding the spread of one gate fixed. Try a deadline on either side of 100 ps.','gate 하나의 표준편차는 그대로 두고 correlation을 바꿔 보세요. deadline을 100 ps 전후로 바꾸면 결과가 어떻게 달라질까요?'],
    controls:[['r','Correlation ρ','Correlation ρ',0,1,.05,.5],['t','Deadline','Deadline',85,135,1,110,'ps']],
    render:(v,ko)=>({charts:[bell(v.r,v.t),plot({x:[0,1],y:[0,100],xlabel:'Correlation ρ',ylabel:'Timing yield (%)',series:[
      {name:'Selected deadline',points:curve(0,1,r=>100*cdf(v.t,r)),color:orange},guide(v.r,0,v.r,100,red,'Selected ρ')],
      dots:[{x:v.r,y:100*cdf(v.t,v.r),color:red}]})],
      readout:'σ = '+sd(v.r).toFixed(2)+' ps, Yield = '+(100*cdf(v.t,v.r)).toFixed(2)+'%',
      note:v.t===100?(ko?'deadline이 평균과 같아 절반이 통과합니다.':'The deadline equals the mean; half pass.'):(ko?'같은 deadline에서 gate끼리 독립일 때의 yield: ':'At the same deadline, independent gates give ')+(100*cdf(v.t,0)).toFixed(2)+'%.'})
  };

  // 22 • symmetric 6T SRAM with both access gates on one wordline.
  function sram(){
    // Stagger the two CMOS pairs: feedback closes without a wire crossing.
    // PMOS uses a gate bubble. A terminal on the bar is never a gate contact.
    const wire=(a,b,c,d,col)=>line(a,b,c,d,col,2.6);
    const off='#8797a4';
    const inverter=(x,y,s)=>{
      const input=s>0?blue:orange,output=s>0?orange:blue;
      const inputX=x-s*87;
      let b=wire(inputX,y-43,inputX,y+43,input)+dot(inputX,y,input)
        +wire(x,y-29,x,y+29,output)+dot(x,y,output)
        +line(x-15,y-81,x+15,y-81,ink,3)+sub(x,y-94,'V','DD',ink,18)+ground(x,y+81);
      for(const p of [-1,1]){
        const u=x-15*s,v=y+43*p,on=p===-s,c=on?output:off;
        b+=wire(x,y+81*p,x,v+14*p,c)
          +wire(x,v-14,x-15*s,v-14,c)+wire(x,v+14,x-15*s,v+14,c)
          +line(u,v-19,u,v+19,c,4.4)+line(u-8*s,v-16,u-8*s,v+16,input,3)
          +wire(inputX,v,u-8*s,v,input)
          +(p<0?circle(u-13*s,v,5,paper,input,2.4):'')
          +text(x+s*(on&&s<0?26:15),v+6,(p<0?'P':'N')+(on?' on':' off'),18,on?c:muted,s>0?'start':'end',600);
      }
      return b;
    };
    const access=x=>wire(x,47,x,247,orange)+dot(x,47,orange)
      +line(x-17,247,x+17,247,orange,3)+line(x-21,255,x+21,255,ink,4)
      +wire(x-16,255,x-16,270,ink)+wire(x+16,255,x+16,270,ink);
    return svg(510,
      label(31,31,'BL')+label(529,31,'BLB')+label(280,31,'WL high',orange)
      +line(31,45,31,471,muted,3)+line(529,45,529,471,muted,3)
      +line(93,47,467,47,orange,2.6)+access(93)+access(467)
      +rect(165,87,230,182,'#fff2e4','none')+rect(165,300,230,182,'#edf4fa','none')
      +inverter(333,172,1)+inverter(227,385,-1)
      +path('M246 172H155V385H227',blue,2.8)+path('M314 385H405V172H333',orange,2.8)
      +wire(31,270,77,270,ink)+wire(109,270,155,270,blue)+dot(31,270)+dot(155,270,blue)
      +wire(529,270,483,270,ink)+wire(451,270,405,270,orange)+dot(529,270)+dot(405,270,orange)
      +label(137,147,'Q low',blue)+label(438,420,'Q̅ high',orange)
      +path('M48 289H138V313',red,3.5)+arrow(138,313,138,358,red,3.5)+line(138,358,138,385,red,3.5)
      +path('M138 385V401H213V414',red,3.5)+arrow(213,414,213,459,red,3.5)
      +label(83,335,'Read',red)+label(83,358,'current',red));
  }
  const snm=r=>{const k=(1-r)/.3;return (.35+k*(.35-r))/(1+k);};
  function butterfly(v,r){
    const f=[[0,v],[.35*v,v],[.65*v,r*v],[v,r*v]];
    const b=v*.65,a=r*v,s=snm(r)*v;
    const swap=p=>p.map(([x,y])=>[y,x]);
    // Inset the voltage range on both axes and keep one scale for the SNM squares.
    const pad=12,scale=340-2*pad,x=t=>111+pad+scale*t,y=t=>388-pad-scale*t;
    let g=text(16,26,'Voltage at Q̅ (V)',18,ink,'start',600);
    for(const z of [0,.2,.4,.6,.8,1]){
      g+=line(x(z),48,x(z),388,grid,1)+line(111,y(z),451,y(z),grid,1)
        +text(x(z),411,z,17,muted)+text(95,y(z)+6,z,17,muted,'end');
    }
    g+=text(281,439,'Voltage at Q (V)',18)+line(111,48,111,388,muted)+line(111,388,451,388,muted)
      +line(x(0),y(0),x(1),y(1),grid,1.8,'5 5');
    for(const [p,q] of [[a,b],[b,a]])g+=rect(x(p),y(q+s),scale*s,scale*s,'#efe7f9',violet,0,2);
    g+=poly(f.map(([u,w])=>[x(u),y(w)]),blue,3.5)+poly(swap(f).map(([u,w])=>[x(u),y(w)]),orange,3.5)
      +circle(x(a),y(v),5,blue)+circle(x(v),y(a),5,orange)
      +text(82,475,'Inverter 1',18,blue,'middle',600)+text(250,475,'Inverter 2',18,orange,'middle',600)
      +rect(345,459,18,18,'#efe7f9',violet)+text(376,475,'SNM square',18,violet,'start',600);
    return svg(495,g);
  }
  const memory={
    diagrams:[
      {alt:['The two access NMOS gates share WL. Q low turns on the upper PMOS, and the high complementary node turns on the lower NMOS.','WL 한 가닥으로 양쪽 access NMOS를 제어합니다. Q가 low라 위쪽 PMOS가 켜지고 반대쪽 node가 high라 아래쪽 NMOS가 켜집니다.'],
       caption:['Each shaded inverter contains one PMOS (P, with a gate bubble) and one NMOS (N). The red arrows trace read current from BL through the left access NMOS, Q and the lower inverter’s pull-down to ground.','색칠한 부분이 각각 inverter 하나입니다. Gate에 작은 원이 있는 쪽이 PMOS(P), 없는 쪽이 NMOS(N)입니다. 빨간 화살표는 BL에서 왼쪽 access NMOS와 Q를 거쳐 아래쪽 inverter의 pull-down으로 흐르는 전류를 나타냅니다.'],draw:sram},
      {alt:['The transfer curve and its reflection form two lobes, each containing a square.','transfer curve와 대각선에 대해 대칭인 곡선 사이에 정사각형 두 개가 들어갑니다.'],
       caption:['For the static read test, WL, BL and BLB are held at 0.8 V. The blue curve gives the voltage at Q̅ for each Q; read the orange curve from Q̅ to Q. The dots mark the two stable states. At r = 0.1 each square has a side of 220 mV.','Read SNM을 구하려고 WL, BL, BLB의 전압을 모두 0.8 V로 고정했습니다. 파란 곡선은 가로축에서 Q를 정한 뒤 세로축에서 Q̅를 읽습니다. 주황색 곡선은 반대로 세로축에서 Q̅를 정하고 가로축에서 Q를 읽습니다. 두 점은 안정된 두 상태를 나타냅니다. r = 0.1일 때 각 정사각형의 한 변은 220 mV입니다.'],draw:()=>butterfly(.8,.1)}
    ],
    title:['Can a larger read SNM come at the cost of a slower read?','Read SNM이 커지면 읽는 데 더 오래 걸릴까요?'],
    lead:['Keep the supply fixed. Raise the ratio by reducing the access conductance. Compare the squares with the hold margin.','전원 전압을 고정하고 access transistor의 conductance를 줄여 비율을 높여 보세요. 정사각형의 한 변을 hold SNM과 비교해 보세요.'],
    controls:[['g','Pull-down / access','Pull-down / access',3,15,.5,9],['v','Supply','공급 전압',.5,1,.05,.8,'V']],
    render:(v,ko)=>{
      const r=1/(1+v.g),mv=q=>(1000*q*v.v).toFixed(1);
      return {charts:[butterfly(v.v,r)],readout:'Read SNM : '+mv(snm(r))+' mV, Hold : '+mv(.35)+' mV',
        note:(ko?'Read SNM을 구할 때 Q의 낮은 쪽 전압은 ':'Static low level at Q: ')+mv(r)+(ko?' mV입니다. 이 예제에서는 전원 전압이 바뀌어도 정규화한 곡선 모양은 같습니다.':' mV. The normalized curve is independent of supply in this model.')};
    }
  };

  // 23 • same prior, kernel, query order and budget as the Python experiment.
  const xs=Array.from({length:41},(_,i)=>i);
  const cheap=x=>63+.036*(x-17)**2;
  const exact=x=>cheap(x)+3*Math.cos(.6*x)+4*Math.exp(-.5*((x-20)/2)**2);
  const kernel=(x,y)=>25*Math.exp(-.5*((x-y)/4)**2);
  const series=(fn,name,color,dash='')=>({name,color,dash,points:xs.map(x=>[x,fn(x)])});
  function posterior(ids,weight){
    const m=xs.map(()=>70), k=xs.map(x=>xs.map(y=>kernel(x,y)));
    for(const j of ids){
      const col=k[j].slice(),v=k[j][j]+1e-8,e=exact(j)-m[j];
      for(const x of xs){
        m[x]+=col[x]*e/v;
        for(const y of xs)k[x][y]-=col[x]*col[y]/v;
      }
    }
    const sd=xs.map(x=>Math.sqrt(Math.max(0,k[x][x])));
    const low=xs.map(x=>m[x]-weight*sd[x]);
    const next=xs.filter(x=>!ids.includes(x)).sort((a,b)=>low[a]-low[b])[0];
    return {m,sd,low,next};
  }
  const gp=(s,d=[],y=[55,85])=>plot({x:[0,40],y,xlabel:'Setting',ylabel:'Delay (ps)',series:s,dots:d,height:358});
  function prediction(ids,weight,initial=false){
    const {m,sd,low,next}=posterior(ids,weight);
    const s=[series(x=>m[x],'Mean',blue),series(x=>low[x],initial?'Mean ± 1σ':'Search score',orange,'7 4')];
    if(initial){
      const upper=series(x=>m[x]+sd[x],'',orange,'7 4');
      const band=[...upper.points,...s[1].points.slice().reverse()];
      s.unshift({points:band,closed:true,width:0,shade:'#fff0df'});
      s.push(upper);
    }
    else{
      s.unshift({points:[...s[0].points,...s[1].points.slice().reverse()],closed:true,width:0,shade:'#ffe5c7'});
      if(ids.length<8)s.push(guide(next,55,next,85,red,'Next query'));
      // Reserve the same legend row after the last call, without a ninth query.
      else s.push({name:'Best observed',points:[],color:red,markerOnly:true});
    }
    const best=Math.min(...ids.map(exact));
    return gp(s,ids.map(x=>({x,y:exact(x),color:ids.length===8&&exact(x)===best?red:ink,r:5})),initial?[64,80]:undefined);
  }
  function hypervolume(){
    const x=t=>63+(t-4)*66,y=t=>266-(t-60)*4;
    let g='';
    for(const z of [4,5,6,7,8,9,10,11])g+=line(x(z),46,x(z),266,grid,1)+text(x(z),289,z,17,muted);
    for(const z of [60,70,80,95,110])g+=line(63,y(z),525,y(z),grid,1)+text(52,y(z)+6,z,17,muted,'end');
    g+=line(63,46,63,266)+line(63,266,525,266)+text(20,25,'Delay (ps)',18,ink,'start',600)+text(295,320,'Power (mW)',18)
      +rect(x(6),y(110),x(11)-x(6),y(95)-y(110),paleBlue,'none')
      +rect(x(9),y(95),x(11)-x(9),y(70)-y(95),paleBlue,'none')
      +rect(x(7),y(95),x(9)-x(7),y(80)-y(95),paleOrange,orange,0,2)
      +poly([[x(6),y(110)],[x(6),y(95)],[x(9),y(95)],[x(9),y(70)],[x(11),y(70)]],blue,3)
      +circle(x(6),y(95),6,blue)+circle(x(9),y(70),6,blue)+circle(x(7),y(80),6,orange)
      +circle(x(11),y(110),6,ink)+text(511,53,'reference',17,ink,'end')
      +label(327,162,'2 × 15',orange)+text(250,218,'candidate',18,orange,'end');
    return svg(340,g);
  }
  const search={
    diagrams:[
      {alt:['A smooth cheap prediction and a more irregular evaluator for the same 41 settings.','41개 설정에서 저비용 모델은 매끄럽지만 정밀 모델에는 굴곡이 있습니다.'],
       caption:['The lowest point on the dashed blue curve is at setting 17. The solid orange curve reaches its minimum at 15. The search can see only the orange points it has evaluated.','파란 점선에서 delay가 가장 짧은 설정은 17이지만, 주황색 실선에서는 15입니다. 탐색 도중에는 직접 평가한 설정에서만 주황색 곡선의 값을 알 수 있습니다.'],
       draw:()=>gp([series(cheap,'Cheap model',blue,'7 4'),series(exact,'Full evaluator',orange)])},
      {alt:['One observation raises the nearby GP mean and reduces local uncertainty.','관측점 주위에서는 GP 평균이 올라가고 불확실성은 작아집니다.'],
       caption:['After observing setting 0, the two dashed curves touch near that point. Far away the model still expects 70 ± 5 ps at one standard deviation.','설정 0을 평가하면 그 근처에서 두 점선이 만납니다. 멀리 떨어진 곳은 여전히 평균 70 ps, 표준편차 5 ps입니다.'],draw:()=>prediction([0],1,true)},
      {alt:['A new power-delay point adds a rectangle between two existing points of the frontier.','새로운 power-delay 조합을 추가하면 기존 두 점 사이에 직사각형만큼 면적이 늘어납니다.'],
       caption:['Smaller is better on both axes. The candidate adds 2 mW × 15 ps of dominated area against the same reference.','두 축 모두 값이 작을수록 좋습니다. 같은 기준점에서 새 후보가 추가하는 면적은 2 mW × 15 ps입니다.'],draw:hypervolume}
    ],
    title:['Where would you spend the next call?','다음에는 어느 설정을 평가할까요?'],
    lead:['Start with three observations and raise the weight. The shaded gap is weight × predicted standard deviation, not a gain in circuit speed. The dashed score picks the next setting. The lower plot reveals the actual delays for comparison.','처음 세 곳만 평가한 상태에서 가중치를 높여 보세요. 음영의 폭은 예측한 표준편차에 가중치를 곱한 값입니다. 그만큼 회로가 빨라졌다는 뜻은 아닙니다. 점선으로 표시한 점수로 다음 후보를 고릅니다. 아래 그래프에서 그 후보의 실제 delay를 확인해 보세요.'],
    controls:[['n','Calls completed','평가 횟수',3,8,1,4],['w','Exploration weight','탐색 가중치',0,3,.25,2]],
    render:(v,ko)=>{
      const ids=[0,20,40];
      while(ids.length<v.n)ids.push(posterior(ids,v.w).next);
      const {next}=posterior(ids,v.w),best=Math.min(...ids.map(exact));
      if(ids.length===8)return {
        charts:[prediction(ids,v.w),gp([series(exact,'Full evaluator',muted),{name:'Best observed',points:[],color:red,markerOnly:true}],ids.map(x=>({x,y:exact(x),color:exact(x)===best?red:ink})))],
        readout:(ko?'최종 최단 delay: ':'Best after 8 calls: ')+best.toFixed(3)+' ps, x = '+ids.find(x=>exact(x)===best),
        note:(ko?'평가 순서: ':'Query order: ')+ids.join(' → ')};
      return {charts:[prediction(ids,v.w),gp([series(exact,'Full evaluator',muted),guide(next,55,next,85,red,'Next query')],ids.map(x=>({x,y:exact(x),color:ink})))],
        readout:(ko?'현재 최단 delay: ':'Best so far: ')+best.toFixed(3)+(ko?' ps, 다음 설정: ':' ps, Next setting: ')+next,
        note:(ko?'다음 평가까지의 순서: ':'Query order including next: ')+[...ids,next].join(' → ')};
    }
  };

  return {'18':comparison,'19':sensitivity,'20':capstone,'21':variation,'22':memory,'23':search};
};
