'use strict';

// Additional plates for the comparison studies and the optional investigations.
module.exports = (g,a) => {
  const {svg,plot,line,rect,circle,text,curve,palette}=g;
  const {blue,orange,red,violet,ink,muted,grid}=palette;
  const heading=(x,y,t,c=ink)=>text(x,y,t,19,c,'middle',600);
  const reference=(x,y,u,v,name)=>({name,points:[[x,y],[u,v]],color:red,width:2,dash:'6 4'});
  const mark=(x,y,c)=>circle(x,y,6,c,'white',1.5);

  // 18. Keep log spacing, but label the actual current rather than a log of a unit.
  function swing(){
    const X=v=>90+1.06*v,Y=i=>226-44*i;
    let s=text(16,27,'Drain current (nA, log scale)',19,ink,'start',600);
    for(let i=-1;i<=3;i++)s+=line(90,Y(i),514,Y(i),grid,1)
      +text(76,Y(i)+6,10**i,18,muted,'end');
    for(let v=0;v<=400;v+=100)s+=line(X(v),50,X(v),270,grid,1)+text(X(v),294,v,18,muted);
    s+=line(90,50,90,270,muted,1.4)+line(90,270,514,270,muted,1.4)
      +text(302,324,'Gate voltage (mV)',18);
    s+=text(103,79,'1 µA reference',18,muted,'start',600)+line(90,Y(3),514,Y(3),muted,1.5,'5 5');
    [[75,300,blue,'75 mV/dec'],[100,300,orange,'100 mV/dec'],[100,400,violet,'Matched Ioff']].forEach(([m,t,c,l],j)=>{
      const h=Y(3-t/m),d=j===2?'7 4':'';
      s+=line(X(0),h,X(t),Y(3),c,3,d);
      if(j===1)s+=mark(X(0),h,c);
      if(j===2)s+=mark(X(t),Y(3),c);
      const x=16+j*173;
      s+=line(x,349,x+24,349,c,3,d)+text(x+31,355,l,17,c,'start',600);
    });
    return svg(373,s+mark(X(0),Y(-1),blue)+mark(X(300),Y(3),blue));
  }
  a['18'].diagrams.push({draw:swing,
    alt:['Two straight log-current curves meet at 300 mV. Shifting the gentler one to 400 mV matches the lower off current.',
      '두 소자에서 기준 전류가 흐르는 전압은 300 mV입니다. 기울기가 작은 쪽을 400 mV까지 옮기면 off current가 같아집니다.'],
    caption:['The solid lines share a constant-current threshold. The dashed line instead shares the blue curve’s off current at zero gate bias.',
      '두 실선은 같은 전류를 기준으로 구한 threshold voltage가 같습니다. 반면 점선은 gate 전압이 0일 때 파란 실선과 전류가 같습니다.']});

  // 19. Aligned vertical scales let the reader compare the two interactions.
  function slopes(){
    const Y=d=>265-5*(d-60);
    let s=text(16,26,'Delay (ps)',18,muted,'start',600);
    for(const d of [60,70,80,90,100]){
      s+=text(53,Y(d)+6,d,17,muted,'end');
      for(const x of [65,315])s+=line(x,Y(d),x+212,Y(d),grid,1);
    }
    for(const j of [0,1]){
      const x=96+250*j;
      s+=heading(x+73,48,j?'Block maximum':'Second path')
        +text(x,289,'Off',18)+text(x+146,289,'On',18);
      for(const u of [1,2]){
        const c=u===1?blue:orange;
        const D=b=>Math.max(j?40+60/u:0,68+8*u-b*(7+3*u));
        const p=Y(D(0)),q=Y(D(1));
        s+=line(x,p,x+146,q,c,3)+mark(x,p,c)+mark(x+146,q,c)
          +text(x-9,p+6,D(0),17,c,'end',600)+text(x+155,q+6,D(1),17,c,'start',600);
      }
    }
    return svg(348,s+line(296,34,296,299,grid,1.5)+heading(76,329,'Buffer')
      +mark(179,322,blue)+text(194,328,'Size 1',18,blue,'start',600)
      +mark(347,322,orange)+text(362,328,'Size 2',18,orange,'start',600));
  }
  a['19'].diagrams.push({draw:slopes,
    alt:['The buffer saves 10 or 13 ps on the second path, but 0 or 13 ps on the whole block.',
      'buffer로 두 번째 path의 delay는 10 또는 13 ps 줄지만 block 전체로는 0 또는 13 ps 줄어듭니다.'],
    caption:['Follow each line from buffer off to on. At size 1 the improvement vanishes from the block report because the first path still takes 100 ps.',
      '각 선의 왼쪽 끝은 buffer를 넣기 전, 오른쪽 끝은 넣은 뒤입니다. 크기 1에서는 첫 path에 여전히 100 ps가 걸려 block 전체는 빨라지지 않습니다.']});

  // 20. Resolve both sides of the near cancellation, not just the net winner.
  function penalty(){
    const gain=Math.LN2*4*14/6;
    return plot({x:[.2,1.4],y:[5.6,7.6],xticks:[.2,.6,1,1.4],yticks:[5.6,6,6.4,6.8,7.2,7.6],
      xlabel:'Wire resistance (kΩ)',ylabel:'Time (ps) for X2 to X3 at 14 fF',
      series:[{name:'Extra input delay',points:curve(.2,1.4,r=>Math.LN2*2*(4+r)),color:blue},
        {name:'Output time saved',points:[[.2,gain],[1.4,gain]],color:orange,dash:'7 4'}],
      dots:[.6,1].map(x=>({x,y:Math.LN2*2*(4+x),color:blue})).concat([{x:2/3,y:gain,color:red}])});
  }
  a['20'].diagrams.push({draw:penalty,
    alt:['At 14 fF, enlarging the receiver saves 6.47 ps at the output. Input delay increases by that much at two thirds of a kilohm.',
      '14 fF에서 gate를 키우면 출력 쪽에서 6.47 ps를 절약합니다. 배선 저항이 약 0.67 kΩ이면 입력 쪽에서 그만큼 더 걸립니다.'],
    caption:['Read from right to left as the wire improves. Below the dashed line the extra time at the input is smaller than the saving at the output.',
      '배선 저항을 낮추면 파란 점이 오른쪽에서 왼쪽으로 이동합니다. 점선 아래에서는 출력에서 아낀 시간이 입력에서 더 걸리는 시간보다 깁니다.']});

  // Card change at fixed X2. Connect the two increments head to tail.
  function sheets(){
    const X=t=>225+t*345;
    let s=text(16,27,'Delay change: card 1 minus card 0 (ps)',22,ink,'start',650);
    for(const t of [-.3,0,.3,.6,.9]){
      s+=text(X(t),61,String(t).replace('-','−'),20,muted)
        +line(X(t),72,X(t),375,t===0?ink:grid,t===0?2:1.6);
    }
    for(const n of [3,4]){
      const y=n===3?102:269;
      const f=n/3,r=3/f+1,z=3/(1.05*f)+1;
      const dt=(a,b)=>Math.LN2*(a*(3+b)+.6*(1+b));
      const input=dt(z,4*f*1.1)-dt(r,4*f);
      const output=Math.LN2*(z-r)*8,net=input+output;
      s+=text(12,y+7,n+' sheets',21,ink,'start',650)
        +text(12,y+48,'X2 out',20,blue,'start',600)
        +text(12,y+89,'Total',20,ink,'start',600)
        +g.arrow(X(0),y,X(input),y,orange,5)
        +text(X(input/2),y-10,'+'+input.toFixed(3),20,orange,'middle',650)
        +line(X(input),y,X(input),y+41,muted,1.6,'4 4')
        +g.arrow(X(input),y+41,X(net),y+41,blue,5)
        +text(X((input+net)/2),y+31,'−'+(-output).toFixed(3),20,blue,'middle',650)
        +line(X(net),y+41,X(net),y+82,muted,1.6,'4 4')
        +line(X(0),y+82,X(net),y+82,ink,3)
        +circle(X(net),y+82,6,ink)
        +text(Math.max(X(net),X(0))+15,y+89,(net>0?'+':'−')+Math.abs(net).toFixed(3),22,ink,'start',650);
    }
    return svg(418,s+line(26,218,535,218,grid,1.5)
      +g.arrow(29,400,76,400,orange,4)+text(87,407,'To X2 input',20,orange,'start',600)
      +g.arrow(311,400,264,400,blue,4)+text(326,407,'Through X2',20,blue,'start',600));
  }
  a['20'].diagrams.push({draw:sheets,
    alt:['With three sheets the return arrow crosses zero. With four it stops to the right of zero.',
      'Sheet가 3장이면 왼쪽으로 향하는 화살표가 0을 지나지만 4장이면 0에 못 미칩니다.'],
    caption:['At 48 nm CPP and 24 nm metal pitch, follow the arrows from zero. Card 1 costs time up to the X2 input and saves time at the output. The dot is the net change, calculated before rounding.',
      'CPP는 48 nm, metal pitch는 24 nm입니다. 0부터 화살표를 따라가 보세요. Card 1로 바꾸면 X2 입력까지는 더 오래 걸리고 출력은 더 빨리 방전됩니다. 반올림하기 전에 두 시간의 변화를 더한 값이 검은 점입니다.']});

  // 21. Distinct signs can cancel only if the experiment allows them to differ.
  function coins(){
    let s=text(16,27,'Probability (%)',19,ink,'start',600);
    for(const p of [0,25,50]){
      const y=219-p*3;
      s+=text(49,y+6,p,18,muted,'end')+line(61,y,524,y,grid,1);
    }
    for(const [j,p,q] of [[0,25,50],[1,50,0],[2,25,50]]){
      const x=133+j*158;
      for(const [w,h,c] of [[x-26,p,blue],[x+26,q,orange]]){
        if(h)s+=rect(w-21,219-3*h,42,3*h,c,'none',2);
        s+=text(w,210-3*h,h+'%',17,c,'middle',600);
      }
      s+=text(x,245,['−4','0','+4'][j],18);
    }
    return svg(335,s+line(61,219,524,219,muted,1.5)+text(291,276,'Combined offset (ps)',19)
      +rect(43,299,20,16,blue,'none')+text(72,313,'Separate tosses',18,blue,'start',600)
      +rect(304,299,20,16,orange,'none')+text(333,313,'One shared toss',18,orange,'start',600));
  }
  a['21'].diagrams.splice(1,0,{draw:coins,
    alt:['Independent coin tosses put half the probability at zero combined offset. One shared toss puts half at each extreme.',
      '동전을 따로 던지면 합이 0일 확률이 절반입니다. 한 번만 던지면 양 끝에 확률이 절반씩 모입니다.'],
    caption:['The middle bar counts two orders: early then late, or late then early. A shared toss rules out both.',
      '먼저 빠르고 나중에 느린 경우와 그 반대가 가운데 막대에 해당합니다. 동전을 한 번만 던지면 두 경우 모두 나올 수 없습니다.']});

  // 22. 1 fF / 1 mS = 1 ps. Keep C_BL and sensing threshold fixed across variants.
  const seriesG=(ga,gd)=>ga*gd/(ga+gd);
  const senseTime=(v,h)=>-20*Math.log1p(-.05/v)/h;
  function discharge(v=.8,ratio=null){
    const lab=ratio!=null;
    const base=seriesG(lab ? .06 : .1,.9);
    const h=lab?seriesG(.9/ratio,.9):seriesG(.05,.45);
    // End the lab traces at sensing. The static plate also shows later discharge.
    const trace=(c,name,color,dash='')=>({name,color,dash,points:curve(0,lab?senseTime(v,c):40,t=>-1000*v*Math.expm1(-t*c/20))});
    const top=lab?60:140,ts=senseTime(v,h),ref=senseTime(v,base);
    return plot({x:[0,40],y:[0,top],yticks:lab?[0,10,20,30,40,50,60]:[0,35,70,105,140],xticks:[0,10,20,30,40],height:lab?406:369,
      xlabel:'Time after connection (ps)',ylabel:lab?'BLB minus BL up to sensing (mV)':'BLB minus BL (mV)',
      series:[trace(base,lab?'Ratio 15, same supply':'Baseline at 0.80 V',blue),trace(h,lab?'Selected access':'Both halved',orange,'7 4'),
        reference(0,50,40,50,'Sense threshold'),{points:[[20,0],[20,top]],color:muted,dash:'3 4',name:'Deadline'},
        ...(lab?[{points:[[ts,0],[ts,50]],color:orange,width:1.7,dash:'4 4'},
          {points:[[20,56],[ts,56]],color:ts<=20?blue:red,width:5}]:[])],
      dots:[{x:ref,y:50,color:blue,r:7},{x:ts,y:50,color:orange,r:5}]});
  }
  const memory=a['22'],before=memory.render;
  memory.diagrams.push({draw:()=>discharge(),
    alt:['At the same pull-down to access ratio, halving both conductances doubles the time to a 50 mV bitline differential.',
      'pull-down과 access의 비율이 같아도 두 conductance를 모두 절반으로 줄이면 bitline 전압 차이가 50 mV에 도달하는 시간이 두 배가 됩니다.'],
    caption:['Both curves start with BL and BLB at 0.80 V and the same divider voltage at Q. Halving both conductances (orange dashes) doubles the time to reach 50 mV. Only the blue curve meets the 20 ps deadline.',
      '두 경우 모두 BL과 BLB의 초기 전압은 0.80 V이고, 전압 분배로 구한 Q의 초기 전압도 같습니다. 두 conductance를 모두 절반으로 줄이면(주황색 점선) 전압 차이가 50 mV에 도달하는 시간이 두 배로 늘어납니다. 20 ps 안에 기준을 만족하는 건 파란색 곡선뿐입니다.']});
  memory.lead=['Keep the pull-down at 0.90 mS. Raising the ratio weakens the access transistor. Each bitline has 20 fF. The traces end at a 50 mV difference. The line above them shows how early (blue) or late (red) the orange trace reaches that threshold relative to 20 ps.',
    'Pull-down의 conductance가 0.90 mS로 일정하므로 비율을 높일수록 access transistor에 흐르는 초기 전류가 줄어듭니다. 각 bitline의 capacitance는 20 fF입니다. 두 곡선은 전압 차이가 50 mV에 이르는 시점까지만 그렸습니다. 주황색 곡선이 기준에 도달하면 20 ps까지 남은 시간은 파란 가로선으로, 초과한 시간은 빨간 가로선으로 표시합니다.'];
  memory.render=(v,ko)=>{
    const r=before(v,ko),ga=.9/v.g,h=seriesG(ga,.9),t=senseTime(v.v,h);
    r.charts.push(discharge(v.v,v.g));
    r.note=(ko?'Read 중 Q의 DC 전압: ':'Static Q: ')+(1000*v.v/(1+v.g)).toFixed(1)+' mV, Access: '+ga.toFixed(3)+' mS'
      +(ko?', 초기 전류: ':', Initial current: ')+(1000*v.v*h).toFixed(1)+' µA, 50 mV: '+t.toFixed(2)+' ps'
      +(ko?(t<=20?' (기한 내)':' (기한 초과)'):(t<=20?' (on time)':' (late)'));
    return r;
  };

  // 23. Two hypothetical predictions illustrate the decision rule, not the outcome.
  a['23'].diagrams.splice(2,0,{
    alt:['The scores of two candidates cross at weight 1. Above it, B has the lower score.',
      '두 후보의 점수는 가중치가 1일 때 같습니다. 그보다 크면 B의 점수가 더 낮습니다.'],
    caption:['One unit of weight subtracts 1 ps from A but 5 ps from B. The steeper line wins the next evaluation once it passes below the other line.',
      '가중치가 한 단위 커지면 A의 점수는 1 ps, B의 점수는 5 ps씩 줄어듭니다. 교차점 오른쪽에서는 B를 먼저 평가합니다.'],
    draw:()=>plot({x:[0,3],y:[52,70],xticks:[0,1,2,3],yticks:[52,56,60,64,68],
      xlabel:'Exploration weight',ylabel:'Search score (ps, lower goes first)',
      series:[{name:'A : 64 − w',color:blue,points:[[0,64],[3,61]]},
        {name:'B : 68 − 5w',color:orange,points:[[0,68],[3,53]],dash:'7 4'}],
      dots:[{x:1,y:63,color:red},{x:2,y:62,color:blue},{x:2,y:58,color:orange}]})});

  // The optimizer sees verified observations, but the cost ledger keeps every attempt.
  function audit(){
    const {arrow}=g, cols=[93,277,461];
    const fork=(x,y,a,b)=>line(x,y,x,y+14,muted)
      +line(a,y+14,b,y+14,muted)+arrow(a,y+14,a,y+41,muted)+arrow(b,y+14,b,y+41,muted);
    let s=text(280,27,'Request and new run directory',22,ink,'middle',650)
      +fork(280,36,93,369)+heading(93,100,'ngspice: inv7',blue)+heading(369,100,'OpenROAD: sta9',blue)
      +arrow(93,109,93,150,muted)+fork(369,109,277,461);
    for (const [i,x] of cols.entries()){
      const color=i===2?blue:red;
      s+=text(x,173,['No crossing','sta8 report','sta9 report'][i],20)
        +text(x,199,['No tphl','+30 ps','−12 ps'][i],20,ink,'middle',600)
        +arrow(x,208,x,232,muted)+arrow(x,276,x,302,color,2,i===2?'':'5 3')
        +text(x,326,['Missing','Wrong ID','Violation'][i],21,color,'middle',650)
        +line(x,334,x,350,muted);
    }
    s+=line(24,235,536,235,blue)+line(24,273,536,273,blue)
      +text(280,261,'Independent check: ID, stage, units, value',21,blue,'middle',600)
      +line(93,350,461,350,muted)+arrow(277,350,277,377,muted)
      +text(280,399,'Record every run and its cost',21,ink,'middle',600);
    return svg(414,s);
  }
  a['23'].diagrams.push({draw:audit,
    alt:['One ngspice and two OpenROAD report cases pass through an independent check. Only the current run has a usable slack value.',
      'ngspice 측정 한 건과 OpenROAD report 두 건을 따로 검증합니다. 이번 실행에서 나온 slack만 쓸 수 있습니다.'],
    caption:['The parser finds a positive slack in sta8. The request is for sta9. Keep its negative slack as a constraint violation and charge the budget even for unusable results.',
      'Parser가 양수인 slack을 찾은 곳은 sta8이지만 요청한 실행은 sta9입니다. sta9의 음수 slack은 제약 위반으로 기록합니다. 쓸 수 없는 결과에도 비용은 듭니다.']});

  // The expected gain is conditional on passing the die-area check. No
  // forecast enters the lower plot until the reader supplies an outcome.
  const left=[6,95], right=[9,70], ref=[11,110], A=[7,80], B=[8,75];
  const gain=([p,t])=>(right[0]-p)*(left[1]-t);
  function expectedBars(a,b){
    const X=z=>64+13*z;
    let body=text(17,28,'Expected gain before the run (mW·ps)',22,ink,'start',600);
    for(const z of [0,10,20,30])body+=line(X(z),44,X(z),142,grid,2)
      +text(X(z),170,z,21,muted);
    for(const [id,value,y,c] of [['A',a,68,orange],['B',b,116,blue]]){
      body+=text(32,y+7,id,23,c,'middle',650)+rect(X(0),y-12,X(value)-X(0),24,c,'none')
        +text(540,y+7,value,22,c,'end',600);
    }
    return svg(183,body);
  }
  function feasibleFront(point,overLimit){
    const X=p=>67+65*(p-4),Y=t=>278-4.4*(t-60);
    const [l,h]=left,[r,d]=right,[maxP,maxT]=ref;
    const region=(p,t,u,v,c)=>rect(X(p),Y(v),X(u)-X(p),Y(t)-Y(v),c,'none');
    let body=text(17,28,'Delay (ps), feasible designs',22,ink,'start',600)
      +region(l,h,maxP,maxT,'#d6e8f7')+region(r,d,maxP,h,'#d6e8f7');
    const edge=[[X(l),Y(maxT)],[X(l),Y(h)]];
    if(point){
      const [p,t]=point;
      body+=region(p,t,r,h,'#ffe3c3');
      edge.push([X(p),Y(h)],[X(p),Y(t)],[X(r),Y(t)]);
    }else edge.push([X(r),Y(h)]);
    edge.push([X(r),Y(d)],[X(maxP),Y(d)]);
    for(const p of [4,5,6,7,8,9,10,11])body+=line(X(p),Y(maxT),X(p),Y(60),'#c0ced8',1)
      +text(X(p),308,p,20,muted);
    for(const t of [60,70,75,80,95,110])body+=line(X(4),Y(t),X(maxP),Y(t),'#c0ced8',1)
      +text(54,Y(t)+6,t,19,muted,'end');
    body+=line(X(4),Y(maxT),X(4),Y(60))+line(X(4),Y(60),X(maxP),Y(60))
      +g.poly(edge,blue,3)+mark(X(l),Y(h),blue)+mark(X(r),Y(d),blue)
      +mark(X(maxP),Y(maxT),ink)+text(X(maxP)-14,Y(maxT)+25,'Reference',20,ink,'end')
      +text(290,340,'Power (mW)',22);
    if(point){
      const [p,t]=point;
      body+=rect(X(p)-7,Y(t)-7,14,14,orange,'white',0,2)
        +text(X(p)-14,Y(t)+7,point===A?'A':'B',22,orange,'end',650);
    }
    if(overLimit)body+=line(374,12,390,28,red,3)+line(374,28,390,12,red,3)
      +text(401,28,'A over limit',21,red,'start',600);
    return svg(354,body);
  }

  a['23b']={
    diagrams:[],
    title:['Which run would you buy?', '어느 후보를 평가할까요?'],
    lead:['Set the chance that A fits. The bars show the expected gain. Choose one outcome separately: 0 before evaluation, 1 A fits, 2 A exceeds the die area limit, 3 B fits. A square marks a new feasible result.',
      'A가 면적 한도를 지킬 확률을 정하면 막대에 기대 개선량이 나타납니다. 평가 결과는 따로 고르세요. 0은 평가 전, 1은 A 통과, 2는 A 면적 초과, 3은 B 통과입니다. 새로 통과한 점은 사각형으로 표시합니다.'],
    controls:[['k','Chance A fits','A 통과 확률',1,11,1,6,'/ 12'],
      ['result','Outcome scenario','평가 결과',0,3,1,0]],
    render({k,result},ko){
      const a=gain(A)*k/12,b=gain(B);
      const winner=a===b?(ko?'동점':'Tie'):(a>b?'A':'B');
      const observed=[null,A,null,B][result];
      const status=ko?['평가 전','A 통과','A 면적 초과','B 통과']:['Not evaluated','A fits','A exceeds limit','B fits'];
      return {
        charts:[expectedBars(a,b),feasibleFront(observed,result===2)],
        readout:(ko?'평가 전 추천: ':'Before the run: ')+winner+' (A: '+a+', B: '+b+' mW·ps)',
        note:status[result]+(result===0?(ko?'. 아래 그래프에는 기존 두 점만 있습니다.':'. Only the original two designs are plotted.')
          :(ko?'. 확인한 증가량: ':'. Realized gain: ')+(observed?gain(observed):0)+' mW·ps.')
      };
    }
  };
};
