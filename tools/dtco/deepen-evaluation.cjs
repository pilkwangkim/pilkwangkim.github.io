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
    let s=text(16,27,'Drain current (nA)  ·  log scale',19,ink,'start',600);
    for(let i=-1;i<=3;i++)s+=line(90,Y(i),514,Y(i),grid,1)
      +text(76,Y(i)+6,10**i,18,muted,'end');
    for(let v=0;v<=400;v+=100)s+=line(X(v),50,X(v),270,grid,1)+text(X(v),294,v,18,muted);
    s+=line(90,50,90,270,muted,1.4)+line(90,270,514,270,muted,1.4)
      +text(302,324,'Gate voltage (mV)',18);
    [[75,300,blue,'75 mV/dec'],[100,300,orange,'100 mV/dec'],[100,400,violet,'100, shifted']].forEach(([m,t,c,l],j)=>{
      const h=Y(3-t/m),d=j===2?'7 4':'';
      s+=line(X(0),h,X(t),Y(3),c,3,d);
      if(j!==2)s+=mark(X(0),h,c);
      if(j!==1)s+=mark(X(t),Y(3),c);
      const x=16+j*173;
      s+=line(x,349,x+24,349,c,3,d)+text(x+31,355,l,17,c,'start',600);
    });
    return svg(373,s);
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
      '왼쪽에서 오른쪽으로 가면 buffer를 추가한 경우입니다. 크기 1에서는 첫 path에 여전히 100 ps가 걸려 block 전체는 빨라지지 않습니다.']});

  // 20. Resolve both sides of the near cancellation, not just the net winner.
  function penalty(){
    const gain=Math.LN2*4*14/6;
    return plot({x:[.2,1.4],y:[5.6,7.6],xticks:[.2,.6,1,1.4],yticks:[5.6,6,6.4,6.8,7.2,7.6],
      xlabel:'Wire resistance (kΩ)',ylabel:'X2 to X3 at 14 fF  ·  time (ps)',
      series:[{name:'Extra input delay',points:curve(.2,1.4,r=>Math.LN2*2*(4+r)),color:blue},
        {name:'Output time saved',points:[[.2,gain],[1.4,gain]],color:orange,dash:'7 4'}],
      dots:[.6,1].map(x=>({x,y:Math.LN2*2*(4+x),color:blue})).concat([{x:2/3,y:gain,color:red}])});
  }
  a['20'].diagrams.push({draw:penalty,
    alt:['At 14 fF, enlarging the receiver saves 6.47 ps at the output. Input delay increases by that much at two thirds of a kilohm.',
      '14 fF에서 gate를 키우면 출력 쪽에서 6.47 ps를 절약합니다. 배선 저항이 약 0.67 kΩ이면 입력 쪽에서 그만큼 더 걸립니다.'],
    caption:['Read from right to left as the wire improves. Below the dashed line the extra time at the input is smaller than the saving at the output.',
      '배선 저항을 낮추면 파란 점이 오른쪽에서 왼쪽으로 이동합니다. 점선 아래에서는 출력에서 아낀 시간이 입력에서 더 걸리는 시간보다 깁니다.']});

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
    const base=seriesG(ratio==null?.1:.06,.9);
    const h=ratio==null?seriesG(.05,.45):seriesG(.9/ratio,.9);
    const trace=(c,name,color,dash='')=>({name,color,dash,points:curve(0,40,t=>-1000*v*Math.expm1(-t*c/20))});
    const top=ratio==null?140:380;
    return plot({x:[0,40],y:[0,top],xticks:[0,10,20,30,40],height:369,
      xlabel:'Time after connection (ps)',ylabel:'BLB minus BL (mV)',
      series:[trace(base,ratio==null?'Baseline at 0.80 V':'Ratio 15, same supply',blue),trace(h,ratio==null?'Both halved':'Selected access',orange,'7 4'),
        reference(0,50,40,50,'Sense threshold'),{points:[[20,0],[20,top]],color:muted,dash:'3 4',name:'Deadline'}],
      dots:[{x:senseTime(v,base),y:50,color:blue,r:7},{x:senseTime(v,h),y:50,color:orange,r:5}]});
  }
  const memory=a['22'],before=memory.render;
  memory.diagrams.push({draw:()=>discharge(),
    alt:['At the same pull-down to access ratio, halving both conductances doubles the time to a 50 mV bitline differential.',
      'pull-down과 access의 비율이 같아도 두 conductance를 모두 절반으로 줄이면 bitline 전압 차이가 50 mV에 도달하는 시간이 두 배가 됩니다.'],
    caption:['Only the blue curve reaches 50 mV by 20 ps. Both circuits have the same divider voltage at the start of the read.',
      '20 ps까지 50 mV에 도달하는 건 파란 곡선뿐입니다. read 시작 시점에 전압 분배로 구한 저장 node 전압은 두 회로에서 같습니다.']});
  memory.lead=['The pull-down stays at 0.90 mS. Raise the ratio by weakening access. Compare the squares and the time to reach 50 mV on a 20 fF bitline.',
    'pull-down은 0.90 mS로 고정하고 access 쪽을 약하게 해서 비율을 높여 보세요. 정사각형의 크기와 20 fF bitline에서 전압 차이가 50 mV가 되는 시간을 비교합니다.'];
  memory.render=(v,ko)=>{
    const r=before(v,ko),t=senseTime(v.v,seriesG(.9/v.g,.9));
    r.charts.push(discharge(v.v,v.g));
    r.note=(ko?'read 중 low 쪽 전압: ':'Read low node: ')+(1000*v.v/(1+v.g)).toFixed(1)+' mV  ·  50 mV : '+t.toFixed(2)+' ps'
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
      xlabel:'Exploration weight',ylabel:'Search score (ps)  ·  lower goes first',
      series:[{name:'A : 64 − w',color:blue,points:[[0,64],[3,61]]},
        {name:'B : 68 − 5w',color:orange,points:[[0,68],[3,53]],dash:'7 4'}],
      dots:[{x:1,y:63,color:red},{x:2,y:62,color:blue},{x:2,y:58,color:orange}]})});
};
