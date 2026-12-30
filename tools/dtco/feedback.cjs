'use strict';
// A prescribed drain ramp isolates coupling. It is not a simulated receiver.
module.exports=({plot,curve,palette},models)=>{
  const {blue,orange,violet,muted}=palette;
  models['04b']={
    diagrams:[],
    title:['Can the drain change which driver wins?', 'Drain 전압이 언제부터 오르느냐에 따라 결과가 바뀔까요?'],
    lead:['Start both discharges at 0 ps. Shift only the drain ramp. The lower plot magnifies the difference in crossing times.',
      '두 회로 모두 0 ps부터 방전합니다. Drain 전압이 오르기 시작하는 시각만 바꿔 보세요. 아래 그래프는 두 출력이 0.4 V에 도달하는 시간 차이를 확대해 보여 줍니다.'],
    controls:[['onset','Drain starts','Drain 상승 시작',0,14,.5,5,'ps']],
    render({onset:d},ko){
      // Charge in fC, time in ps. Both crossings precede the end of the ramp.
      const drain=t=>.04*Math.min(20,Math.max(0,t-d));
      const cross=(q,i,s)=>q<=i*s?q/i:(q-.02*s)/(i-.02);
      const a=s=>cross(1.1,.1,s), b=s=>cross(1.22,.11,s);
      const gap=s=>1000*(b(s)-a(s));
      const v=(t,i,c)=>.8-(t*i-.5*drain(t))/c;
      const delta=Math.abs(gap(d))<1e-8?0:gap(d);
      return {charts:[
        plot({x:[0,20],y:[0,.8],xlabel:'Time (ps)',ylabel:'Voltage (V)',height:385,
          series:[
            {color:muted,dash:'4 5',width:2,points:[[0,.4],[20,.4]]},
            {name:'Output A',color:blue,width:5,points:curve(0,20,t=>v(t,.1,2.75),80)},
            {name:'Output B',color:orange,dash:'7 5',points:curve(0,20,t=>v(t,.11,3.05),80)},
            {name:'Drain',color:violet,points:curve(0,20,drain,80)}],
          dots:[{x:d,y:0,color:violet}]}),
        plot({x:[0,14],y:[-220,120],xticks:[0,3,7,11,14],yticks:[-200,-100,0,100],
          xlabel:'Drain ramp start (ps)',ylabel:'Crossing time B − A (fs)',
          series:[{color:muted,dash:'4 5',points:[[7,-220],[7,120]]},
            {color:orange,name:'B earlier',points:curve(0,7,gap,70)},
            {color:blue,name:'A earlier',points:curve(7,14,gap,70)}],
          dots:[{x:d,y:delta,color:delta<0?orange:delta>0?blue:muted,r:8}]})],
        readout:'A: '+a(d).toFixed(3)+' ps · B: '+b(d).toFixed(3)+' ps · B − A: '+delta.toFixed(1)+' fs',
        note:delta===0?(ko?'두 출력이 모두 12 ps에 0.4 V가 됩니다. 그때까지 drain 전압은 0.2 V 올랐습니다.':'Both reach 0.4 V at 12 ps. The drain has risen by 0.2 V at that instant.')
          :delta<0?(ko?'B가 먼저 도달합니다. Drain 전압이 일찍 오를수록 두 소자가 각각 빼내야 할 전하량이 늘어 전류가 큰 B가 유리합니다.':'B arrives first. An earlier drain rise adds more charge to remove before the crossing, favoring the stronger driver.')
          :d>=b(d)?(ko?'A가 먼저 도달합니다. Drain 전압이 오르기 전에 이미 두 출력 모두 0.4 V에 도달했습니다.':'A arrives first. Both outputs reach 0.4 V before the drain starts to rise.')
          :(ko?'A가 먼저 도달합니다. Drain 전압이 늦게 올라서 A의 작은 출력 capacitance가 더 유리합니다.':'A arrives first. The drain starts too late to outweigh A’s smaller output capacitance.')};
    }
  };
};
