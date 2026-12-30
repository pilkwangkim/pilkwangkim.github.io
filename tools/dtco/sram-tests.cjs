'use strict';
module.exports=({svg,text,rect,circle,line,path,palette},a)=>{
  const {blue,ink,red,orange,muted,paper,grid}=palette;
  const label=(x,y,s,c=ink,size=18)=>text(x,y,s,size,c,'middle',650);
  const add=(draw,en,ko,cap,kr)=>a['22'].diagrams.push({draw,alt:[en,ko],caption:[cap,kr]});
  function sweep(){
    let b=label(304,28,'Supply under test (V)');
    const x=k=>160+83*k;
    [.4,.5,.6,.7,.8].forEach((v,i)=>{b+=label(x(i),65,v.toFixed(2),muted);});
    ['Retain','Read','Write'].forEach((name,j)=>{
      const y=103+58*j;
      b+=text(102,y+6,name,18,ink,'end',650);
      for(let i=0;i<5;i++){
        const pass=i>j;
        b+=rect(x(i)-38,y-24,76,48,pass?'#dfedfa':'#fce8ec',i===j+1?blue:paper,5,2.4)
          +label(x(i),y+6,pass?'Pass':'Fail',pass?blue:red);
      }
    });
    return svg(302,b+rect(59,267,28,20,'#dfedfa',blue,4,2)+text(100,284,'First passing point in each row',18,blue,'start',600));
  }
  add(sweep,'Three tests at five supply voltages with different lowest passing settings.','전원 전압 다섯 가지에서 값 유지, 읽기, 쓰기 검사를 각각 통과하는 조건입니다.',
    'Illustrative results, not device data. For retention the voltage applies only during the wait. For read and write it applies during that operation.',
    '가상의 시험 결과입니다. 첫 줄의 전압은 대기할 때만 걸고, 나머지 두 줄에서는 각각 읽거나 쓸 때 해당 전압을 겁니다.');
  function logs(){
    let b=label(340,28,'Repeated checks of the same address');
    const x=i=>163+59*i,y=i=>94+65*i;
    for(let i=0;i<7;i++)b+=label(x(i),60,i+1,muted,17);
    ['Recurrent','After stress','One upset'].forEach((tag,j)=>{
      const row=y(j);
      b+=text(124,row+6,tag,18,ink,'end',640)+line(x(0),row,x(6),row,grid,2);
      for(let i=0;i<7;i++){
        const fail=j===0||(j===1?i>3:i===2),u=x(i);
        b+=fail?rect(u-11,row-11,22,22,'#fbe5ec',red,3,2)+path('M'+(u-6)+' '+(row-6)+'l12 12m-12 0l12 -12',red,2.5):circle(u,row,9,blue,paper,1);
      }
    });
    return svg(332,b+line(x(3.5),132,x(3.5),182,orange,2,'5 3')+label(x(3.5),126,'Stress',orange,16)
      +line(x(2.5),198,x(2.5),249,orange,2,'5 3')+label(x(2.5),269,'Rewrite',orange,16)
      +circle(147,303,8,blue)+text(166,309,'Correct',18,blue,'start')+rect(298,294,18,18,'#fbe5ec',red,3)+text(326,309,'Mismatch',18,red,'start'));
  }
  add(logs,'Example readback records distinguish recurrent mismatch, mismatch after stress, and a value corrected by rewriting.',
    '같은 주소에서 계속 틀리는 경우, stress 이후부터 틀리는 경우, 다시 쓰면 원래 값으로 돌아오는 경우입니다.',
    'Three hypothetical histories. Each row follows one address. Time order and repeatability guide a follow-up test; the pattern alone cannot identify the cause.',
    '한 줄이 주소 하나의 가상 검사 기록입니다. 오류가 생긴 순서와 반복 여부를 보면 다음에 무엇을 검사할지 정할 수 있지만, 이 기록만으로 원인을 단정할 수는 없습니다.');
};
