'use strict';
module.exports=({svg,text,rect,circle,line,path,palette},a)=>{
  const {blue,ink,red,orange,muted,paper,grid}=palette;
  const label=(x,y,s,c=ink,size=18)=>text(x,y,s,size,c,'middle',650);
  const add=(draw,en,ko,cap,kr)=>a['22'].diagrams.push({draw,alt:[en,ko],caption:[cap,kr]});
  function sweep(){
    const row=['Retain','Read','Write'],x=i=>155+84*i;
    let b=text(18,28,'(a)  Which step uses the test voltage?',21,ink,'start',650)
      +text(18,260,'(b)  Supply under test (V)',21,ink,'start',650);
    // The step durations are illustrative. Only one of the three operations
    // in each row uses the voltage in the sweep; other steps use nominal VDD.
    for(const [i,step] of ['Write','Wait','Read'].entries()){
      b+=label(187+i*141,62,step,muted,19);
    }
    for(let j=0;j<3;j++){
      const y=79+48*j,u=126+141*[1,2,0][j],v=u+121,z=329+47*j;
      b+=text(95,y+17,row[j],19,ink,'end',600)
        +rect(u,y,v-u,24,'#fff2e4','none')+line(112,y,u,y,muted,2.5)
        +line(v,y,540,y,muted,2.5)+path('M'+u+' '+y+'v24h121v-24',orange,3.3)
        +text(95,z+6,row[j],19,ink,'end',600);
      for(let i=0;i<5;i++){
        const pass=i>j,first=i===j+1;
        b+=rect(x(i)-39,z-20,78,40,pass?'#edf4fa':'#fcecf0',first?blue:'none',1,2.5)
          +label(x(i),z+6,pass?'Pass':'Fail',pass?blue:red);
      }
    }
    for(let i=0;i<5;i++)b+=label(x(i),295,(.4+i*.1).toFixed(2),muted,19);
    for(const x of [257,398])b+=line(x,67,x,208,grid,1.5,'4 4');
    return svg(466,b+line(18,225,542,225,grid));
  }
  add(sweep,'The voltage dips during the wait, read or write. The first passing voltages are 0.50, 0.60 and 0.70 V, respectively.','대기, 읽기, 쓰기 중 한 단계에서만 전원 전압을 낮춥니다. 각각 0.50, 0.60, 0.70 V에서 처음으로 검사를 통과합니다.',
    'The orange segment uses the supply in (b); the other steps use the normal supply. In this example each outline marks the first pass among the five voltages tested.',
    '(a)에서 주황색으로 표시한 동안에만 (b)의 전압을 걸고 나머지 단계에서는 정상 전압을 씁니다. 이 예시에서 테두리로 표시한 칸은 다섯 전압 중 해당 검사를 통과한 최저 전압입니다.');
  function logs(){
    const x=i=>151+61*i;
    const mismatch=(u,y)=>circle(u,y,11,'#fcecf0',red,2)
      +path('M'+(u-5)+' '+(y-5)+'l10 10m-10 0l10 -10',red,2.3);
    const match=(u,y)=>circle(u,y,11,'#edf4fa',blue,2)
      +path('M'+(u-6)+' '+y+'l4 4 8 -9',blue,2.6);
    let b=text(18,29,'Readback at the same address',21,ink,'start',650)
      +text(18,68,'Check',18,muted,'start',600);
    for(let i=0;i<7;i++)b+=label(x(i),68,i+1,muted);
    const cases=[
      {name:'Repeated',first:0,last:6},
      {name:'After stress',first:4,last:6,event:3.5,tag:'Stress'},
      {name:'One error',first:2,last:2,event:2.5,tag:'Rewrite'}
    ];
    for(const [j,{name,first,last,event,tag}] of cases.entries()){
      const y=109+88*j;
      b+=text(18,y+6,name,18,ink,'start',600)+line(x(0),y,x(6),y,grid,2.5);
      if(first!==last)b+=line(x(first),y,x(last),y,red,2.5);
      for(let i=0;i<=6;i++)b+=i>=first&&i<=last?mismatch(x(i),y):match(x(i),y);
      if(event)b+=line(x(event),y-27,x(event),y+24,orange,2,'4 3')
        +path('M'+(x(event)-5)+' '+(y-28)+'h10l-5 8Z',orange,1,orange)
        +label(x(event),y-38,tag,orange,18);
    }
    return svg(379,b+line(18,323,542,323,grid)
      +match(122,352)+text(144,359,'Correct',19,blue,'start',600)
      +mismatch(305,352)+text(327,359,'Mismatch',19,red,'start',600));
  }
  add(logs,'Example readback records distinguish recurrent mismatch, mismatch after stress, and a value corrected by rewriting.',
    '같은 주소에서 계속 틀리는 경우, stress 이후부터 틀리는 경우, 다시 쓰면 원래 값으로 돌아오는 경우입니다.',
    'Three hypothetical histories. Each row follows one address. Time order and repeatability guide a follow-up test; the pattern alone cannot identify the cause.',
    '한 줄이 주소 하나의 가상 검사 기록입니다. 오류가 생긴 순서와 반복 여부를 보면 다음에 무엇을 검사할지 정할 수 있지만, 이 기록만으로 원인을 단정할 수는 없습니다.');
};
