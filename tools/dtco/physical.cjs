'use strict';
module.exports=({svg,plot,difference,line,arrow,rect,circle,path,text,curve,poly,palette})=>{
 const {blue,orange,red,violet,ink,muted,grid,paper}=palette;
 const pale='#ebf2fa',peach='#ffead3',rose='#fbe5ec',sand='#efe7f9';
 const times=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('');
 const title=(x,y,t,c=ink)=>text(x,y,t,20,c,'middle',700);
 const left=(x,y,t,c=ink,s=18)=>text(x,y,t,s,c,'start',600);
 const right=(x,y,t,c=ink,s=18)=>text(x,y,t,s,c,'end',600);
 const dot=(x,y,c=ink)=>circle(x,y,4,c);
 const key=(x,y,c,t)=>rect(x,y-13,13,13,c,'none',2)+left(x+19,y,t,c,17);
 const brace=(a,b,y,c)=>line(a,y,b,y,c,1.8)+line(a,y-5,a,y+5,c)+line(b,y-5,b,y+5,c);
 const block=(x,y,w,h,t,c=blue,b=pale)=>rect(x,y,w,h,b,c,4,2)+text(x+w/2,y+h/2+6,t,18,c,'middle',650);
 const pin=[[[.32,1.075,.65,1.315,'A',blue]],[[.94,1.075,1.275,1.325,'A',blue],[.095,1.055,.43,1.325,'B',violet]]];
 const yPins=[[[.72,.255,1.05,.885],[.72,1.485,1.05,2.465],[.82,.885,1.05,1.485]],[[.535,1.485,.865,2.465],[.6,.255,1.295,.885],[.60,.885,.77,1.485]]];
 function cell(x,i){
  const s=108,y=359,w=1.38*s;
  const fill=(l,b,r,t,c)=>rect(x+s*l,y-s*t,(r-l)*s,(t-b)*s,c,'none');
  let b=title(x+w/2,29,i?'NAND2':'INV')+text(x+w/2,52,'1.38 × 2.72 µm',17,muted);
  b+=rect(x,y-s*2.72,w,s*2.72,'#f5f8fa',muted);
  for(const [l,m,r,t] of yPins[i]) b+=fill(l,m,r,t,orange);
  b+=text(x+s*(i?.70:.885),y-s*1.94,'Y',18,paper,'middle',700);
  for(const [l,m,r,t,k,c] of pin[i]) b+=fill(l,m,r,t,c)+text(x+s*(l+r)/2,y-s*(m+t)/2+6,k,18,paper,'middle',700);
  return b+fill(0,2.48,1.38,2.72,muted)+fill(0,0,1.38,.24,muted)+text(x+w/2,y-2.6*s+6,'VPWR',16,paper)+text(x+w/2,y-7,'VGND',16,paper);
 }
 function inverter(){
  let b='';
  for(const [y,p,tag] of [[35,108,'VDD'],[311,238,'VSS']]){
   b+=rect(110,p-26,330,52,p===108?peach:pale,muted)+right(95,p+6,p===108?'p-active':'n-active',muted);
   b+=rect(110,y-11,330,22,muted,'none')+right(95,y+6,tag);
   b+=line(155,y,155,p,muted,11)+rect(147,p-8,16,16,paper,ink);
  }
  return svg(379,b+rect(247,65,29,216,'#9bb8dd',blue)
    +poly([[390,108],[390,238]],orange,11)+line(390,173,461,173,orange,11)+left(477,180,'Y',orange,21)
    +line(87,173,262,173,blue,11)+right(72,180,'A',blue,21)
    +[[390,108],[390,238],[262,173]].map(([x,y])=>rect(x-8,y-8,16,16,paper,ink)).join('')
    +rect(100,345,15,15,paper,ink)+left(125,359,'Contact')+rect(305,345,18,15,'#9bb8dd',blue)+left(332,359,'Gate'));
 }
 function landing(x,a){
  let b='',list=[];
  for(const [i,dy] of [[0,123],[1,268]]){
   const X=t=>87+315*t,Y=t=>dy-(t-1.2)*315;
   b+=right(72,dy+6,i?'NAND':'INV')+rect(87,dy-58,1.38*315,116,'#f6f8fa',grid);
   for(const [l,m,r,t,k,c] of pin[i]){
    b+=rect(X(l),Y(t),315*(r-l),315*(t-m),c,'none')+title(X((l+r)/2),dy-69,k,c);
    if(x-a/2>=l-1e-9&&x+a/2<=r+1e-9&&1.2-a/2>=m&&1.2+a/2<=t) list.push((i?'NAND.':'INV.')+k);
   }
   const w=315*a;
   b+=line(X(x),dy-58,X(x),dy+58,ink,1.8,'4 5')+rect(X(x)-w/2,dy-w/2,w,w,paper,ink,0,2.7);
  }
  return {chart:svg(394,b+times(6,j=>text(87+315*j/4,349,j/4,17,muted))+text(304,380,'x (µm)')),list};
 }
 function floorGrid(x,y,t,n,cpp,s,shade=false){
   const h=t*24*s,w=n*cpp*s;
   return rect(x,y,w,h,peach,orange,0,2)+(shade?rect(x+w-cpp*s,y,cpp*s,h,sand,violet):'')
    +times(n,j=>line(x+(j+.5)*cpp*s,y+3,x+(j+.5)*cpp*s,y+h-3,j===4&&shade?violet:orange,4))
    +times(t,j=>line(x+2,y+(j+.5)*24*s,x+w-2,y+(j+.5)*24*s,blue,2.3,'5 4'));
 }
 function budgets(){
   return svg(289,title(130,31,'6 tracks × 4 CPP')+title(409,31,'5 tracks × 5 CPP')
    +floorGrid(34,66,6,4,48,1)+floorGrid(289,90,5,5,48,1,true)
    +text(130,236,'192 × 144 nm')+text(409,236,'240 × 120 nm')
    +key(62,273,blue,'Track')+key(201,273,orange,'Column')+key(346,273,violet,'Extra pitch'));
 }
 function arch(){
  const row=(x,y,w,c)=>rect(x,y,w,12,c,'none',4);
  const sheets=(x,y,c,w=57)=>times(3,i=>row(x,y+i*25,w,c));
  const jacket=(x,y,c)=>rect(x-9,y-9,75,80,'#ced8e2',muted,6)+sheets(x,y,c);
  return svg(430,title(140,32,'FinFET')+title(418,32,'Nanosheet')+line(280,16,280,366,grid)+line(20,171,541,171,grid)
    +rect(46,66,188,80,'#ced8e2',muted,4)+rect(62,79,24,67,blue,'none')+rect(97,79,24,67,blue,'none')
    +rect(159,79,24,67,orange,'none')+rect(194,79,24,67,orange,'none')+line(25,146,255,146,muted,3)
    +jacket(333,72,blue)+jacket(448,72,orange)
    +title(140,204,'Inner-wall forksheet')+title(418,204,'CFET')
    +rect(53,248,174,80,'#ced8e2',muted,6)+sheets(66,257,blue,68)+sheets(146,257,orange,68)+rect(134,236,12,104,violet,'none')
    +[blue,orange].map((c,i)=>rect(348,217+79*i,140,70,'#ced8e2',muted,5)+times(3,j=>row(359,225+79*i+j*21,118,c))).join('')
    +key(26,406,blue,'n type')+key(150,406,orange,'p type')+key(281,406,muted,'Gate')+key(393,406,violet,'Insulator'));
 }
 function wire(){
   let b=left(22,30,'A uniform wire split into four equal sections')+left(10,99,'Step',ink,17)+arrow(54,93,78,93);
   for(const [i,x] of [78,170,257,344,431].entries()){
    b+=rect(x,84,51,18,i?peach:pale,i?orange:blue)+line(x+51,93,x+(i===0?92:87),93)+text(x+25,69,i?'rL/4':'Rᴅ',18,i?orange:blue);
   }
   b+=line(518,93,538,93);
   for(const node of [239,326,413,500,538]){
    const l=node===538;
    const y=l?218:156;
    b+=line(node,93,node,y-24,muted)+dot(node,93)+line(node-13,y-24,node+13,y-24,muted,3)+line(node-13,y-16,node+13,y-16,muted,3)+line(node,y-16,node,y)+line(node-10,y,node+10,y)+line(node-6,y+4,node+6,y+4)+line(node-2,y+8,node+2,y+8)+text(node,y+30,l?'Cʟ':'cL/4',18,l?red:muted);
   }
   return svg(292,b+brace(170,517,269,orange)+text(340,250,'L',19,orange)+text(77,161,'Driver',18,blue));
 }
 function neighbors(){
  let b='';
  for(const [i,name] of ['Together','B quiet','Opposite'].entries()){
   const x=95+172*i;
   b+=title(x,31,name)+line(x-72,168,x+72,168,grid)+line(x-72,66,x+72,66,grid)
    +poly([[x-72,168],[x-43,168],[x+43,66],[x+72,66]],blue,4)
    +poly([[x-72,i===2?66:168],[x-43,i===2?66:168],[x+43,i===1?168:i===2?168:66],[x+72,i===1?168:i===2?168:66]],red,3,'6 5')
    +title(x,209,['0','1 × Cc','2 × Cc'][i],orange);
  }
  return svg(265,b+line(115,242,151,242,blue,4)+left(163,248,'A',blue)+line(291,242,327,242,red,3,'6 5')+left(339,248,'B',red));
 }
 // ngspice 47. Rows: 20–80 input slew in ps. Columns: load in fF.
 const slews=[3,6,9,12,18,24,36], loads=[1,2,3,5,7,10,14];
 const dtab=[[3.95149,6.54225,9.13435,14.3195,19.5049,27.2833,37.6547],[5.3143,7.90302,10.4932,15.6766,20.8613,28.6391,39.01],[6.59093,9.26707,11.8545,17.0354,22.2189,29.9957,40.366],[7.66271,10.6286,13.2181,18.3958,23.5777,31.3532,41.7226],[9.41774,13.1819,15.9429,21.1207,26.2986,34.0708,44.4378],[10.8491,15.3255,18.5733,23.8501,29.0236,36.7916,47.1554],[13.1632,18.8355,22.9882,29.2584,34.4811,42.2415,52.5972]];
 const stab=[[3.74922,7.48946,11.2341,18.7235,26.2129,37.447,52.4258],[4.08452,7.49852,11.2341,18.7235,26.2129,37.447,52.4258],[4.68454,7.72967,11.2475,18.7235,26.2129,37.447,52.4258],[5.39268,8.16859,11.4353,18.7235,26.2129,37.447,52.4258],[6.75832,9.36887,12.2528,18.8949,26.2129,37.447,52.4258],[7.91714,10.7852,13.4038,19.5108,26.3753,37.447,52.4258],[9.85839,13.5163,16.1776,21.5259,27.6448,37.7897,52.4258]];
 const waveform=[0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.799709,0.79717,0.789789,0.774659,0.749114,0.710674,0.656766,0.594374,0.532176,0.47071,0.411373,0.355446,0.303898,0.25735,0.216081,0.18008,0.149113,0.122794,0.100654,0.0821871,0.0668931,0.0543012,0.0439839,0.0355639,0.0287142,0.0231566,0.018657,0.0150202,0.0120848,0.0097182,0.00781192,0.00627753,0.00504321,0.00405073,0.00325302];
 const bracket=(a,u)=>Math.min(5,a.filter(v=>v<=u).length-1);
 const corners=(s,c)=>{
  const i=bracket(slews,s),j=bracket(loads,c),u=(s-slews[i])/(slews[i+1]-slews[i]),v=(c-loads[j])/(loads[j+1]-loads[j]);
  return [[i,j,(1-u)*(1-v)],[i,j+1,(1-u)*v],[i+1,j,u*(1-v)],[i+1,j+1,u*v]];
 };
 const lut=(a,s,c)=>corners(s,c).reduce((sum,[i,j,w])=>sum+w*a[i][j],0);
 function weights(s,c){
  let body=title(280,28,'Input: '+s+' ps   ·   Load: '+c+' fF');
  for(const [x,label] of [[46,'ps'],[111,'fF'],[213,'Delay (ps)'],[398,'Weight']]) body+=text(x,62,label,18,muted);
  corners(s,c).forEach(([i,j,w],n)=>{
    const y=74+n*39,bar=n<2?blue:orange;
    body+=text(46,y+22,slews[i],18,bar)+text(111,y+22,loads[j])
      +text(213,y+22,dtab[i][j].toFixed(4))+rect(295,y,163,28,'#edf2f6','none',2)
      +rect(295,y,163*w,28,bar,'none',2)+right(547,y+21,+(w*100).toFixed(1)+'%',bar,17);
  });
  return svg(238,body);
 }
 function scope(){
  const x=t=>60+5.65*(t-44),y=v=>267-240*v;
  let b=left(14,31,'V (V)')+line(60,53,60,267,ink)+line(60,267,525,267,ink);
  for(const v of [0,.16,.4,.64,.8]) b+=right(50,y(v)+5,v,muted,17)+line(60,y(v),524,y(v),grid,1);
  for(const t of [50,60,70,80,90,100,110,120]) b+=text(x(t),291,t,17,muted);
  b+=poly([[44,0],[50,0],[70,.8],[126,.8]].map(([t,v])=>[x(t),y(v)]),blue,3.8)
   +poly(waveform.map((v,i)=>[x(44+2*i),y(v)]),orange,3.8)
   +line(x(60),y(.4),x(78.3958),y(.4),red,2.5)
   +dot(x(60),y(.4),red)+dot(x(78.3958),y(.4),red)+text(x(69.2),y(.4)+30,'18.396 ps',17,red,'middle',650)
   +key(230,34,blue,'A')+key(325,34,orange,'Y')+text(290,320,'Time (ps)');
  return svg(336,b);
 }
 function heat(){
  let b=title(323,32,'Output load (fF)')+left(11,65,'Slew',muted)+left(11,86,'(ps)',muted);
  for(let j=0;j<7;j++) b+=text(123+j*65,69,loads[j],18,muted);
  for(let i=0;i<7;i++){
   const y=84+i*39;
   b+=right(72,y+26,slews[i],muted);
   for(let j=0;j<7;j++){
    const d=dtab[i][j],q=d/53,x=91+j*65;
    const rgb=[241-215*q,249-170*q,252-122*q].map(Math.round);
    // Choose black or white by the actual sRGB background, not the entry's delay.
    const [r,g,b0]=rgb.map(v=>v/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4);
    const luminance=.2126*r+.7152*g+.0722*b0;
    const fg=(luminance+.05)/.05>=1.05/(luminance+.05)?'#000':paper;
    b+=rect(x,y,63,37,'rgb('+rgb.join(',')+')','none')+text(x+31.5,y+25,d.toFixed(1),19,fg,'middle',600);
   }
  }
  return svg(402,b+rect(91+195-1,84+117-1,130,78,'none',violet,1,3)+text(312,387,'Falling delay (ps)',18,ink));
 }
 function ff(x,y,t){
   return rect(x,y,89,79,pale,blue,5,2)+left(x+10,y+31,'D',blue)+right(x+79,y+31,'Q',blue)
    +poly([[x,y+49],[x+12,y+58],[x,y+67]],blue,2)+text(x+45,y-15,t,18,blue,'middle',650);
 }
 function registers(){
   return svg(277,ff(43,74,'Launch')+ff(427,74,'Capture')
    +arrow(132,99,215,99)+block(215,72,122,54,'Logic',orange,peach)+arrow(337,99,427,99)
    +poly([[18,132],[18,221],[404,221],[404,132]],muted,2.5)+arrow(18,132,43,132,muted)+arrow(404,132,427,132,muted)
    +dot(18,221,muted)+left(35,195,'0 ps',muted)+left(420,195,'+20 ps',muted)+left(24,255,'Clock',muted)
    +brace(133,413,39,orange)+text(273,26,'Data path',18,orange));
 }
 function timeline(t,s){
  const x=a=>90+1.07*a;
  const a=s+25,b=t+s-45;
  let body=title(280,30,'Arrival at D (ps)');
  body+=rect(x(0),88,x(a)-x(0),132,rose,'none')+rect(x(a),88,x(b)-x(a),132,'#cfe6fa','none')+rect(x(b),88,x(420)-x(b),132,rose,'none');
  body+=line(x(a),75,x(a),221,red,2,'4 4')+line(x(b),75,x(b),221,red,2,'4 4')+text(x(a),64,a,18,red)+text(x(b),64,b,18,red);
  for(const [label,y,v,c] of [['Early',124,40,blue],['Late',188,295,orange]]){
   // Keep fixed arrival times outside the band: its limits move as the clock changes.
   body+=right(76,y-5,label,c)+right(76,y+18,v+' ps',c,17)
     +line(x(0),y,x(v),y,c,5)+circle(x(v),y,7,c,paper,1.8);
  }
  body+=times(5,i=>text(x(100*i),247,100*i,17,muted))+key(78,286,red,'Outside limit')+key(310,286,blue,'Allowed window');
  return svg(306,body);
 }
 function feasibility(t,s){
  const X=v=>72+11*v,Y=v=>300-1.6*(v-250);
  let b=left(12,31,'Period (ps)');
  b+=rect(X(0),Y(400),440,240,rose,'none');
  b+=path('M72 60 H237 V180 L72 156 Z','#cfe6fa',0,'#cfe6fa');
  for(const v of [250,300,350,400]) b+=line(X(0),Y(v),X(40),Y(v),grid,1.3)+right(62,Y(v)+5,v,muted,17);
  for(const v of [0,10,15,20,30,40]) b+=text(X(v),325,v,17,muted);
  b+=line(X(0),Y(340),X(40),Y(300),blue,3)+line(X(15),Y(400),X(15),Y(250),violet,3);
  b+=line(X(0),Y(t),X(40),Y(t),muted,1.4,'5 5')+line(X(s),Y(250),X(s),Y(400),muted,1.4,'5 5')+circle(X(s),Y(t),8,ink,paper,2);
  return svg(414,b+text(290,358,'Clock skew (ps)',19)+rect(14,378,18,18,'#cfe6fa',blue)+left(40,394,'Both pass',blue)+key(171,394,blue,'Setup limit')+key(366,394,violet,'Hold limit'));
 }
 function logic(){
   return svg(316,left(22,34,'1    Mapped netlist',ink)+left(32,85,'a',ink)+left(32,112,'b',ink)
    +line(50,79,90,79)+line(50,106,90,106)+block(90,65,83,56,'NAND')+arrow(173,93,236,93)
    +block(236,65,67,56,'INV')+arrow(303,93,379,93)+block(379,65,83,56,'DFF',orange,peach)+arrow(462,93,508,93)+left(519,99,'q')
    +right(386,143,'clk',orange)+poly([[394,138],[420,138],[420,121]],orange,2)
    +line(20,155,540,155,grid)+left(22,189,'2    Placed and routed',ink)
    +rect(27,206,506,92,'#f6f9fa',grid)
    +block(43,228,105,48,'NAND')+block(244,228,66,48,'INV')+block(430,228,80,48,'DFF',orange,peach)
    +poly([[148,252],[168,252],[168,219],[224,219],[224,252],[244,252]],violet,4)
    +poly([[310,252],[332,252],[332,286],[410,286],[410,252],[430,252]],violet,4));
 }
 function tree(){
  let b=left(19,29,'Clock distribution',blue)+left(294,29,'Signal routes',orange);
  b+=line(278,10,278,292,grid)+block(94,56,88,38,'Clock')+line(138,94,138,122,blue)+line(70,122,206,122,blue);
  for(const x of [70,206]){
   b+=line(x,122,x,155,blue)+block(x-37,155,74,37,'BUF');
   for(const p of [x-31,x+31]) b+=poly([[x,192],[x,215],[p,215],[p,244]],blue,2)+block(p-25,244,50,37,'FF',orange,peach);
  }
  for(let i=0;i<6;i++)b+=line(302,62+41*i,539,62+41*i,grid)+line(319+41*i,47,319+41*i,286,grid);
  b+=rect(367,80,102,113,pale,muted,4)+text(418,143,'Macro',18,muted);
  for(const [i,c] of [orange,violet].entries()) b+=poly([[319,103+41*i],[360-41*i,103+41*i],[360-41*i,226+41*i],[483+41*i,226+41*i],[483+41*i,62+41*i]],c,4)
    +circle(319,103+41*i,6,c)+circle(483+41*i,62+41*i,6,c);
  return svg(302,b);
 }
 function cut(savings,u,n){
  const side=Math.sqrt(960*(100-savings)/u),capacity=Math.floor(side/2)-2;
  const h=7*side,x=218-h/2,y=214-h/2;
  let b=rect(x,y,h,h,'#f5f9fa',muted)+brace(x,x+h,y-11,muted)+text(218,y-22,side.toFixed(2)+' µm',18);
  b+=line(218,y,218,y+h,ink,3,'5 5');
  for(let i=0;i<capacity+2;i++){
   const yy=y+7+14*i,color=i<2?violet:(i-2<n?orange:grid);
   b+=line(x+9,yy,x+h-9,yy,color,i<2?5:3);
   if(i>=2&&i-2<n) b+=dot(x+9,yy,color)+dot(x+h-9,yy,color);
  }
  b+=title(472,66,'Nets')+times(n,j=>rect(445,91+j*14,54,8,j<capacity?orange:red,'none',1));
  return {capacity,side,chart:svg(459,b+key(33,441,violet,'Reserved')+key(209,441,orange,'Crossing')+key(393,441,red,'Blocked'))};
 }
 function routes(m=0){
   let b=left(18,36,'A',blue,21)+left(18,231,'B',orange,21);
   b+=block(52,53,92,52,'Driver')+arrow(144,79,196,79,blue)+block(196,53,87,52,'U')+poly([[283,79],[337,79],[337,121]],blue,2.8)+arrow(337,121,385,121,blue);
   b+=block(52,169,92,52,'Logic',orange,peach);
   if(m) b+=arrow(144,195,196,195,orange)+block(196,169,87,52,'BUF',orange,peach);
   b+=poly([[m?283:144,195],[337,195],[337,157]],orange,2.8)+arrow(337,157,385,157,orange);
   return svg(268,b+block(385,99,87,80,'Merge',muted,'#f3f6f8')+arrow(472,139,514,139)+left(524,145,'D')
    +text(176,30,'Late: 295 ps',18,blue)+text(176,251,m?'Early: 48 ps':'Early: 40 ps',18,orange));
 }
 const units=(v,n=1)=>Number(v.toFixed(n));
 return {
 '11':{
  diagrams:[
   {draw:()=>svg(382,cell(62,0)+cell(349,1)),alt:['Inverter and NAND2 outlines with distinct A, B and Y pins','같은 크기의 inverter와 NAND2에서 A, B, Y pin의 위치와 모양을 비교한 그림'],
    caption:['SKY130 HD inv_1 and nand2_1 at the same scale. Signal pins are on li1. Only the parts of the met1 supply rails inside the cell boundaries are shown.','SKY130 HD의 inv_1과 nand2_1을 같은 축척으로 그렸습니다. Signal pin은 li1에 있습니다. met1의 supply rail은 cell 경계 안쪽만 표시했습니다.']},
   {draw:inverter,alt:['One gate crosses p and n active strips. The two drain contacts meet at Y.','하나의 gate가 두 active 영역을 가로지르고 양쪽 drain이 Y에 연결된 모습'],
    caption:['Planar inverter, top view. White squares connect wiring to a gate or diffusion. The source contacts go to different supply rails; the drains share Y. Body contacts and wells are omitted.','Planar inverter를 위에서 본 모습입니다. 흰 사각형은 배선이 gate나 diffusion과 만나는 contact입니다. 두 source는 서로 다른 rail에 연결되고 drain은 Y에서 만납니다. Well과 body contact은 생략했습니다.']}
  ],
  title:['Can one square land on both cells?','두 cell에서 같은 위치에 사각형이 들어갈까요?'],
  lead:['Move the square along y = 1.2 µm. It must fit entirely inside a colored input pin.','y = 1.2 µm에서 사각형을 좌우로 옮겨 보세요. 사각형 전체가 색으로 표시한 input pin 안에 들어가야 합니다.'],
  controls:[['x','Center x','중심 x',.1,1.28,.005,.375,'µm'],['a','Square side','한 변의 길이',.04,.18,.01,.08,'µm']],
  render:({x,a},ko)=>{
    const {chart,list}=landing(x,a);
    return {charts:[chart],readout:list.length?list.join(' · '):ko?'조건에 맞는 pin이 없습니다.':'No fit',
      note:ko?'같은 좌표라도 cell이 바뀌면 연결되는 input이 달라질 수 있습니다.':'The same coordinates can reach a different input when the cell changes.'};
  }
 },
 '12':{
  diagrams:[
   {draw:budgets,alt:['6 tracks by 4 columns and 5 tracks by 5 columns at equal pitches','같은 pitch에서 6 track과 4열을 쓴 cell, 5 track과 5열을 쓴 cell'],
    caption:['The dashed lines mark horizontal tracks at a 24 nm pitch. The violet column adds one 48 nm pitch to the shorter row.','점선은 24 nm 간격으로 놓인 수평 track입니다. 오른쪽 cell은 높이가 줄어든 대신 보라색 열 하나만큼 폭이 48 nm 늘었습니다.']},
   {draw:arch,alt:['Cross-sections of fins, wrapped sheets, a wall-separated pair and stacked opposite devices','FinFET, nanosheet, inner-wall forksheet, CFET의 channel 단면'],
    caption:['Cross-sections perpendicular to current. Color identifies the channel type. In a CFET the two types share a lateral position, unlike multiple sheets of one transistor. Schematic, not to scale.','전류에 수직인 단면입니다. 색은 channel의 종류를 나타냅니다. 같은 transistor의 sheet를 여러 장 쌓는 것과 달리 CFET은 한 자리에 n형과 p형을 위아래로 배치합니다. 실제 치수 비율과는 다릅니다.']}
  ],
  title:['Spend a track to buy a column?','Track을 하나 줄이고 열을 추가하면?'],
  lead:['Compare to the fixed 6 × 4 footprint. Can five columns beat it at five tracks?','기준은 6 track에 4열인 cell입니다. 5 track에 5열을 쓰면서도 면적을 줄일 수 있을까요?'],
  controls:[['t','Tracks','Track 수',4,7,1,5],['n','Columns','열 수',3,6,1,5],['cpp','Gate pitch','Gate pitch',38,52,1,48,'nm']],
  render:({t,n,cpp},ko)=>{
    const area=t*24*n*cpp,p=100*(area/27648-1);
    const body=floorGrid(280-192*.92/2,51,6,4,48,.92)+floorGrid(280-n*cpp*.92/2,249,t,n,cpp,.92)
     +title(280,31,'Reference  ·  192 × 144 nm')+title(280,228,'Candidate  ·  '+n*cpp+' × '+24*t+' nm');
    return {charts:[svg(421,body)],readout:area+' nm²   ('+(p>0?'+':'')+p.toFixed(2)+'%)',
      note:ko?'두 cell의 축척은 같습니다. 가로와 세로 길이가 각각 얼마나 달라지는지 비교해 보세요.':'The scale is fixed. Compare the change in width with the change in height.'};
  }
 },
 '13':{
  diagrams:[
   {draw:wire,alt:['Driver, wire in four RC sections and receiver capacitor','Driver, 네 구간으로 나눈 RC 배선, 마지막 receiver의 capacitance'],
    caption:['A four-section approximation places each slice’s capacitance at its far edge. The driver charges all five capacitors; the final wire resistor supplies only its local slice and the receiver.','배선을 네 구간으로 나누고 각 구간의 끝에 capacitance를 모았습니다. Driver는 capacitor 다섯 개를 모두 충전하지만 마지막 저항을 지나는 전류는 마지막 구간과 receiver를 충전하는 데만 쓰입니다.']},
   {draw:neighbors,alt:['Matched, quiet and opposite neighbor transitions','A와 동시에 같은 방향 또는 반대 방향으로 변하거나 일정한 B의 전압'],
    caption:['Voltage versus time. During the common ramp interval, compare the changing voltage difference across the coupling capacitor.','가로축은 시간, 세로축은 전압입니다. A가 변하는 동안 coupling capacitor 양단의 전압 차이가 어떻게 변하는지 비교해 보세요.']}
  ],
  title:['Which 20% cut matters more?','어느 저항을 20% 줄이는 편이 더 유리할까요?'],
  lead:['The bars show each contribution to the Elmore moment in ps and as a percentage. The bottom scale magnifies small differences near zero. Which resistance matters more as the wire gets longer?','위 막대는 driver와 배선이 Elmore moment에 각각 몇 ps씩 기여하는지, 아래 막대는 각각의 비중을 보여 줍니다. 맨 아래 눈금은 차이가 작은 구간을 확대했습니다. 배선이 길어지면 어느 쪽의 저항을 줄이는 게 더 유리할까요?'],
  controls:[['L','Wire length','배선 길이',20,600,5,100,'µm'],['d','Driver R','Driver 저항',200,600,20,400,'Ω'],['r','Wire R per length','단위 길이당 저항',1,4,.1,2,'Ω/µm']],
  render:({L,d,r},ko)=>{
    const driver=l=>d*(5+.2*l)/1000,wire=l=>r*l*(5+.1*l)/1000;
    const a=driver(L),b=wire(L),gap=.2*(b-a);
    // Positive root of 0.1r L² + (5r − 0.2d) L − 5d = 0, in µm.
    const k=.2*d-5*r,cross=(k+Math.sqrt(k*k+2*r*d))/(.2*r);
    // The same two terms on fixed 0–240 ps and 0–100% scales. On short
    // wires a nonzero term can be less than one pixel on the first scale.
    const segment=(y,scale)=>rect(20,y,520,23,'#edf2f6','none')
      +rect(20,y,a*scale,23,blue,'none')+rect(20+a*scale,y,b*scale,23,orange,'none');
    const body=left(18,30,'Moment at '+L+' µm',ink,21)+right(540,30,units(a+b,2)+' ps',ink,21)
     +segment(48,520/240)+left(20,95,'0 ps',muted)+right(540,95,'240 ps',muted)
     +segment(111,520/(a+b))+left(20,158,'0%',muted)+right(540,158,'100%',muted)
     +key(20,194,blue,'Driver: '+a.toFixed(2)+' ps')+key(301,194,orange,'Wire: '+b.toFixed(2)+' ps');
    const chart=plot({x:[0,600],y:[0,32],xlabel:'Length (µm)',ylabel:'Time saved (ps)',
     series:[{name:'Driver −20%',color:blue,points:curve(0,600,x=>.2*driver(x))},{name:'Wire −20%',color:orange,dash:'8 4',points:curve(0,600,x=>.2*wire(x))},{points:[[L,0],[L,32]],color:muted,width:1.5,dash:'4 4'}],
     dots:[{x:L,y:.2*a,color:blue},{x:L,y:.2*b,color:orange,ring:true,r:9}]});
    const compare=difference({label:'Time saved: wire − driver',value:gap,unit:'ps',span:30,gain:1200,digits:4,
      negative:'Driver saves more',positive:'Wire saves more'});
    const verdict=Math.abs(gap)<1e-9?(ko?'어느 저항을 줄여도 효과가 같습니다.':'Both cuts save the same time.'):
      gap>0?(ko?'배선 저항을 줄이는 편이 더 유리합니다.':'Cutting wire resistance saves more time.'):
      (ko?'Driver 저항을 줄이는 편이 더 유리합니다.':'Cutting driver resistance saves more time.');
    return {charts:[svg(212,body),chart,compare],
     readout:(ko?'Elmore moment 감소량':'Reduction in Elmore moment')+'\nDriver: '+units(.2*a,4)+' ps · Wire: '+units(.2*b,4)+' ps',
     note:verdict+(ko?' 두 효과가 같아지는 길이는 약 '+cross.toFixed(2)+' µm입니다.':' The two cuts break even at about '+cross.toFixed(2)+' µm.')+
      (cross>600?(ko?' 그래프에 표시한 600 µm보다 깁니다.':' This is beyond the 600 µm range shown.'):'')};
  }
 },
 '14':{
  diagrams:[
   {draw:scope,alt:['Rising input and falling output at 0.8 V with both crossings at 0.4 V','입력이 0.8 V까지 상승하고 출력이 하강할 때 두 파형이 0.4 V를 지나는 시점'],
    caption:['ngspice 47: 20 ps ramp, 5 fF load. The red segment joins the 0.4 V crossings. The 0.16 V and 0.64 V lines delimit the slew measurement.','ngspice 47에서 20 ps ramp와 5 fF load로 계산한 결과입니다. 빨간 선은 두 파형이 0.4 V를 지나는 시점을 잇습니다. Slew는 0.16 V와 0.64 V 사이에서 측정합니다.']},
   {draw:heat,alt:['Simulated delay increases across a seven-by-seven slew and load grid','입력 slew와 출력 load를 바꿔 가며 구한 7 × 7 delay 표'],
    caption:['Falling delay in ps at each simulated point. The outline marks the four values surrounding the 15 ps, 6 fF query.','각 조건에서 출력이 하강할 때의 delay입니다. 단위는 ps입니다. 테두리 안에 있는 네 값으로 15 ps, 6 fF에서의 delay를 계산합니다.']}
  ],
  title:['Interpolate between simulated points','시뮬레이션 결과를 보간하면?'],
  lead:['Choose a load and input slew. The curves join simulated load columns at the selected slew. The markers give both timing quantities at the query.','Load와 입력 slew를 바꿔 보세요. 선택한 slew에서 각 load에 해당하는 값을 선으로 이었습니다. 두 점은 선택한 조건의 delay와 출력 slew입니다.'],
  controls:[['s','Input slew','입력 slew',3,36,.5,15,'ps'],['c','Output load','출력 load',1,14,.1,6,'fF']],
  render:({s,c},ko)=>{
    const d=lut(dtab,s,c),t=lut(stab,s,c);
    const chart=plot({x:[0,15],y:[0,56],xlabel:'Output load (fF)',ylabel:'Time (ps)',series:[
      {points:loads.map(v=>[v,lut(dtab,s,v)]),color:blue,name:'Delay',dots:true},
      {points:loads.map(v=>[v,lut(stab,s,v)]),color:orange,dash:'7 4',name:'Output slew',dots:true},
      {points:[[c,0],[c,56]],color:muted,width:1.6,dash:'5 4'}],
      dots:[{x:c,y:d,r:6,color:blue},{x:c,y:t,r:10,ring:true,color:orange}]});
    return {charts:[chart,weights(s,c)],readout:'Delay '+(d+1e-10).toFixed(4)+' ps · Slew '+(t+1e-10).toFixed(4)+' ps',
     note:ko?'입력 slew를 바꾸면 곡선이 달라집니다. Load가 크면 입력 slew를 바꿔도 출력 slew가 거의 그대로입니다.':'Vary input slew to change the curves. At large loads the output slew barely depends on the input slew here.'};
  }
 },
 '15':{
  diagrams:[
   {draw:registers,alt:['Two registers share a clock source but have different arrival times','같은 clock이 두 register에 서로 다른 시각에 도착하는 회로'],
    caption:['The same clock edge reaches the launch register at 0 ps and the capture register at 20 ps. Data can leave the first Q only after its clock-to-Q delay.','같은 clock edge가 왼쪽 register에는 0 ps에, 오른쪽 register에는 20 ps에 도착합니다. 왼쪽 Q에 새 값이 나타나려면 clock-to-Q delay만큼 더 기다려야 합니다.']},
   {draw:()=>timeline(300,20),alt:['The 40 ps and 295 ps arrivals miss the allowed interval from 45 to 275 ps','45~275 ps 범위를 벗어난 40 ps와 295 ps의 도착 시각'],
    caption:['The first new disturbance must wait until 45 ps, and the final result must arrive by 275 ps. The two marked arrivals fail for opposite reasons.','D의 값이 바뀌어도 되는 시각은 45 ps부터입니다. 275 ps까지는 새 값이 정해져야 합니다. 두 점 중 하나는 너무 이르고 다른 하나는 너무 늦습니다.']}
  ],
  title:['Can clock skew rescue both checks?','Clock skew를 조절해 두 조건을 모두 만족시킬 수 있을까요?'],
  lead:['First change only the period. Then shift both capture edges by varying skew. Aim for two nonnegative slacks.','먼저 주기만 바꿔 보세요. 이번에는 skew를 조절해 두 capture edge를 함께 옮겨 보세요. 두 slack이 모두 0 이상이어야 합니다.'],
  controls:[['T','Period','주기',250,400,1,300,'ps'],['s','Skew','Skew',0,40,1,20,'ps']],
  render:({T,s},ko)=>{
    const setup=T+s-340,hold=15-s;
    return {charts:[feasibility(T,s),timeline(T,s)],readout:'Setup '+setup+' ps · Hold '+hold+' ps',
     note:ko?'주기를 늘리면 setup slack만 늘어납니다. Skew를 1 ps 늘리면 setup slack은 1 ps 늘지만 hold slack은 1 ps 줄어듭니다. 파란 선 위쪽과 보라색 선 왼쪽이 겹치는 영역에서는 두 조건을 모두 만족합니다. 경계도 포함됩니다.':'A longer period improves only setup slack. Adding 1 ps of skew buys 1 ps of setup slack but costs 1 ps of hold slack. Both checks pass on or above the blue line and on or left of the violet line.'};
  }
 },
 '16':{
  diagrams:[
   {draw:logic,alt:['NAND, inverter and D flip-flop in a netlist and in a routed row','Netlist의 NAND, inverter, D flip-flop이 실제 cell로 배치되고 배선으로 연결된 모습'],
    caption:['The two views implement the registered AND. Violet traces show the two internal signal nets; the clock, supply and external routes are omitted in the row.','위아래 모두 AND 결과를 register에 저장하는 회로입니다. 아래쪽 보라색 선은 내부 신호 두 개가 지나는 배선입니다. Clock과 전원, 외부 신호의 배선은 생략했습니다.']},
   {draw:tree,alt:['Two clock branches, each with one buffer and two registers, and two detoured signal routes','Clock이 두 갈래로 나뉘어 각각 buffer 하나와 register 두 개에 연결된 모습과 macro를 우회하는 두 배선'],
    caption:['Left: two buffer branches distribute one clock. Right: two signals skirt a fixed block that occupies their direct routes.','왼쪽에서는 두 buffer가 하나의 clock을 나눠 전달합니다. 오른쪽에서는 배선 두 개가 가운데 고정된 macro를 돌아갑니다.']}
  ],
  title:['Can all the nets cross?','모든 net이 반대편까지 갈 수 있을까요?'],
  lead:['The dashed line must be crossed once by each required net. Keep utilization fixed and raise the area saving to 10%.','각 net이 세로 점선을 한 번씩 지나야 합니다. Utilization을 고정하고 cell 면적을 10% 줄여 보세요.'],
  controls:[['a','Cell area saved','Cell 면적 감소율',0,30,1,0,'%'],['u','Utilization','Utilization',40,85,1,60,'%'],['n','Required nets','필요한 net 수',10,22,1,17]],
  render:({a,u,n},ko)=>{
    const {chart,capacity,side}=cut(a,u,n),ok=capacity>=n;
    return {charts:[chart],readout:(ko?'Core 면적 ':'Core area ')+units(side**2,1)+' µm² · '+(ko?'사용 가능 ':'Available ')+capacity,
      note:ok?(ko?'이 단면에서는 track 수가 충분합니다. 모든 pin까지 연결할 수 있는지는 별도로 확인해야 합니다.':'This cut has enough tracks. It does not guarantee pin access.'):
      (ko?'이 단면에서 track이 '+(n-capacity)+'개 부족합니다.':'Missing tracks at this cut: '+(n-capacity)+'.')};
  }
 },
 '17':{
  diagrams:[
   {draw:()=>routes(),alt:['Routes A and B feed one capture pin through common logic','경로 A와 B의 신호가 공통 logic을 통과해 D에 도착하는 회로'],
    caption:['U drives the late branch. Increasing its size also loads the driver immediately before it. Times refer to the destination D.','늦게 도착하는 경로 A에 U가 있습니다. U를 키우면 바로 앞 driver의 load도 커집니다. 그림의 시간은 D에 도착하는 시각입니다.']},
   {draw:()=>routes(1),alt:['One buffer on B increases its earliest arrival from 40 to 48 ps','B에 buffer를 하나 넣어 가장 이른 도착 시각이 40 ps에서 48 ps로 바뀐 모습'],
    caption:['One buffer before the merge delays B without touching A in this model. A buffer after the merge would affect both routes.','이 예에서 두 경로가 만나기 전에 B에 buffer를 넣으면 A의 delay는 그대로입니다. 합류한 뒤에 넣으면 두 경로 모두 영향을 받습니다.']}
  ],
  title:['Repair both paths at 300 ps','300 ps 주기에서 두 경로의 timing 맞추기'],
  lead:['Pick a size for U and add buffers to B. The dashed line is the latest allowed arrival. Turn on stress (1) and compare the slacks with the arrival difference on the bottom scale, expanded near zero.','U의 크기와 B의 buffer 수를 바꿔 보세요. 점선은 데이터가 도착해야 하는 마지막 시각입니다. Stress를 1로 바꿔 두 slack과 도착 시각의 차이를 비교해 보세요. 맨 아래 눈금은 0 근처를 확대했습니다.'],
  controls:[['x','Size of U','U 크기',1,4,1,2],['m','Buffers on B','B의 buffer 수',0,4,1,1],['q','Stress (0 / 1)','Stress (0 / 1)',0,1,1,0]],
  render:({x,m,q},ko)=>{
    const a=u=>195+20*(u-1)+100/u+12*q,b=230+16*m+12*q,setup=275-Math.max(a(x),b),hold=40+8*m-4*q-45;
    const graph=plot({x:[.8,4.2],y:[220,320],xlabel:'Size of U',ylabel:'Late arrival (ps)',xticks:[1,2,3,4],
      series:[{points:[1,2,3,4].map(u=>[u,a(u)]),name:'A',color:blue,dots:true},
       {points:[[.8,b],[4.2,b]],name:'B',color:orange},{points:[[.8,275],[4.2,275]],name:'Deadline',color:red,dash:'5 4'},
       {points:[[x,220],[x,320]],color:muted,width:1.7,dash:'3 4'}],
      dots:[{x,y:a(x),r:6,color:blue},{x,y:b,r:10,color:orange,ring:true}]});
    let bars=line(322,16,322,122,ink)+text(322,144,'0 ps',17);
    for(const [i,v] of [setup,hold].entries()){
      const y=26+i*55;
      bars+=right(81,y+16,i?'Hold':'Setup')+rect(322+Math.min(0,v*6.5),y,Math.abs(v*6.5),22,v<0?red:orange,'none');
    }
    const gap=b-a(x),late=gap>0?'B':'A';
    const compare=difference({label:'Late arrival: B − A',value:gap,unit:'ps',span:70,digits:2,
      negative:'A arrives later',positive:'B arrives later'});
    return {charts:[graph,svg(157,bars),compare],readout:'Setup '+units(setup,2)+' ps · Hold '+hold+' ps\nA: '+units(a(x),2)+' ps · B: '+b+' ps',
     note:ko?'경로 '+late+'에서 신호가 더 늦게 도착하므로 이 경로가 setup slack을 결정합니다. Stress를 켜면 두 경로 모두 12 ps씩 늦어져 두 도착 시각의 차이는 그대로입니다. 추가 면적은 '+(x-1+m)+' 단위입니다.':
      'Path '+late+' arrives later and sets the setup slack. Stress delays both late arrivals by 12 ps, leaving their difference unchanged. Added area: '+(x-1+m)+' units.'};
  }
 }
 };
};
