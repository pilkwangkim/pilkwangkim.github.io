'use strict';
module.exports=({svg,plot,difference,line,arrow,rect,circle,path,text,curve,poly,palette})=>{
 const {blue,orange,red,violet,ink,muted,grid,paper}=palette;
 const rose='#fbe5ec',sand='#efe7f9';
 const times=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('');
 const title=(x,y,t,c=ink)=>text(x,y,t,20,c,'middle',700);
 const left=(x,y,t,c=ink,s=18)=>text(x,y,t,s,c,'start',600);
 const right=(x,y,t,c=ink,s=18)=>text(x,y,t,s,c,'end',600);
 const dot=(x,y,c=ink)=>circle(x,y,4,c);
 const key=(x,y,c,t)=>rect(x,y-13,13,13,c,'none',2)+left(x+19,y,t,c,17);
 const brace=(a,b,y,c)=>line(a,y,b,y,c,1.8)+line(a,y-5,a,y+5,c)+line(b,y-5,b,y+5,c);
 const pin=[[[.32,1.075,.65,1.315,'A',blue]],[[.94,1.075,1.275,1.325,'A',blue],[.095,1.055,.43,1.325,'B',violet]]];
 const yPins=[[[.72,.255,1.05,.885],[.72,1.485,1.05,2.465],[.82,.885,1.05,1.485]],[[.535,1.485,.865,2.465],[.6,.255,1.295,.885],[.60,.885,.77,1.485]]];
 function pinMaps(){
   // Use one physical scale on both axes; the probe is the lab's default footprint.
   const s=120,y=382,w=1.38*s,h=2.72*s;
   let b='';
   for(const [i,x] of [75,335].entries()){
     const X=u=>x+s*u,Y=v=>y-s*v;
     const fill=(l,b,r,t,c)=>rect(X(l),Y(t),(r-l)*s,(t-b)*s,c,'none');
     b+=left(x,34,i?'(b)  nand2_1':'(a)  inv_1',ink,21)
       +rect(x,y-h,w,h,'#f6f9fb',muted)
       +fill(0,2.48,1.38,2.72,muted)+fill(0,0,1.38,.24,muted)
       +text(X(.69),Y(2.60)+6,'VPWR',18,paper)+text(X(.69),Y(.12)+6,'VGND',18,paper);
     for(const [l,m,r,t] of yPins[i]) b+=fill(l,m,r,t,orange);
     b+=title(X(i ? .70 : .885),Y(1.94)+7,'Y',paper);
     for(const [l,m,r,t,k,c] of pin[i]){
       const center=(l+r)/2+(i ? (k==='B' ? -.05 : 0) : .05);
       b+=fill(l,m,r,t,c)+title(X(center),Y((m+t)/2)+7,k,paper);
     }
     b+=fill(.335,1.16,.415,1.24,paper)
       +line(x,y+4,x,y+24,muted,1.4)+line(x+w,y+4,x+w,y+24,muted,1.4)
       +brace(x,x+w,y+17,muted)+text(X(.69),y+44,'1.38 µm',19,muted);
   }
   const mid=y-h/2;
   return svg(478,b+line(46,y-h,69,y-h,muted,1.4)+line(46,y,69,y,muted,1.4)
     +line(53,y-h,53,y,muted,1.7)
     +'<g transform="rotate(-90 37 '+mid+')">'+text(37,mid,'2.72 µm',19,muted)+'</g>'
     +rect(115,445,14,14,paper,ink)+left(141,458,'Probe center:  (0.375, 1.200) µm',ink,19));
 }
 function inverter(){
   const p=111,n=285,gate=268;
   let b='';
   for(const [y,rail,tag,c,wash] of [[p,37,'VDD',orange,'#fff2e4'],[n,359,'VSS',blue,'#edf4fa']]){
     b+=right(104,rail+6,tag)+right(104,y+6,y===p?'p-active':'n-active',c)
       +rect(123,y-32,344,64,wash,c,0,1.7)
       +rect(122,rail-10,360,20,muted,'none')
       +line(166,rail,166,y,muted,15)
       +text(212,y+7,'S',20,c,'middle',650)+text(330,y+7,'D',20,c,'middle',650);
   }
   b+=rect(gate-15,p-48,30,n-p+96,'#d7c9e9',violet)
     +line(92,198,gate,198,violet,14)+right(76,205,'A',violet,21)
     +line(418,p,418,n,blue,15)+line(418,198,495,198,blue,15)+left(510,205,'Y',blue,21);
   for(const [x,y] of [[166,p],[166,n],[418,p],[418,n],[gate,198]])
     b+=rect(x-10,y-10,20,20,paper,ink,0,2)+rect(x-5,y-5,10,10,ink,'none');
   return svg(435,b+rect(58,397,18,18,'#d7c9e9',violet)+left(87,413,'Gate',violet)
     +rect(194,397,18,18,paper,ink)+rect(198,401,10,10,ink,'none')+left(224,413,'Contact')
     +line(365,406,392,406,blue,12)+left(406,413,'Output',blue));
 }
 function landing(x,a){
   const scale=315,X=t=>87+scale*t,w=scale*a;
   let b=left(20,31,'Center x: '+x.toFixed(3)+' µm',ink,19)+right(537,31,'Side: '+a.toFixed(2)+' µm',ink,19);
   const list=[];
   for(const [i,dy] of [[0,136],[1,297]]){
     const Y=t=>dy-(t-1.2)*scale;
     b+=right(72,dy+6,i?'NAND':'INV')+rect(X(0),dy-58,1.38*scale,116,'#f6f9fb',grid);
     for(const [l,m,r,t,k,c] of pin[i]){
       const fits=x-a/2>=l-1e-9&&x+a/2<=r+1e-9&&1.2-a/2>=m&&1.2+a/2<=t;
       if(fits) list.push((i?'NAND.':'INV.')+k);
       b+=rect(X(l),Y(t),scale*(r-l),scale*(t-m),c,'none')+title(X((l+r)/2),dy-69,k,c);
     }
     const ok=list.some(s=>s.startsWith(i?'NAND.':'INV.'));
     b+=line(X(x),dy-58,X(x),dy+58,muted,1.8,'4 4')
       +line(X(0),dy,X(1.38),dy,'#94a7b9',1.5,'4 4')
       +rect(X(x)-w/2,dy-w/2,w,w,paper,ok?ink:red,0,2.8)
       +circle(X(x),dy,2.4,ok?ink:red);
   }
   for(let j=0;j<6;j++) b+=line(X(j/4),355,X(j/4),362,muted,1.4)+text(X(j/4),384,j/4,17,muted);
   return {chart:svg(438,b+text(306,418,'x (µm)   at   y = 1.2 µm',19)),list};
 }
 function floorGrid(x,y,t,n,cpp,s,shade=false){
   const h=t*24*s,w=n*cpp*s;
   let b=rect(x,y,w,h,'#f8fafc','none');
   for(let j=0;j<n;j++){
     const X=x+j*cpp*s,extra=shade&&j>=4;
     if(extra) b+=rect(X,y,cpp*s,h,sand,'none');
     b+=rect(X+cpp*s*.5-4,y,8,h,extra?'#a185bf':'#dbb79a','none')
       +line(X+cpp*s*.5,y,X+cpp*s*.5,y+h,extra?violet:orange,1.3);
   }
   return b+times(t,j=>line(x,y+(j+.5)*24*s,x+w,y+(j+.5)*24*s,blue,1.7,'6 4'))
     +rect(x,y,w,h,'none',ink,0,1.8);
 }
 function budgets(){
   const s=.93,base=235;
   let b='';
   for(const [x,t,n,tag] of [[50,6,4,'(a)  Reference'],[314,5,5,'(b)  Extra column']]){
     const h=t*24*s,w=n*48*s,y=base-h,axis=x-12;
     b+=left(x,33,tag,ink,21)+left(x,63,t+' tracks × '+n+' CPP',muted,19);
     if(n===5){
       const oldY=base-144*s;
       b+=path('M'+x+' '+y+' V'+oldY+' h'+192*s+' V'+y,muted,1.5,'none','5 4');
     }
     // A possible Y access site, not a via enclosure or a DRC result.
     const px=x+(n-.5)*48*s,py=base-2.5*24*s;
     b+=floorGrid(x,y,t,n,48,s,n===5)
       +circle(px,py,14,ink,paper,2.5)+title(px,py+7,'Y',paper)
       +line(axis,y,axis,base,muted,1.5)+line(axis-4,y,axis+5,y,muted,1.5)+line(axis-4,base,axis+5,base,muted,1.5)
       +'<g transform="translate('+(axis-12)+' '+(base-h/2)+') rotate(-90)">'+text(0,0,24*t+' nm',18,muted)+'</g>'
       +brace(x,x+w,base+16,muted)+text(x+w/2,base+43,n*48+' nm',18,muted);
   }
   return svg(349,b+line(24,300,536,300,grid,1.5)
     +line(35,326,72,326,blue,2,'6 4')+left(82,332,'Track',blue,18)
     +rect(177,315,8,21,'#dbb79a','none')+line(181,315,181,336,orange,1.3)+left(196,332,'Gate axis',orange)
     +rect(336,315,19,19,sand,violet)+left(365,332,'Added pitch',violet));
 }
 function arch(){
   // A white dielectric separates the channel from the gate. On the wall
   // side of a forksheet, terminate both the sheet and its liner at the wall.
   const gate='#bacddc',sheet=(x,y,w,c,h=10)=>rect(x-2.5,y-2.5,w+5,h+5,paper,'none',4)+rect(x,y,w,h,c,'none',2);
   function stack(x,y,w,c,pitch=26,h=10){
     const H=2*pitch+h+24;
     return rect(x,y,w,H,gate,muted,1.5)+times(3,i=>sheet(x+12,y+12+i*pitch,w-24,c,h));
   }
   let b=line(280,18,280,428,grid,1.5)+line(22,204,538,204,grid,1.5);
   const heads=[[24,33,'(a)  FinFET','Gate on three sides'],[302,33,'(b)  Nanosheet','Gate all around'],
                [24,237,'(c)  Forksheet','Insulating wall'],[302,237,'(d)  CFET','Stacked n and p']];
   for(const [x,y,name,sub] of heads) b+=left(x,y,name,ink,21)+text(x,y+27,sub,18,muted,'start');
   // Fin bottoms continue into the base. The gate covers exactly three exposed faces.
   b+=rect(38,87,204,83,gate,muted,1.5)+rect(26,170,228,15,'#e5edf2','none');
   for(const [x,c] of [[55,blue],[98,blue],[162,orange],[205,orange]])
     b+=rect(x-3,101,26,69,paper,'none',2)+rect(x,104,20,81,c,'none',1);
   b+=line(26,185,254,185,muted,1.5)+stack(314,87,89,blue)+stack(437,87,89,orange);
   b+=rect(42,310,196,86,gate,muted,1.5);
   for(let i=0;i<3;i++) b+=sheet(56,322+26*i,80,blue)+sheet(144,322+26*i,80,orange);
   b+=rect(134,291,12,124,violet,'none');
   b+=stack(357,282,126,blue,18,7)+stack(357,361,126,orange,18,7)
     +rect(356,351,128,8,'#e3d9f2','none');
   return svg(487,b+line(22,445,538,445,grid,1.5)
     +key(27,473,blue,'nFET')+key(157,473,orange,'pFET')
     +rect(285,460,15,13,gate,muted)+left(308,473,'Gate',muted)+key(411,473,violet,'Wall'));
 }
 function wire(){
   // The wire starts at x0 *after* Rd. CL sits on the fourth wire node.
   const x0=121,dx=84,x4=x0+4*dx,y=203;
   let b=left(20,32,'(a)  Uniform wire',ink,21)
     +brace(x0,x4,73,muted)+text((x0+x4)/2,61,'Length L',19,muted)
     +right(x0-13,107,'Driver',blue)+left(x4+12,107,'Load',orange)
     +rect(x0,91,dx*4,20,'#d7e4ed',muted)+rect(x4-dx,91,dx,20,'#ffddba',orange);
   for(let i=0;i<=4;i++){
     const x=x0+dx*i;
     b+=line(x,85,x,118,i>=3?orange:muted,1.5)+line(x,i?120:163,x,y-9,grid,1.5,'4 5');
   }
   b+=left(20,145,'(b)  RC model',ink,21)
     +poly([[20,y-18],[32,y-18],[32,y-36],[46,y-36]],blue,3)
     +line(32,y,522,y,ink,2.4)+circle(32,y,4.5,paper,ink,2)+rect(61,y-9,42,18,'#edf4fa',blue,0,2)
     +text(79,y-26,'R',20,blue)+text(92,y-21,'d',17,blue)
     +text(41,y+34,'Step',18,blue)+dot(x0,y);
   for(let i=0;i<4;i++){
     const x=x0+dx*(i+.5),c=i===3?orange:muted;
     b+=rect(x-22,y-9,44,18,i===3?'#fff2e4':paper,c,0,2)+text(x,y-24,'rL/4',19,c);
   }
   for(const x of [x0+dx,x0+2*dx,x0+3*dx,x4,522]){
     const c=x>=x4?orange:muted;
     b+=dot(x,y)+line(x,y,x,245,ink,2.3)
       +line(x-15,245,x+15,245,c,3)+line(x-15,254,x+15,254,c,3)
       +line(x,254,x,277)+line(x-13,277,x+13,277)+line(x-8,282,x+8,282)+line(x-3,287,x+3,287)
       +(x===522?text(x-5,316,'C',20,c)+text(x+8,321,'L',17,c):text(x,316,'cL/4',19,c));
   }
   return svg(394,b+brace(x4-23,542,338,orange)+line(493,338,493,368,orange,1.8)
     +line(493,368,458,368,orange,1.8)+right(447,374,'Load on the last wire resistor',orange,19));
 }
 function neighbors(){
   let b=left(22,32,'Coupling between two wires',ink,21);
   for(const [y,c,tag] of [[66,blue,'A'],[136,red,'B']]){
     b+=left(25,y+7,tag,c,20)+line(56,y,508,y,c,4,y===66?'':'8 5')+dot(280,y,c);
   }
   b+=line(280,66,280,96)+line(280,106,280,136)
     +line(260,96,300,96,ink,3)+line(260,106,300,106,ink,3)
     +text(320,106,'C',20)+text(332,111,'c',17)
     +line(22,166,538,166,grid,1.5);
   for(const [i,name] of ['Together','B quiet','Opposite'].entries()){
     const x=100+180*i,a=x-43,z=x+43;
     b+=title(x,202,name)+rect(a,222,86,103,'#edf4fa','none')
       +line(x-72,325,x+72,325,grid,1.4)+line(x-72,222,x+72,222,grid,1.4)
       +poly([[x-72,325],[a,325],[z,222],[x+72,222]],blue,4)
       +poly([[x-72,i===2?222:325],[a,i===2?222:325],[z,i===0?222:325],[x+72,i===0?222:325]],red,3.4,'8 5')
       +(i?title(x-5,365,i+' × C',orange)+text(x+25,370,'c',17,orange,'middle',600):title(x,365,'0',orange));
   }
   return svg(432,b+left(23,410,'Effective load on A',orange,19)
     +arrow(361,403,462,403,muted)+left(474,410,'Time',muted));
 }
 // ngspice 47. Rows: 20-80 input slew in ps. Columns: load in fF.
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
  let body=title(280,28,'Input: '+s+' ps, Load: '+c+' fF');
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
  const x=t=>60+5.65*(t-44),y=v=>255-190*v/.8;
  // Preserve the solver's threshold crossing between the 2 ps samples.
  const delay=lut(dtab,12,5),crossing=60+delay;
  const output=waveform.map((v,i)=>[44+2*i,v]);
  output.splice(output.findIndex(([t])=>t>crossing),0,[crossing,.4]);
  let b=left(14,31,'Voltage (V)')+line(60,53,60,267,ink)+line(60,267,525,267,ink);
  for(const v of [0,.16,.4,.64,.8]) b+=right(50,y(v)+5,v,muted,17)+line(60,y(v),524,y(v),grid,1);
  for(const t of [50,60,70,80,90,100,110,120]) b+=text(x(t),291,t,17,muted);
  b+=poly([[44,0],[50,0],[70,.8],[126,.8]].map(([t,v])=>[x(t),y(v)]),blue,3.8)
   +poly(output.map(([t,v])=>[x(t),y(v)]),orange,3.8)
   +line(x(60),y(.4),x(crossing),y(.4),red,2.5)
   +dot(x(60),y(.4),red)+dot(x(crossing),y(.4),red)+text(x(60+delay/2),y(.4)+30,delay.toFixed(3)+' ps',17,red,'middle',650)
   +key(206,32,blue,'A (input)')+key(365,32,orange,'Y (output)')+text(290,320,'Time (ps)');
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
  return svg(402,b+rect(285,200,130,78,'none',paper,1,6)+rect(285,200,130,78,'none',ink,1,3.5)
   +text(312,387,'Falling delay (ps)',18,ink));
 }
 function ff(x,y){
   return rect(x,y,84,94,'#edf4fa',blue,0,2.2)+left(x+10,y+33,'D',blue,20)+right(x+74,y+33,'Q',blue,20)
     +poly([[x,y+58],[x+14,y+68],[x,y+78]],blue,2.3);
 }
 function registers(){
   const logicY=90;
   let b=left(22,32,'(a)  Data path',ink,21)
     +ff(60,63)+ff(417,63)
     +text(102,187,'Launch',19,blue,'middle',650)+text(459,187,'Capture',19,blue,'middle',650)
     +arrow(144,logicY,219,logicY,ink,2.6)+rect(219,65,120,50,paper,ink,0,2)
     +title(279,96,'Logic')+arrow(339,logicY,417,logicY,ink,2.6)
     +line(25,90,60,90,muted)+arrow(501,90,535,90,muted)
     +poly([[29,131],[29,227],[385,227],[385,131]],violet,2.6)
     +arrow(29,131,60,131,violet,2.6)+arrow(385,131,417,131,violet,2.6)
     +line(207,227,207,251,violet,2.6)+circle(207,251,5,paper,violet,2.2)+dot(207,227,violet)+left(224,257,'Clock source',violet)
     +line(22,277,538,277,grid,1.5)+left(22,309,'(b)  Clock edges at the registers',ink,21);
   // Magnified time near the corresponding edges, not propagation distance.
   const x=221,z=361;
   b+=rect(x,341,z-x,108,'#f0eafa','none')
     +line(x,337,x,454,violet,1.6,'4 4')+line(z,337,z,454,violet,1.6,'4 4');
   for(const [name,v,y] of [['Launch',x,382],['Capture',z,442]]){
     b+=left(25,y-9,name,ink,19)+line(139,y,v,y,blue,3.8)
      +line(v,y,v,y-32,violet,2.5)+line(v,y-32,523,y-32,orange,3.8);
   }
   return svg(498,b+text(x,478,'0 ps',19,violet)+text(z,478,'20 ps',19,violet)
     +arrow(441,471,528,471,muted)+text(480,456,'Time',17,muted));
 }
 function timeline(t,s){
  const x=a=>90+1.07*a;
  const a=s+25,b=t+s-45;
  let body=left(21,32,'Arrival at D (ps)',ink,21)
   +rect(x(0),88,x(a)-x(0),132,rose,'none')+rect(x(a),88,x(b)-x(a),132,'#deedfa','none')
   +rect(x(b),88,x(420)-x(b),132,rose,'none')
   +line(x(a),75,x(a),221,red,1.8,'4 4')+line(x(b),75,x(b),221,red,1.8,'4 4')
   +text(x(a),64,'Hold: '+a,18,red)+text(x(b)+Math.min(0,484-x(b)),64,'Setup: '+b,18,red);
  for(const [label,y,v,c] of [['B early',124,40,orange],['A late',188,295,blue]]){
   // A narrow end tick resolves the 5 ps hold miss even when a dot would
   // touch the limit. At zero slack the tick sits exactly on the limit.
   body+=right(76,y-5,label,c)+right(76,y+18,v+' ps',c,17)
     +line(x(0),y,x(v),y,c,4)+line(x(v),y-13,x(v),y+13,c,3.4);
  }
  body+=times(5,i=>line(x(100*i),220,x(100*i),226,muted,1.4)+text(x(100*i),248,100*i,17,muted))
   +rect(78,271,16,16,rose,red,1)+left(104,285,'Outside limit',red,17)
   +rect(310,271,16,16,'#deedfa',blue,1)+left(336,285,'Allowed window',blue,17);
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
   const pin=(x,y)=>rect(x-8,y-8,16,16,'#c8addd',violet,0,1.8);
   const via=(x,y)=>rect(x-7,y-7,14,14,paper,ink,0,1.7)+rect(x-4,y-4,8,8,ink,'none');
   let b=left(22,32,'(a)  Mapped netlist',ink,21)
     +left(24,94,'a',ink,20)+left(24,124,'b',ink,20)+line(46,87,80,87)+line(46,117,80,117)
     +path('M80 72 H112 A30 30 0 0 1 112 132 H80 Z',blue,2.4,'#edf4fa')
     +circle(149,102,7,paper,blue,2.4)+line(156,102,254,102,violet,3)
     +path('M254 73 L309 102 L254 131 Z',blue,2.4,'#edf4fa')+circle(316,102,7,paper,blue,2.4)
     +line(323,102,408,102,violet,3)+ff(408,75)+line(492,102,518,102)+left(526,109,'q',ink,20)
     +left(335,150,'clk',ink,19)+line(368,143,408,143)
     +text(112,59,'U1',19,blue,'middle',650)+text(278,59,'U2',19,blue,'middle',650)
     +text(450,59,'DFF',19,blue,'middle',650)
     +text(172,87,'Y',18,violet)+text(238,87,'A',18,violet)+text(342,87,'Y',18,violet)
     +line(22,194,538,194,grid,1.5)+left(22,228,'(b)  Placed and routed',ink,21)
     +rect(24,256,512,130,'#f8fafc',grid);
   for(let i=0;i<16;i++) b+=line(24+i*32,256,24+i*32,386,grid,1);
   for(const y of [276,306,336,366]) b+=line(24,y,536,y,grid,1.2,'5 4');
   for(const [x,w,tag] of [[24,128,'U1'],[248,96,'U2'],[408,128,'DFF']]){
     b+=rect(x,256,w,130,'#edf4fa',blue,0,1.7)+title(x+w/2,290,tag,blue);
   }
   b+=text(111,162,'NAND',18,blue,'middle',650)+text(278,162,'INV',18,blue,'middle',650)
     +pin(135,306)+pin(265,366)+pin(327,366)+pin(425,306)
     +line(135,306,200,306,violet,6)+line(200,306,200,366,orange,6)+line(200,366,265,366,violet,6)
     +via(200,306)+via(200,366)
     +line(327,366,376,366,violet,6)+line(376,366,376,306,orange,6)+line(376,306,425,306,violet,6)
     +via(376,366)+via(376,306)
     +text(108,313,'Y',19,violet)+text(266,345,'A',19,violet)+text(450,313,'D',19,violet)
     +text(327,345,'Y',19,violet);
   return svg(448,b+pin(35,422)+left(53,428,'Pin',violet)+line(134,422,165,422,violet,6)+left(176,428,'Metal 1',violet)
      +line(281,422,312,422,orange,6)+left(323,428,'Metal 2',orange)+via(456,422)+left(474,428,'Via'));
 }
 function tree(){
   const branch='#f0eafa';
   let b=left(20,32,'(a)  Clock tree',ink,21)+left(301,32,'(b)  Signal routes',ink,21)
     +line(280,16,280,390,grid,1.5)+text(140,76,'clk',19,violet,'middle',650)
     +line(140,86,140,115,violet,2.6)+line(73,115,207,115,violet,2.6)+dot(140,115,violet);
   for(const x of [73,207]){
     b+=line(x,115,x,151,violet,2.6)
       +path('M'+(x-26)+' 151 h52 l-26 44 Z',violet,2.3,branch)
       +line(x,195,x,226,violet,2.6)+dot(x,226,violet)+line(x-31,226,x+31,226,violet,2.6);
     for(const p of [x-31,x+31]){
       b+=line(p,226,p,264,violet,2.6)+rect(p-25,264,50,62,'#edf4fa',blue,0,2)
         +poly([[p-9,264],[p,276],[p+9,264]],blue,2.2)+text(p,308,'FF',18,blue,'middle',650);
     }
   }
   const x0=311,y0=85,s=27;
   for(let i=0;i<=8;i++){
     b+=line(x0-10,y0+s*i,x0+8*s+10,y0+s*i,grid,1.3)+line(x0+s*i,y0-10,x0+s*i,y0+8*s+10,grid,1.3);
   }
   b+=rect(353,128,132,130,'#edf1f4',muted,0,2)
     +text(419,188,'Fixed',19,muted)+text(419,211,'macro',19,muted);
   for(const [y,track,c] of [[166,112,orange],[220,274,blue]]){
     b+=poly([[311,y],[338,y],[338,track],[500,track],[500,y],[527,y]],c,4)
       +circle(311,y,6,paper,c,3)+circle(527,y,6,paper,c,3);
   }
   return svg(393,b+path('M30 349 h24 l-12 21 Z',violet,2.1,branch)+left(68,366,'Clock buffer',violet)
      +circle(334,359,6,paper,muted,2.5)+left(354,366,'Signal pin',muted));
 }
 function cut(savings,u,n){
   const side=Math.sqrt(960*(100-savings)/u),capacity=Math.floor(side/2)-2;
   const h=7*side,x=197-h/2,y=72+(343-Math.max(h,14*(n+2)))/3;
   // The count on the right uses the same 14 px pitch as the slice at left.
   // Unrouted nets have no fictitious endpoints or segments inside the core.
   // 41.99668 µm must not read as 42.00: the next 2 µm slot does not fit.
   let b=rect(x,y,h,h,'#f5f9fa',muted)+brace(x,x+h,y-13,muted)+text(197,y-29,side.toFixed(3)+' µm',19)
     +line(197,y,197,y+h,ink,2.4,'5 5')+title(473,y-29,n+' nets');
   for(let i=0;i<capacity+2;i++){
     const yy=y+7+14*i,c=i<2?violet:(i-2<n?orange:'#cbd8e2');
     b+=line(x+9,yy,x+h-9,yy,c,i<2?5:2.6);
     if(i>=2&&i-2<n) b+=dot(x+9,yy,c)+dot(x+h-9,yy,c);
   }
   for(let j=0;j<Math.max(n,capacity);j++){
     const yy=y+35+14*j;
     b+=line(429,yy,517,yy,j>=n?'#cbd8e2':j>=capacity?red:orange,j>=n?2:6);
     if(j>=capacity) b+=line(524,yy-4,532,yy+4,red,2)+line(524,yy+4,532,yy-4,red,2);
   }
   const limit=y+28+14*capacity;
   b+=line(411,limit,535,limit,ink,1.5)+line(411,limit-4,411,limit+4)+line(535,limit-4,535,limit+4)
     +title(197,459,capacity+' tracks available')
     +title(473,459,Math.max(0,n-capacity)+' blocked',n>capacity?red:muted);
   return {capacity,side,chart:svg(516,b+key(40,498,violet,'Reserved')+key(211,498,orange,'Crossing')+key(400,498,red,'Blocked'))};
 }
 function routes(){
   // An abstract logic block is intentional: only timing, not a named
   // Boolean function, is specified for the driver, U or the merge.
   const stage=(x,y,w,name,c,wash)=>rect(x,y-23,w,46,wash,c,0,2)+title(x+w/2,y+7,name,c);
   let b=left(22,32,'(a)  Two paths to the same input',ink,21)
     +title(32,113,'A',blue)+line(48,106,69,106,blue,2.8)
     +stage(69,106,100,'Driver',blue,'#edf4fa')+arrow(169,106,231,106,blue,2.8)
     +stage(231,106,58,'U',blue,'#edf4fa')
     +poly([[289,106],[324,106],[324,148]],blue,2.8)+arrow(324,148,358,148,blue,2.8)
     +title(32,235,'B',orange)+line(48,228,69,228,orange,2.8)
     +stage(69,228,100,'Logic',orange,'#fff2e4')
     +poly([[169,228],[324,228],[324,186]],orange,2.8)+arrow(324,186,358,186,orange,2.8)
     +rect(358,128,96,78,'#f0f4f7',ink,0,2)+title(406,174,'Merge')
     +arrow(454,167,510,167,ink,2.8)+title(528,174,'D')
     +left(69,68,'Late: 295 ps',blue,19)+left(69,279,'Early: 40 ps',orange,19)
     +line(482,178,482,253,muted,1.7)+line(482,253,454,253,muted,1.7)
     +right(441,259,'Shared wire',muted,19)
     +line(22,303,538,303,grid,1.5)+left(22,338,'(b)  Add 5 ps after the merge',ink,21);
   for(const [i,name,v,lim,c] of [[0,'Hold',40,45,orange],[1,'Setup',295,275,blue]]){
     const y=389+65*i;
     b+=left(25,y+6,name,c,19)+right(192,y+6,v+' ps',c,19)+arrow(209,y,248,y,c,2.4)
       +left(266,y+6,(v+5)+' ps',c,19)+left(369,y+6,(i?'Limit: ≤ ':'Limit: ≥ ')+lim+' ps',muted,18);
   }
   return svg(488,b);
 }
 function buffer(){
   let b='';
   for(const i of [0,1]){
     const y=98+212*i;
     b+=left(22,y-64,i?'(b)  One buffer on B':'(a)  Original branch B',ink,21)
       +rect(44,y-23,93,46,'#fff2e4',orange,0,2)+title(90,y+7,'Logic',orange)
       +rect(397,y-30,100,60,'#f0f4f7',ink,0,2)+title(447,y+7,'Merge')
       +arrow(497,y,522,y,ink,2.6)+title(537,y+7,'D')
       +title(24,y+7,'B',orange)+line(36,y,44,y,orange,2.5)
       +title(333,y-27,'A',blue)+poly([[350,y-34],[365,y-34],[365,y-14]],blue,2.5)
       +arrow(365,y-14,397,y-14,blue,2.5);
     if(i) b+=line(137,y,207,y,orange,2.7)
       +path('M207 '+(y-27)+' l54 27 -54 27 Z',orange,2.6,'#fff2e4');
     b+=poly([[i?261:137,y],[365,y],[365,y+14]],orange,2.7)+arrow(365,y+14,397,y+14,orange,2.7)
       +left(51,y+68,'Earliest via B',muted)+left(309,y+68,'Latest via B',muted)
       +left(51,y+100,i?'48 ps  (+8 ps)':'40 ps',orange,21)+left(309,y+100,i?'246 ps  (+16 ps)':'230 ps',orange,21);
   }
   return svg(435,b+line(22,218,538,218,grid,1.5));
 }
 const units=(v,n=1)=>Number(v.toFixed(n));
 return {
 '11':{
  diagrams:[
   {draw:pinMaps,alt:['The same white square lands on A of the inverter and B of the NAND2.','흰 사각형의 위치는 같지만 inverter에서는 A, NAND2에서는 B에 놓입니다.'],
    caption:['SKY130 HD inv_1 and nand2_1 at the same scale. The white square is 0.08 µm wide. Coordinates start at the lower left of each cell. Signal pins are on li1; only the parts of the met1 rails inside the cell are shown.','SKY130 HD의 inv_1과 nand2_1을 같은 축척으로 그렸습니다. 각 cell의 왼쪽 아래를 원점으로 잡고 같은 좌표에 한 변이 0.08 µm인 흰 사각형을 놓았습니다. Signal pin은 li1에 있고, met1의 전원 배선은 cell 경계 안쪽만 표시했습니다.']},
   {draw:inverter,alt:['One gate crosses p and n active strips. The two drain contacts meet at Y.','하나의 gate가 두 active 영역을 가로지르고 양쪽 drain이 Y에 연결된 모습'],
    caption:['Planar inverter, top view. A contacts the common gate. S and D indicate the roles at normal bias, not the pin order in the SPICE file. The squares mark contacts to the gate or diffusion. Wells and body contacts are omitted.','Planar inverter를 위에서 본 모습입니다. A는 두 소자의 공통 gate에 연결됩니다. S와 D는 SPICE 파일의 단자 순서가 아니라 실제 동작 전압을 기준으로 표시했습니다. 사각형은 gate나 diffusion에 연결된 contact입니다. Well과 body contact은 생략했습니다.']}
  ],
  title:['Can one square land on both cells?','두 cell에서 같은 위치에 사각형이 들어갈까요?'],
  lead:['Move the square along y = 1.2 µm. It must fit entirely inside a colored input pin.','y = 1.2 µm에서 사각형을 좌우로 옮겨 보세요. 사각형 전체가 색으로 표시한 input pin 안에 들어가야 합니다.'],
  controls:[['x','Center x','중심 x',.1,1.28,.005,.375,'µm'],['a','Square side','한 변의 길이',.04,.18,.01,.08,'µm']],
  render:({x,a},ko)=>{
    const {chart,list}=landing(x,a);
    return {charts:[chart],readout:list.length?list.join(', '):ko?'조건에 맞는 pin이 없습니다.':'No fit',
      note:ko?'빨간 테두리는 사각형이 어느 input pin에도 다 들어가지 않는다는 뜻입니다. 같은 좌표라도 cell이 바뀌면 다른 input에 연결될 수 있습니다.':'A red outline means no input pin fully contains the square. The same coordinates can reach a different input on the other cell.'};
  }
 },
 '12':{
  diagrams:[
   {draw:budgets,alt:['The 192 by 144 nm reference and a 240 by 120 nm cell with one extra column.','기준 cell은 192 × 144 nm이고, 한 열을 추가한 cell은 240 × 120 nm입니다.'],
    caption:['Y marks an output access point on a wiring layer, not a contact to the gate underneath. Moving Y one column right adds 48 nm of width. Losing a 24 nm track does not make up for it. The gray dashes in (b) mark the original top edge.','Y는 위쪽 배선 층에서 출력에 연결할 위치입니다. 바로 아래 gate와 연결된다는 뜻은 아닙니다. (b)의 회색 점선은 원래 cell의 위쪽 경계입니다. 높이는 24 nm 줄었지만 Y를 오른쪽으로 한 열 옮기면서 폭이 48 nm 늘어 전체 면적은 오히려 커졌습니다.']},
   {draw:arch,alt:['FinFET, gate-all-around nanosheet, inner-wall forksheet and CFET channel cross-sections.','FinFET, nanosheet, inner-wall forksheet, CFET의 channel 단면'],
    caption:['Sections perpendicular to current, not to scale. White denotes the gate dielectric. Count all four faces of each sheet in (b), but not the face against the insulating wall in (c). In (d) the nFET sits above the pFET.','전류 방향에 수직으로 자른 단면입니다. 흰색은 gate 절연막입니다. (b)에서는 gate가 각 sheet의 네 면을 모두 감싸지만 (c)에서는 절연벽에 닿는 면을 빼고 세어야 합니다. (d)는 pFET 위에 nFET을 쌓은 구조입니다. 실제 치수 비율과는 다릅니다.']}
  ],
  title:['Can a shorter cell take more area?','Cell 높이를 줄여도 면적은 더 커질 수 있을까요?'],
  lead:['Compare to the fixed 6 × 4 footprint. Can five columns beat it at five tracks?','기준은 6 track에 4열인 cell입니다. 5 track에 5열을 쓰면서도 면적을 줄일 수 있을까요?'],
  controls:[['t','Tracks','Track 수',4,7,1,5],['n','Columns','열 수',3,6,1,5],['cpp','Gate pitch','Gate pitch',38,52,1,48,'nm']],
  render:({t,n,cpp},ko)=>{
    const area=t*24*n*cpp,p=100*(area/27648-1);
    // Keep a shared origin and reference frame as the candidate changes.
    const x=142,scale=1.06,w=192*scale,h=144*scale,base=426,top=base-h,cy=base-t*24*scale;
    const body=left(x,27,'Reference (192 × 144 nm)')
     +floorGrid(x,43,6,4,48,scale)+right(x-16,125,'6 tracks',muted,19)+left(x,231,'Candidate ('+n*cpp+' × '+24*t+' nm)')
     +floorGrid(x,cy,t,n,cpp,scale,n>4)+right(x-16,cy+6+t*12*scale,t+' tracks',muted,19)
     +line(x+w,top,x+w,base,muted,2,'6 4')+line(x,top,x+w,top,muted,2,'6 4');
    return {charts:[svg(440,body)],readout:area+' nm²   ('+(p>0?'+':'')+p.toFixed(2)+'%)',
      note:ko?'두 cell은 같은 축척입니다. 점선은 기준 cell의 오른쪽과 위쪽 경계입니다.':'Both cells use the same scale. Dashed guides mark the right and top edges of the original outline.'};
  }
 },
 '13':{
  diagrams:[
   {draw:wire,alt:['Four wire sections modeled as series resistors and shunt capacitors. The final resistor charges two capacitors.','배선을 네 구간으로 나눈 RC 회로입니다. 마지막 저항을 통해 capacitor 두 개가 충전됩니다.'],
    caption:['The rising step releases the active-low request. Each section places its capacitance at the far end. The driver charges all five capacitors, but only the last section and the receiver draw charge through the orange resistor.','여기서는 쓰기 요청을 해제할 때처럼 Y의 전압이 올라가면서 배선이 충전됩니다. 각 구간의 capacitance는 구간 끝에 모았습니다. Driver는 capacitor 다섯 개를 모두 충전하지만 주황색 저항을 통해 충전되는 건 마지막 구간과 receiver뿐입니다.']},
   {draw:neighbors,alt:['The effective coupling load on wire A is zero, Cc or twice Cc for the three matched ramp intervals.','A와 B의 전압이 어떻게 변하느냐에 따라 A의 coupling load가 0, Cc, 2Cc로 달라집니다.'],
    caption:['A rises in all three plots. Compare the voltage on B (red dashes) during the shaded ramp. The numbers give the extra load on A due to coupling alone. In the first plot the two waveforms coincide.','세 그래프에서 A의 전압은 똑같이 올라갑니다. 음영 구간에서 B의 전압(빨간 점선)이 어떻게 달라지는지 비교해 보세요. 아래 숫자는 coupling 때문에 A에 추가되는 load입니다. 왼쪽에서는 두 파형이 정확히 겹칩니다.']}
  ],
  title:['Which 20% cut matters more?','어느 저항을 20% 줄이는 편이 더 유리할까요?'],
  lead:['The bars show each contribution to the Elmore moment in ps and in percent. The pale band spans 1 to 4 Ω/µm for the wire. Red marks equal savings, purple the difference at your length. The bottom scale magnifies small differences.','막대에는 Elmore moment에서 driver와 배선이 각각 차지하는 시간과 비율을 표시했습니다. 옅은 주황색 영역은 배선 저항을 1 Ω/µm부터 4 Ω/µm까지 바꿨을 때의 절감량 범위입니다. 빨간 점은 두 효과가 같아지는 지점이고 보라색 선은 선택한 길이에서의 차이입니다. 차이가 작을 때는 맨 아래 눈금을 보세요.'],
  controls:[['L','Wire length','배선 길이',20,600,5,100,'µm'],['d','Driver R','Driver 저항',200,600,20,400,'Ω'],['r','Wire R per length','단위 길이당 저항',1,4,.1,2,'Ω/µm']],
  render:({L,d,r},ko)=>{
    const driver=l=>d*(5+.2*l)/1000,wire=(l,rho=r)=>rho*l*(5+.1*l)/1000;
    const a=driver(L),b=wire(L),gap=.2*(b-a);
    // Positive root of 0.1r L² + (5r − 0.2d) L − 5d = 0, in µm.
    const k=.2*d-5*r,cross=(k+Math.sqrt(k*k+2*r*d))/(.2*r);
    // The same two terms on fixed 0-240 ps and 0-100% scales. On short
    // wires a nonzero term can be less than one pixel on the first scale.
    const segment=(y,scale)=>rect(20,y,520,23,'#edf2f6','none')
      +rect(20,y,a*scale,23,blue,'none')+rect(20+a*scale,y,b*scale,23,orange,'none');
    const body=left(18,30,'Moment at '+L+' µm',ink,21)+right(540,30,units(a+b,2)+' ps',ink,21)
     +segment(48,520/240)+left(20,95,'0 ps',muted)+right(540,95,'240 ps',muted)
     +segment(111,520/(a+b))+left(20,158,'0%',muted)+right(540,158,'100%',muted)
     +key(20,194,blue,'Driver: '+a.toFixed(2)+' ps')+key(301,194,orange,'Wire: '+b.toFixed(2)+' ps');
    // At 600 µm the maximum possible reductions are 15 and 31.2 ps.
    const visible=cross<=600;
    const driverCurve=curve(0,600,x=>.2*driver(x)),wireCurve=curve(0,600,x=>.2*wire(x));
    const chart=plot({x:[0,600],y:[0,32],yticks:[0,8,16,24,32],xticks:[0,100,200,300,400,500,600],
     xlabel:'Length (µm)',ylabel:'Time saved (ps)',height:388,
     series:[{points:[...curve(0,600,x=>.2*wire(x,4)),...curve(0,600,x=>.2*wire(x,1)).reverse()],closed:true,shade:'#fbe9d9',width:0},
       {name:'Driver −20%',color:blue,points:driverCurve},{name:'Wire −20%',color:orange,dash:'8 4',points:wireCurve},
       {points:[[L,0],[L,32]],color:muted,width:1.5,dash:'4 4'},
       {name:'Equal savings',points:visible?[[cross,0],[cross,.2*driver(cross)]]:[],color:red,width:2,dash:'5 4'},
       {name:'Gap at selection',points:[[L,.2*a],[L,.2*b]],color:violet,width:4}],
     dots:[...(visible?[{x:cross,y:.2*driver(cross),color:red,r:6}]:[]),
       {x:L,y:.2*a,color:blue},{x:L,y:.2*b,color:orange,ring:true,r:9}]});
    const compare=difference({label:'Time saved: wire − driver',value:gap,unit:'ps',span:30,gain:1200,digits:4,
      negative:'Driver saves more',positive:'Wire saves more'});
    const verdict=Math.abs(gap)<1e-9?(ko?'어느 저항을 줄여도 효과가 같습니다.':'Both cuts save the same time.'):
      gap>0?(ko?'배선 저항을 줄이는 편이 더 유리합니다.':'Cutting wire resistance saves more time.'):
      (ko?'Driver 저항을 줄이는 편이 더 유리합니다.':'Cutting driver resistance saves more time.');
    return {charts:[svg(212,body),chart,compare],
     readout:(ko?'Elmore moment 감소량':'Reduction in Elmore moment')+'\nDriver: '+units(.2*a,4)+' ps, Wire: '+units(.2*b,4)+' ps',
     note:verdict+(ko?' 두 효과가 같아지는 길이는 약 '+cross.toFixed(2)+' µm입니다.':' The two cuts break even at about '+cross.toFixed(2)+' µm.')+
      (cross>600?(ko?' 그래프에 표시한 600 µm보다 깁니다.':' This is beyond the 600 µm range shown.'):'')};
  }
 },
 '14':{
  diagrams:[
   {draw:scope,alt:['Rising input and falling output at 0.8 V with both crossings at 0.4 V','입력이 0.8 V까지 상승하고 출력이 하강할 때 두 파형이 0.4 V를 지나는 시점'],
    caption:['ngspice 47: 20 ps input ramp, 12 ps input slew and 5 fF load. The red segment joins the 0.4 V crossings. Measure each slew between 0.16 V and 0.64 V.','ngspice 47에서 20 ps 동안 입력 전압을 올리고 출력에 5 fF를 연결했습니다. 빨간 선은 두 파형이 0.4 V를 지나는 시점을 잇습니다. Slew는 0.16 V와 0.64 V 사이에서 재므로 입력 slew는 12 ps입니다.']},
   {draw:heat,alt:['Simulated delay increases across a seven-by-seven slew and load grid','입력 slew와 출력 load를 바꿔 가며 구한 7 × 7 delay 표'],
    caption:['Falling delay in ps at each simulated point. The outline marks the four values surrounding the 15 ps, 6 fF query.','각 조건에서 출력이 하강할 때의 delay입니다. 단위는 ps입니다. 테두리 안에 있는 네 값으로 15 ps, 6 fF에서의 delay를 계산합니다.']}
  ],
  title:['Interpolate between simulated points','표에 없는 조건에서 delay와 slew 구하기'],
  lead:['Choose a load and input slew. The curves join simulated load columns at the selected slew. The markers give both timing quantities at the query.','Load와 입력 slew를 바꿔 보세요. 선택한 slew에서 각 load에 해당하는 값을 선으로 이었습니다. 두 점은 선택한 조건의 delay와 출력 slew입니다.'],
  controls:[['s','Input slew','입력 slew',3,36,.5,15,'ps'],['c','Output load','출력 load',1,14,.1,6,'fF']],
  render:({s,c},ko)=>{
    const d=lut(dtab,s,c),t=lut(stab,s,c);
    const chart=plot({x:[0,15],y:[0,56],xlabel:'Output load (fF)',ylabel:'Time (ps)',series:[
      {points:loads.map(v=>[v,lut(dtab,s,v)]),color:blue,name:'Delay',dots:true},
      {points:loads.map(v=>[v,lut(stab,s,v)]),color:orange,dash:'7 4',name:'Output slew',dots:true},
      {points:[[c,0],[c,56]],color:muted,width:1.6,dash:'5 4'}],
      dots:[{x:c,y:d,r:6,color:blue},{x:c,y:t,r:10,ring:true,color:orange}]});
    return {charts:[chart,weights(s,c)],readout:'Delay '+(d+1e-10).toFixed(4)+' ps, Slew '+(t+1e-10).toFixed(4)+' ps',
     note:ko?'입력 slew를 바꾸면 곡선이 달라집니다. Load가 크면 입력 slew를 바꿔도 출력 slew가 거의 그대로입니다.':'Vary input slew to change the curves. At large loads the output slew barely depends on the input slew here.'};
  }
 },
 '15':{
  diagrams:[
   {draw:registers,alt:['Two registers share a clock source but have different arrival times','같은 clock이 두 register에 서로 다른 시각에 도착하는 회로'],
    caption:['The same clock edge reaches launch at 0 ps and capture at 20 ps. Shading marks the difference. Data can leave the first Q only after its clock-to-Q delay.','같은 clock edge가 왼쪽 register에는 0 ps에, 오른쪽 register에는 20 ps에 도착합니다. 음영은 두 도착 시각 사이의 간격입니다. 왼쪽 Q에 새 값이 나타나려면 clock-to-Q delay만큼 더 기다려야 합니다.']},
   {draw:()=>timeline(300,20),alt:['B in orange arrives at 40 ps and A in blue at 295 ps, outside the allowed interval of 45 to 275 ps.','주황색 B는 40 ps, 파란색 A는 295 ps에 도착해 둘 다 허용 범위인 45~275 ps를 벗어납니다.'],
    caption:['Read each end tick against its limit. The earliest change via B arrives 5 ps before the hold limit. The latest result via A arrives 20 ps after the setup deadline.','선 끝의 세로 눈금과 점선을 비교해 보세요. B를 거친 신호는 hold 조건에서 허용하는 시각보다 5 ps 일찍 도착할 수 있고, A를 거친 신호는 setup 마감 시각보다 20 ps 늦게 도착할 수 있습니다.']}
  ],
  title:['Can clock skew rescue both checks?','Clock skew를 조절해 두 조건을 모두 만족시킬 수 있을까요?'],
  lead:['First change only the period. Then shift both capture edges by varying skew. Aim for two nonnegative slacks.','먼저 주기만 바꿔 보세요. 이번에는 skew를 조절해 두 capture edge를 함께 옮겨 보세요. 두 slack이 모두 0 이상이어야 합니다.'],
  controls:[['T','Period','주기',250,400,1,300,'ps'],['s','Skew','Skew',0,40,1,20,'ps']],
  render:({T,s},ko)=>{
    const setup=T+s-340,hold=15-s;
    return {charts:[feasibility(T,s),timeline(T,s)],readout:'Setup '+setup+' ps, Hold '+hold+' ps',
     note:ko?'주기를 늘리면 setup slack만 늘어납니다. Skew를 1 ps 늘리면 setup slack은 1 ps 늘지만 hold slack은 1 ps 줄어듭니다. 파란 선 위쪽과 보라색 선 왼쪽이 겹치는 영역에서는 두 조건을 모두 만족합니다. 경계도 포함됩니다.':'A longer period improves only setup slack. Adding 1 ps of skew buys 1 ps of setup slack but costs 1 ps of hold slack. Both checks pass on or above the blue line and on or left of the violet line.'};
  }
 },
 '16':{
  diagrams:[
   {draw:logic,alt:['NAND U1 feeds inverter U2, then a D flip-flop. Below, routes join the same pins in a placement row.','NAND U1의 출력이 inverter U2를 거쳐 D flip-flop으로 전달됩니다. 아래는 같은 pin을 배선으로 연결한 모습입니다.'],
    caption:['The two inversions cancel. The register samples the AND of a and b. Follow U1/Y to U2/A in both views. In (b) only the internal routes are shown. The small black squares mark vias between layers.','U1과 U2에서 두 번 반전되므로 register의 D에는 a와 b의 AND 결과가 들어갑니다. 두 그림에서 U1의 Y와 U2의 A를 잇는 선을 따라가 보세요. 아래쪽에는 내부 신호 두 개에 해당하는 pin과 배선만 표시했습니다. 검은 사각형은 두 metal layer를 잇는 via입니다.']},
   {draw:tree,alt:['Two clock buffers each drive two registers. Two signal routes detour around a macro.','두 clock buffer가 각각 register 두 개에 연결되고, 신호 배선 두 개는 macro를 우회합니다.'],
    caption:['The same clock fans out to four flip-flops. In the separate routing example, each pair of pins lies on one track, but a fixed macro blocks both direct connections. The plan view omits layer changes.','왼쪽에서는 같은 clock을 flip-flop 네 개에 전달합니다. 오른쪽의 배선 예에서 같은 색 pin끼리는 같은 track 위에 있지만, 가운데 macro가 가로막고 있어 위나 아래로 돌아가야 합니다. 배선이 어느 layer를 지나는지는 생략했습니다.']}
  ],
  title:['Are there enough tracks for every net?','배선을 모두 놓을 만큼 track이 충분한가요?'],
  lead:['Each net must cross the dashed line once. Each colored bar at right is a net. Gray marks are spare tracks, and the black line marks capacity. Keep utilization fixed and raise the area saving to 10%.','각 net은 세로 점선을 한 번씩 지나야 합니다. 오른쪽의 주황색과 빨간색 막대는 각각 net 하나입니다. 회색은 빈 track이고, 검은 선은 사용 가능한 track 수를 나타냅니다. Utilization을 고정하고 cell 면적을 10% 줄여 보세요.'],
  controls:[['a','Cell area saved','Cell 면적 감소율',0,30,1,0,'%'],['u','Utilization','Utilization',40,85,1,60,'%'],['n','Required nets','필요한 net 수',10,22,1,17]],
  render:({a,u,n},ko)=>{
    const {chart,capacity,side}=cut(a,u,n),ok=capacity>=n;
    return {charts:[chart],readout:(ko?'Core 면적 ':'Core area ')+units(side**2,1)+' µm², '+(ko?'사용 가능 ':'Available ')+capacity,
      note:ok?(ko?'이 단면에서는 track 수가 충분합니다. 모든 pin까지 연결할 수 있는지는 별도로 확인해야 합니다.':'This cut has enough tracks. It does not guarantee pin access.'):
      (ko?'이 단면에서 track이 '+(n-capacity)+'개 부족합니다.':'Missing tracks at this cut: '+(n-capacity)+'.')};
  }
 },
 '17':{
  diagrams:[
   {draw:routes,alt:['Two paths share a final wire. Adding 5 ps there changes the early and late arrivals at D to 45 and 300 ps.','경로 A와 B의 공통 배선에 5 ps를 더하면 D에 가장 일찍 도착하는 시각은 45 ps, 가장 늦게 도착하는 시각은 300 ps가 됩니다.'],
    caption:['With U at size 1, A sets the latest arrival and B the earliest. Adding 5 ps on the shared wire just meets hold but makes setup worse. Sizing U instead also changes the load on its driver.','U의 크기가 1일 때 D에는 B의 신호가 가장 먼저, A의 신호가 가장 늦게 도착합니다. 공통 배선에서 5 ps를 더 지연시키면 hold는 간신히 만족하지만 setup은 더 나빠집니다. 대신 U를 키우면 바로 앞 driver의 load도 커집니다.']},
   {draw:buffer,alt:['One buffer on path B moves its earliest arrival from 40 to 48 ps and its latest from 230 to 246 ps.','B에 buffer 하나를 넣으면 가장 이른 도착 시각은 40 ps에서 48 ps로, 가장 늦은 도착 시각은 230 ps에서 246 ps로 바뀝니다.'],
    caption:['Times are for signals reaching D through B. The triangle is a non-inverting buffer. In this model the delay of the shared logic is fixed, so the buffer does not affect timing on A.','B를 거쳐 D에 도착하는 시각을 비교했습니다. 삼각형은 신호를 반전하지 않는 buffer입니다. 이 예에서는 공통 logic의 delay가 일정하다고 가정하므로 B에 넣은 buffer는 A의 timing에 영향을 주지 않습니다.']}
  ],
  title:['Repair both paths at 300 ps','300 ps 주기에서 두 경로의 timing 맞추기'],
  lead:['Pick a size for U and add buffers to B. The dashed line marks the setup deadline. Turn on stress (1) and compare the slacks with the difference between the two late arrivals below.','U의 크기와 B의 buffer 수를 바꿔 보세요. 점선은 setup을 만족하려면 언제까지 신호가 도착해야 하는지 나타냅니다. Stress를 1로 바꾸고 두 slack과 맨 아래 그래프를 함께 보세요. 두 경로의 도착 시각 차이도 달라지나요?'],
  controls:[['x','Size of U','U 크기',1,4,1,2],['m','Buffers on B','B의 buffer 수',0,4,1,1],['q','Stress (0 / 1)','Stress (0 / 1)',0,1,1,0]],
  render:({x,m,q},ko)=>{
    const a=u=>195+20*(u-1)+100/u+12*q,b=230+16*m+12*q,setup=275-Math.max(a(x),b),hold=40+8*m-4*q-45;
    const graph=plot({x:[.8,4.2],y:[230,310],xlabel:'Size of U',ylabel:'Late arrival (ps)',xticks:[1,2,3,4],
      series:[{points:[1,2,3,4].map(u=>[u,a(u)]),name:'A',color:blue,dots:true},
       {points:[[.8,b],[4.2,b]],name:'B',color:orange},{points:[[.8,275],[4.2,275]],name:'Deadline',color:red,dash:'5 4'},
       {points:[[x,230],[x,310]],color:muted,width:1.7,dash:'3 4'}],
      dots:[{x,y:a(x),r:6,color:blue},{x,y:b,r:10,color:orange,ring:true}]});
    // Fixed scale for all 40 designs: the most negative setup slack is −32 ps.
    const X=v=>274+5*v;
    let bars=left(15,25,'Slack (ps)')+right(545,25,'Negative = violation',muted,17);
    for(const tick of [-30,-15,0,15,30]){
      bars+=line(X(tick),37,X(tick),122,tick?grid:ink,tick?1.3:2)
       +text(X(tick),145,tick>0?'+'+tick:tick,17,muted);
    }
    for(const [i,v] of [setup,hold].entries()){
      const y=47+i*45, color=v<0?red:blue;
      bars+=right(88,y+17,i?'Hold':'Setup')+rect(X(Math.min(0,v)),y,Math.abs(v*5),22,color,'none',2)
       +right(545,y+17,(v>0?'+':'')+units(v,2)+' ps',color);
    }
    const gap=b-a(x),late=gap>0?'B':'A';
    const compare=difference({label:'Late arrival: B − A',value:gap,unit:'ps',span:70,digits:2,
      negative:'A arrives later',positive:'B arrives later'});
    return {charts:[graph,svg(157,bars),compare],readout:'Setup '+units(setup,2)+' ps, Hold '+hold+' ps\nA: '+units(a(x),2)+' ps, B: '+b+' ps',
     note:ko?'경로 '+late+'에서 신호가 더 늦게 도착하므로 이 경로가 setup slack을 결정합니다. Stress를 켜면 두 경로 모두 12 ps씩 늦어져 두 도착 시각의 차이는 그대로입니다. 추가 면적은 '+(x-1+m)+' 단위입니다.':
      'Path '+late+' arrives later and sets the setup slack. Stress delays both late arrivals by 12 ps, leaving their difference unchanged. Added area: '+(x-1+m)+' units.'};
  }
 }
 };
};
