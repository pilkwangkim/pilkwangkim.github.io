'use strict';
// The diagrams use the units of the opening puzzle and of lab 3.
const { writeFileSync } = require('node:fs');
const { resolve } = require('node:path');
const assert = require('node:assert/strict');
const { svg, text, line, rect, circle, poly, arrow } = require('../dtco/graphics.cjs')();
const ink='#162e43', blue='#155997', teal='#13695f', orange='#b34e13', grey='#869bac', muted='#465e71';
const label=(x,y,s,col=ink,align='middle',size=22)=>text(x,y,s,size,col,align,650);
function save(name,h,title,body){
  const output=svg(h,'<title>'+title+'</title>'+body).replaceAll('><','>\n<');
  writeFileSync(resolve(__dirname,'../../assets/img/posts/chip-routing',name+'.svg'),output+'\n');
}

// The unused B arms do not lead to A2. Show both candidates before the next pop.
{
  const pitch=89, xy=([x,y])=>[57+pitch*x,223-pitch*y];
  const row=[0,1,2,3,4,5].map(x=>[x,0]);
  const top=[[1,0],[1,1],[1,2],[2,2],[3,2],[4,2],[4,1],[4,0]];
  let b=poly(row.map(xy),grey,4)+poly(top.map(xy),grey,4);
  for(const p of [...row,...top.slice(1,-1)]) b+=circle(...xy(p),6,'white',muted,3);
  b+=line(...xy(row[0]),...xy(row[1]),ink,8);
  for(const [p,name] of [[row[0],'A1'],[row[5],'A2']]){
    const [x,y]=xy(p);
    b+=circle(x,y,24,ink)+label(x,y+8,name,'white');
  }
  b+=arrow(146,223,146,158,teal,5)+arrow(146,223,211,223,blue,5)
    +circle(146,223,9,ink)+label(146,265,'X')+label(324,265,'V')+label(413,265,'Y');
  for(const [p,name,c,f] of [[row[2],'U',blue,5],[top[1],'L',teal,7]]){
    const [x,y]=xy(p),g=2,h=5-p[0]+p[1];
    assert.equal(g+h,f);
    b+=circle(x,y,21,c)+label(x,y+8,name,'white');
    const dy=name==='U'?-40:7;
    b+=label(x+(name==='U'?0:42),y+dy,'f = '+g+' + '+h+' = '+f,c,name==='U'?'middle':'start');
  }
  save('priority',282,'After A1 to X: U or L?',b);
}

// Show only the n1 pins. Their centers have the same 4 : 3 span as the lab.
{
  const pitch=69, xA=142,xB=xA+4*pitch,xC=(xA+xB)/2,yC=88,yA=yC+3*pitch;
  let b='';
  for(const [x,y,w,h,t] of [[16,249,136,92,'u1  AND2'],[408,249,136,92,'u2  OR2'],[212,14,136,84,'u3  OR2']]){
    b+=rect(x,y,w,h,'#edf3f7',grey,0,2)+label(x+w/2,y+31,t);
  }
  b+=line(xA,yA,xB,yA,blue,10)+line(xC,yC,xC,yA,blue,10)
    +circle(xC,yA,10,blue)+label(xC-19,206,'n1',blue,'end',24);
  for(const [x,y] of [[xA,yA],[xB,yA],[xC,yC]]) b+=rect(x-10,y-10,20,20,ink,'none');
  b+=label(xA-21,yA+8,'Z',ink,'end')+label(xB+21,yA+8,'A',ink,'start')+label(xC,68,'A')
    +label(xA,224,'A = u1.Z',blue)+label(xB,224,'B = u2.A',blue)+label(xC+21,142,'C = u3.A',blue,'start');
  save('fanout',357,'One output pin drives two inputs on net n1',b);
}

// Two ways to account for the same bill at the optimum.
{
  const p=5,a=Math.min(5+p,9),b=Math.min(5+p,13);
  const lower=a+b-p;
  assert.deepEqual([a,b,lower],[9,10,14]);
  const X=v=>42+25*v;
  let s='<defs><pattern id="fee" width="8" height="8" patternUnits="userSpaceOnUse">'+
    rect(0,0,8,8,'#fff0de','none')+line(0,8,8,0,'#e2b987',1.8)+'</pattern></defs>';
  s+=label(42,34,'Cheapest bills at p = 5',ink,'start')
    +rect(X(0),56,X(a)-X(0),54,'#dfedf9',blue)
    +rect(X(a),56,X(a+b)-X(a),54,'#fff0de',orange)
    +label(X(a/2),91,'A: 9',blue)+label(X(a+b/2),91,'B: 5 + 5 = 10',orange);
  s+=line(X(a),111,X(a),175,grey,1.8,'5 4')+line(X(lower),111,X(lower),175,grey,1.8,'5 4')
    +label(X(9)+11,151,'B wire',orange,'start',20)+label(X(14)+12,151,'U-V toll',orange,'start',20);
  s+=rect(X(0),176,X(lower)-X(0),54,'#d9f1ec',teal)
    +rect(X(lower),176,X(a+b)-X(lower),54,'url(#fee)',orange)
    +label(X(7),211,'Wire: 9 + 5 = 14',teal)+label(X(16.5),211,'5',ink);
  for(const n of [0,9,14,19]) s+=line(X(n),233,X(n),243,muted,2)+label(X(n),268,n,muted);
  save('toll',285,'The cheapest joint bill is 19. At most 5 can be a toll.',s);
}

// Medium: cumulative times rounded in the final max-delay report. Keep the
// clock path, register and downstream logic to scale, not individual gates.
{
  const X=t=>36+t, clk=52,q=159,end=412,period=485,reserved=97,due=period-reserved;
  assert.equal(due-end,-24);
  let b=label(36,34,'Medium: register to output',ink,'start');
  for(const [t,name,y,align] of [[clk,'CK: 52',70,'middle'],[q,'Q: 159',70,'middle'],[end,'Port: 412 ps',70,'middle']]){
    b+=label(X(t),y,name,muted,align,21)+line(X(t),y+8,X(t),98,muted,2);
  }
  for(const [a,z,c] of [[0,clk,orange],[clk,q,teal],[q,end,blue]]){
    b+=rect(X(a),98,z-a,37,c,'#fff',0,1);
  }
  b+=label(X((q+end)/2),124,'Logic + wires','white','middle',20);
  b+=rect(X(0),170,due,37,'#dfedf9',blue)
    +rect(X(due),170,reserved,37,'#fff0de',orange)
    +label(X(due/2),196,'Available: 388 ps',blue)
    +label(X((due+period)/2),196,'97 ps',orange)
    +rect(X(due),98,end-due,37,'#ad2949','none')
    +line(X(due),87,X(due),218,'#ad2949',2.5,'5 4')
    +line(X(end),135,X(end),164,muted,1.6,'4 3')
    +label(X(0),244,'0',muted)+label(X(due)-6,244,'388',ink,'end')
    +label(X(period)+9,244,'485 ps',muted,'end')
    +label(280,290,'Slack ≈ 388 − 412 = −24 ps','#ad2949');
  save('output-budget',310,'Medium output deadline and rounded arrival times in ps',b);
}
