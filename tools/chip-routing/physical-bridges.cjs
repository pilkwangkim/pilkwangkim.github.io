'use strict';
// Run: node tools/chip-routing/physical-bridges.cjs
const { writeFileSync } = require('node:fs');
const { resolve } = require('node:path');
const assert = require('node:assert/strict');
const { svg, text, line, arrow, poly, rect, path, circle } = require('../dtco/graphics.cjs')();
const dest = resolve(__dirname, '../../assets/img/posts/chip-routing');
const blue = '#155997', orange = '#b34e13', ink = '#162e43', red = '#ad2949';
const muted = '#465e71', light = '#e8eff5', grey = '#c8d5de', white = '#fff';
const label = (x,y,s,c=ink,size=22,a='middle') => text(x,y,s,size,c,a,700);
const fill = (x,y,w,h,c) => rect(x,y,w,h,c,'none');
const save = (name,h,title,scene) => writeFileSync(resolve(dest,name+'.svg'),
  svg(h,'<title>'+title+'</title>'+scene).replaceAll('><','>\n<')+'\n');

// Section through the length of M1, perpendicular to M2. Keep horizontal
// coordinates identical in both projections. The vertical scale is schematic.
{
  const metal = 200, width = 48, via = 22, y = 111;
  const z2 = 225, z1 = 303, depth = 30;
  assert(via < width && z1 > z2 + depth);
  let s = '<defs><pattern id="m2" width="9" height="9" patternUnits="userSpaceOnUse">'+
    fill(0,0,9,9,'#ffebd6')+path('M-3 3L3 -3 M0 9L9 0 M6 12L12 6',orange,2)+
    '</pattern></defs>';
  const upper = (x,y,w,h) => rect(x+1,y+1,w-2,h-2,'url(#m2)',orange,0,2);
  for (const [cx,cut,connected] of [[144,'A',false],[416,'B',true]]) {
    const left=cx-metal/2, right=cx+metal/2;
    s+=label(cx,31,connected?'(b) With via':'(a) No via');
    s+=fill(left,y-width/2,metal,width,blue);
    s+=upper(cx-width/2,y-61,width,122);
    if(connected) s+=rect(cx-via/2,y-via/2,via,via,ink,white,0,1.5);
    s+=label(cx-68,y-36,'M1',blue)+label(cx+65,y-36,'M2',orange);
    // A cutting plane, not an additional piece of metal.
    s+=line(left-6,y,right+6,y,white,3.8,'11 6 3 6');
    s+=line(left-6,y,right+6,y,ink,1.9,'11 6 3 6');
    s+=label(left-19,y+7,cut)+label(right+21,y+7,cut+'′');
    for (const side of [-1,1]) {
      const x=cx+side*width/2;
      s+=line(x,y+61,x,188,grey,1.6,'5 4')+line(x,211,x,z2,grey,1.6,'5 4');
    }
    s+=label(cx,208,cut+'-'+cut+'′',muted);
    s+=fill(left,z2,metal,z1+depth-z2,light);
    s+=upper(cx-width/2,z2,width,depth);
    s+=label(cx+66,z2+23,'M2',orange);
    s+=fill(left,z1,metal,depth,blue)+label(cx,z1+23,'M1',white);
    if(connected) {
      s+=fill(cx-via/2,z2+depth,via,z1-z2-depth,ink);
      s+=line(cx+via/2,279,cx+36,279,ink,2)+label(cx+62,286,'Via');
    } else {
      s+=label(cx,286,'Dielectric',muted);
    }
    s+=label(cx,369,connected?'Connected':'Isolated');
  }
  save('layer-cut',386,'Plan views and vertical sections through a crossing with and without a via',s);
}

// Both registers see the same rising edges; no uncertainty. The axis break
// omits the middle of the cycle. All times near capture use one linear scale.
{
  const period=485, setup=25, deadline=period-setup, arrival=475;
  const t0=112, X=t=>470+8*(t-period);
  const cap=X(period), req=X(deadline), hit=X(arrival);
  assert.equal(cap-req,8*setup);
  assert.equal(hit-req,8*15);
  let s='';
  for (const [x,title] of [[116,'Launch'],[444,'Capture']]) {
    s+=label(x,29,title);
    s+=rect(x-52,44,104,80,'#f0f5f8',ink,0,2);
    s+=label(x-33,85,'D',x===444?blue:ink);
    s+=label(x+33,85,'Q',x===116?blue:ink);
    s+=poly([[x-11,124],[x,110],[x+11,124]],orange,2.7);
    s+=line(x,124,x,154,orange,3);
  }
  s+=line(22,77,64,77,muted,2.7)+line(496,77,538,77,muted,2.7);
  s+=line(168,77,218,77,blue,4);
  s+=path('M218 55L257 77L218 99Z',blue,3,white);
  s+=arrow(257,77,392,77,blue,4);
  s+=label(237,40,'Buffer',blue,21)+label(323,63,'Wire',blue,21);
  s+=label(43,161,'CLK',orange)+line(73,154,444,154,orange,3)+circle(116,154,4.6,orange);
  s+=text(280,144,'Zero skew',21,muted);
  s+=line(18,180,542,180,grey,1.5);

  s+=fill(req,235,cap-req,131,'#fff0de');
  s+=label((req+cap)/2,209,'Setup: '+setup+' ps',orange);
  s+=arrow((req+cap)/2,224,req,224,orange,2)+arrow((req+cap)/2,224,cap,224,orange,2);
  s+=line(req,217,req,370,muted,2,'5 4')+line(cap,217,cap,370,muted,2,'5 4');
  s+=label(hit,307,'Arrival',red,20);
  s+=line(hit,311,hit,370,red,2,'5 4');
  s+=line(t0,240,t0,370,grey,2,'5 4');
  s+=label(43,274,'CLK',orange)+label(43,345,'D',blue);
  s+=poly([[83,284],[t0,284],[t0,250],[151,250]],orange,4);
  s+=poly([[181,284],[cap,284],[cap,250],[539,250]],orange,4);
  s+=line(83,353,151,353,blue,4)+poly([[181,353],[hit,353],[hit,321],[539,321]],blue,4);
  for(const y of [269,353]){
    for(const x of [161,171])s+=line(x-4,y+12,x+4,y-12,muted,2.6);
  }
  s+=label(43,395,'ps',muted,21);
  for(const [x,t,c] of [[t0,0,ink],[req,deadline,ink],[hit,arrival,red],[cap,period,ink]]){
    s+=label(x,395,t,c);
  }
  s+=label(req-10,323,'Deadline',ink,20,'end');
  s+=arrow(req-89,330,req-2,330,muted,1.9);
  s+=label(280,437,'Setup slack: '+deadline+' − '+arrival+' = −'+(arrival-deadline)+' ps',red,23);
  save('timing',456,'A change at D arrives 15 ps after the setup deadline',s);
}

// An initially discharged lumped capacitor driven through one resistance.
// The threshold markers and their labels come from the same step response.
{
  const R=500, C=20; // ohm, fF
  const tau=R*C/1000, half=tau*Math.LN2; // ps
  const voltage=t=>-Math.expm1(-t/tau);
  assert.equal(tau,10);
  assert(Math.abs(voltage(half)-0.5)<1e-12);
  const ground=(x,y)=>[32,21,10].map((w,i)=>line(x-w/2,y+6*i,x+w/2,y+6*i,ink,2.5)).join('');
  let s=label(235,32,'R = '+R+' Ω');
  s+=line(99,56,175,56,ink,3)+poly([[175,56],[181,56],[188,45],[202,67],[216,45],[230,67],
    [244,45],[258,67],[272,45],[286,67],[293,56],[299,56]],ink,2.7);
  s+=line(299,56,467,56,ink,3);
  s+=line(99,56,99,80,ink,3)+circle(99,104,24,white,ink,2.5);
  s+=poly([[83,114],[98,114],[98,94],[115,94]],orange,3.5);
  s+=label(141,111,'0 → V₀ at 0 ps',orange,21,'start');
  s+=line(99,128,99,149,ink,3)+ground(99,149);
  s+=label(41,111,'In',orange)+line(361,56,361,101,ink,3)+circle(361,56,5);
  s+=line(338,101,384,101,blue,3)+line(338,112,384,112,blue,3);
  s+=line(361,112,361,149,ink,3)+ground(361,149);
  s+=label(399,114,'C = '+C+' fF',ink,22,'start')+circle(467,56,6,white,blue,3);
  s+=label(485,63,'Out',blue,22,'start');
  s+=line(21,179,539,179,grey,1.5);

  const X=t=>70+t*15, Y=v=>450-v*208;
  s+=label(21,214,'V / V₀',ink,23,'start');
  s+=line(273,206,319,206,orange,3.5,'9 5')+label(330,214,'In',orange,22,'start');
  s+=line(396,206,442,206,blue,4)+label(454,214,'Out',blue,22,'start');
  for(const v of [0,0.5,1]){
    s+=line(X(0)-6,Y(v),X(30),Y(v),v===0?ink:grey,v===0?2:1.5);
    s+=label(52,Y(v)+7,v,muted,21,'end');
  }
  for(let t=0;t<=30;t+=5) {
    s+=line(X(t),Y(0),X(t),Y(0)+6,ink,2)+label(X(t),Y(0)+31,t,muted,21);
  }
  s+=line(X(0),Y(0),X(0),Y(1),grey,1.5);
  s+=poly([[X(0),Y(0)],[X(0),Y(1)],[X(30),Y(1)]],orange,3.5,'9 5');
  s+=poly(Array.from({length:301},(_,i)=>[X(i/10),Y(voltage(i/10))]),blue,4);
  for(const t of [half,tau]){
    const x=X(t),y=Y(voltage(t));
    s+=line(x,y,x,Y(0),muted,1.8,'5 4')+line(x,y,286,y,muted,1.8);
    s+=circle(x,y,6,blue,white,2);
    s+=label(294,y+7,t===half?'50% at '+t.toFixed(2)+' ps':(voltage(t)*100).toFixed(1)+'% at '+tau+' ps',ink,21,'start');
  }
  s+=label(294,409,'τ = RC = '+tau+' ps',blue,23,'start');
  s+=label(295,516,'Time (ps)',ink,22);
  save('rc-step',533,'RC charging: half voltage at 6.93 ps, one time constant at 10 ps',s);
}
