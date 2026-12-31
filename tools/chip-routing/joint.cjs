'use strict';
// node tools/chip-routing/joint.cjs
const { writeFileSync } = require('node:fs');
const { resolve } = require('node:path');
const assert = require('node:assert/strict');
const { svg, text, line, circle, poly, path } = require('../dtco/graphics.cjs')();
const blue='#155997', orange='#b34e13', red='#ad2949', ink='#162e43';
const grey='#8297a7', muted='#465e71', grid='#d2dde6', white='#fff';
const label=(x,y,s,color=ink,size=23,align='middle')=>text(x,y,s,size,color,align,700);

// Same vertex names, unit lengths and undirected edges as routing_lab.py.
const xy={
  A1:[0,2], X:[1,2], U:[2,2], V:[3,2], Y:[4,2], A2:[5,2],
  L:[1,3], P:[1,4], Q:[2,4], R:[3,4], S:[4,4], T:[4,3],
  B1:[2,0], a:[2,1], b:[3,1], B2:[3,0]
};
const straight='A1 X U V Y A2'.split(' '), around='A1 X L P Q R S T Y A2'.split(' ');
const prefix=['B1','a','U'], suffix=['U','V','b','B2'];
const segments=route=>route.slice(1).map((v,i)=>[route[i],v]);
const key=([a,b])=>[a,b].sort().join(':');
const wires=[straight,around,prefix,suffix];
const edges=new Map(wires.flatMap(segments).map(e=>[key(e),e]));
assert.equal(edges.size,16);
for (const [a,b] of edges.values()) {
  assert.equal(xy[a].reduce((s,x,i)=>s+Math.abs(x-xy[b][i]),0),1);
}
// The lower bound ignores occupied edges; actual reachability does not.
function distance(occupied) {
  const d=new Map([['U',0]]);
  for (const [u,k] of d) {
    for (const [e,[a,b]] of edges) {
      if (occupied.has(e) || (a!==u && b!==u)) continue;
      const v=a===u?b:a;
      if (!d.has(v)) d.set(v,k+1);
    }
  }
  return d.get('B2')??Infinity;
}
const h=distance(new Set());
assert.equal(h,3);

function panel(route,top) {
  const pos=v=>[34+58*xy[v][0],top+23+58*(4-xy[v][1])];
  const occupied=new Set([route,prefix].flatMap(segments).map(key));
  const g=occupied.size, remaining=distance(occupied), stuck=remaining===Infinity;
  assert.deepEqual([g,remaining],route===straight?[7,Infinity]:[11,3]);
  let body='';
  const finish=new Set(segments(suffix).map(key));
  for (const [e,[a,b]] of edges) {
    if (stuck || !finish.has(e)) body+=line(...pos(a),...pos(b),grey,3.6);
  }
  body+=poly(route.map(pos),blue,9)+poly(prefix.map(pos),orange,9);
  if (!stuck) {
    assert.equal(suffix.length-1,remaining);
    assert.ok(segments(suffix).every(e=>!occupied.has(key(e))));
    // Four dashes per grid interval, centered between the vertex labels.
    body+='<g stroke-dashoffset="11.75">'+poly(suffix.map(pos),orange,6,'9 5.5')+'</g>';
  }
  for (const v of Object.keys(xy)) {
    const [x,y]=pos(v);
    if (v.startsWith('A')) {
      body+=circle(x,y,22,blue)+label(x,y+8,v,white,22);
    } else if (v.startsWith('B')) {
      body+=path('M'+x+' '+(y-28)+'l25 28 -25 28 -25 -28Z',orange,1,orange);
      body+=label(x,y+7.5,v,white,21);
    } else if (['X','U','V','Y'].includes(v)) {
      const tip=v==='U';
      body+=circle(x,y,17,white,tip?orange:muted,tip?4:2)+label(x,y+8,v,tip?orange:ink);
    } else {
      body+=circle(x,y,5,white,muted,2.5);
    }
  }
  const note=(y,s,c=ink)=>label(374,top+y,s,c,24,'start');
  body+=note(60,route===straight?'A straight':'A detours',blue);
  body+=note(108,'g = '+(route.length-1)+' + '+(prefix.length-1)+' = '+g);
  body+=note(147,'h = '+h,muted);
  body+=note(186,'f = '+(g+h));
  body+=note(234,stuck?'No exit at U':remaining+' steps left',stuck?red:orange);
  return body;
}
const title='<title>B at U: A’s straight route blocks both exits, but its detour leaves a three-step finish.</title>';
const body=panel(straight,0)+line(13,298,547,298,grid,2)+panel(around,298);
writeFileSync(resolve(__dirname,'../../assets/img/posts/chip-routing/joint.svg'),
  svg(596,title+body).replaceAll('><','>\n<')+'\n');

// Three copies of X-U-V-Y, joined by one edge each. The lower terminals
// are three distinct nets, not additional pins on a single net.
function chain(high,top) {
  const pt=(x,y)=>[33+38*x,top+13+38*y];
  const a=[pt(0,2)], vertices=[], nets=['B','C','D'];
  let out='';
  for (const [j,upper] of high.entries()) {
    const x=1+j*4, at=v=>pt(x+xy[v][0]-1,4-xy[v][1]);
    const routes=[straight,around].map(r=>r.slice(1,-1).map(at));
    for (const r of routes) out+=poly(r,grey,3);
    for (const v of Object.keys(xy)) {
      if (!v.startsWith('A') && !v.startsWith('B')) vertices.push(at(v));
    }
    a.push(...routes[+upper]);
    for (const r of [['U','a','B1'],['V','b','B2']]) {
      out+=poly(r.map(at),grey,3);
      const [u,v]=at(r[2]);
      out+=path('M'+u+' '+(v-10)+'l10 10 -10 10 -10 -10Z',orange,1,orange);
    }
    out+=label(...pt(x+1.5,5),nets[j],orange,26);
  }
  a.push(pt(13,2));
  assert.equal(a.length-1,13+4*high.filter(Boolean).length);
  out+=poly(a,blue,8);
  for (const p of vertices) out+=circle(...p,4,white,muted,2);
  for (const [i,p] of [a[0],a.at(-1)].entries()) {
    out+=circle(...p,21,blue)+label(p[0],p[1]+8,'A'+(1+i),white,21);
  }
  return out;
}
writeFileSync(resolve(__dirname,'../../assets/img/posts/chip-routing/choices.svg'),
  svg(446,'<title>Only the middle decision differs. The upper example leaves C stranded.</title>'+
    chain([true,false,true],0)+line(13,223,547,223,grid,2)+chain([true,true,true],228)
  ).replaceAll('><','>\n<')+'\n');
