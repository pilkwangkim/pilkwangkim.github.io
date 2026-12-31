'use strict';
// node tools/chip-routing/counterexamples.cjs
const { writeFileSync } = require('node:fs');
const { resolve } = require('node:path');
const assert = require('node:assert/strict');
const { svg, text, line, circle, path } = require('../dtco/graphics.cjs')();
const out = resolve(__dirname, '../../assets/img/posts/chip-routing');
const ink='#162e43', blue='#155997', orange='#b34e13', red='#ad2949';
const muted='#465e71', grey='#8297a7', grid='#d2dde6', white='#fff';
const label=(x,y,t,c=ink,size=23)=>text(x,y,t,size,c,'middle',700);
const save=(name,h,title,body)=>writeFileSync(resolve(out,name+'.svg'),
  svg(h,'<title>'+title+'</title>'+body).replaceAll('><','>\n<')+'\n');
const segments=route=>route.slice(1).map((v,i)=>[route[i],v]);

// Opposite terminal pairs. Keep the square fixed; only the chosen edges change.
{
  const vertices=['A','B','a','b'];
  const sides=segments([...vertices,'A']);
  let body=line(280,13,280,306,grid,2);
  for(const [cx,via] of [[142,'B'],[418,'b']]) {
    const route=['A',via,'a'];
    const pos={A:[cx-77,90],B:[cx+77,90],a:[cx+77,244],b:[cx-77,244]};
    const free=sides.filter(edge=>!edge.includes(via));
    const isolated=vertices.filter(v=>!free.some(e=>e.includes(v)));
    assert.deepEqual(isolated,[via]);
    assert.equal(free.length,2);
    body+=label(cx,32,route.join(' → '),blue);
    for(const [i,j] of free) body+=line(...pos[i],...pos[j],grey,5);
    for(const [i,j] of segments(route)) body+=line(...pos[i],...pos[j],blue,10);
    for(const v of vertices) {
      const [x,y]=pos[v];
      if(v===via) body+='<circle cx="'+x+'" cy="'+y+'" r="35" fill="none" '+
        'stroke="'+red+'" stroke-width="3" stroke-dasharray="7 5"/>';
      body+=v==='A'||v==='a'?circle(x,y,21,blue):
        path('M'+x+' '+(y-27)+'l27 27 -27 27 -27 -27Z',orange,1,orange);
      body+=label(x,y+8,v,white,25);
    }
    body+=label(cx,306,via+' isolated',red);
  }
  body+=line(46,343,90,343,blue,10)+label(168,351,'Used by A',blue,22);
  body+=line(319,343,363,343,grey,5)+label(444,351,'Available',muted,22);
  save('square',370,'The two possible A-to-a paths exhaust the edges at B or b',body);
}

// Coordinates match the four-corner preset: A and B are on the bottom row.
// A connected tree must bridge each gap between adjacent columns. Compare
// one singly crossed gap to two horizontal rails crossing every gap twice.
{
  const w=4,h=3,pitch=52,top=110;
  const pins={A:[0,0],B:[w,0],C:[0,h],D:[w,h]};
  let body=label(280,31,'HPWL = '+w+' + '+h+' = '+(w+h),muted)+line(280,51,280,335,grid,2);
  for(const [cx,order] of [[142,'CABD'],[418,'DCAB']]) {
    const pos=([x,y])=>[cx+(x-w/2)*pitch,top+(h-y)*pitch];
    const edges=segments([...order].map(p=>pins[p]));
    const lengths=edges.map(([[x,y],[u,v]])=>{
      assert.ok(x===u||y===v);
      return Math.abs(x-u)+Math.abs(y-v);
    });
    const length=lengths.reduce((a,b)=>a+b);
    const gaps=Array.from({length:w},(_,i)=>i+.5);
    const crossings=gaps.map(g=>edges.filter(([[x],[u]])=>(x-g)*(u-g)<0).length);
    const single=crossings.includes(1);
    assert.ok(crossings.every(n=>n===(single?1:2)));
    assert.equal(length,single?w+2*h:2*w+h);
    body+=label(cx,70,single?'One crossing':'Two per gap');
    for(let x=0;x<=w;x++) body+=line(...pos([x,0]),...pos([x,h]),grid,2);
    for(let y=0;y<=h;y++) body+=line(...pos([0,y]),...pos([w,y]),grid,2);
    for(const [a,b] of edges) body+=line(...pos(a),...pos(b),blue,8);
    for(const g of single?[gaps[1]]:gaps) {
      const [x,base]=pos([g,0]);
      body+=line(x,top-19,x,base+19,red,3,'7 5');
      for(const [[u,y],[v]] of edges) {
        if((u-g)*(v-g)<0) body+=circle(x,pos([g,y])[1],5,white,red,2.5);
      }
    }
    for(const [name,pin] of Object.entries(pins)) {
      const [x,y]=pos(pin);
      body+=circle(x,y,17,blue)+label(x,y+7.5,name,white,22);
    }
    body+=label(cx,322,lengths.join(' + ')+' = '+length,blue);
  }
  save('corners',344,'Four corner pins: a length-10 tree and a length-11 tree, with vertical cuts marked',body);
}
