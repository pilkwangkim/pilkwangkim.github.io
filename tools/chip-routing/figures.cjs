'use strict';
// node tools/chip-routing/figures.cjs. Rasterizing the cover needs librsvg and cwebp.
const { writeFileSync, mkdirSync } = require('node:fs');
const { resolve } = require('node:path');
const { execFileSync } = require('node:child_process');
const assert = require('node:assert/strict');
const { text, line, arrow, rect, circle, path, poly, svg } = require('../dtco/graphics.cjs')();
const out = resolve(__dirname, '../../assets/img/posts/chip-routing');
mkdirSync(out, { recursive: true });
const ink='#162e43', muted='#465e71', grey='#8297a7', grid='#d2dde6', paper='#fff';
const blue='#155997', orange='#b34e13', red='#ad2949', teal='#13695f';
const ice='#dfedf9', sand='#fff0de', tint='#edf3f7', mint='#d9f1ec';
const defs = '<defs>' + [['blocked','#e0e6eb','#8799a8'],['conflict','#feeef2',red],
  ['vmetal','#ffebd6',orange]].map(([name,bg,fg])=>
  '<pattern id="'+name+'" width="9" height="9" patternUnits="userSpaceOnUse">'+
  rect(0,0,9,9,bg,'none')+path('M-3,3L3,-3 M0,9L9,0 M6,12L12,6',fg,2)+'</pattern>').join('')+'</defs>';
function save(id,h,title,body){
  const label='<title>'+title+'</title>';
  const img=svg(h,label+defs+body).replaceAll('><','>\n<');
  writeFileSync(resolve(out,String(id).padStart(2,'0')+'.svg'),img+'\n');
}
const strong=(x,y,t,col=ink,size=22,a='middle')=>text(x,y,t,size,col,a,700);
const words=(x,y,t,col=muted,size=21,a='middle')=>text(x,y,t,size,col,a,500);
const label=(y,t)=>strong(22,y,t,ink,22,'start');
const border=(x,y,w,h,c=muted,d='6 5')=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="none" stroke="'+c+'" stroke-width="2" stroke-dasharray="'+d+'"/>';
const diamond=(x,y,r,c)=>path('M'+x+' '+(y-r)+'l'+r+' '+r+' -'+r+' '+r+' -'+r+' -'+r+'Z',c,1,c);
const via=(x,y,r=7)=>rect(x-r,y-r,2*r,2*r,ink,paper,0,2);

// Shared resource graph. Traverse the exact same unit edges in each panel.
const backbone=[[0,2],[1,2],[2,2],[3,2],[4,2],[5,2]];
const bypass=[[1,2],[1,1],[1,0],[2,0],[3,0],[4,0],[4,1],[4,2]];
const left=[[2,4],[2,3],[2,2]], right=[[3,2],[3,3],[3,4]];
const wires={
  direct:backbone, around:[backbone[0],...bypass,backbone[5]],
  bottom:[...left,...right], long:[...left,...bypass,...right]
};
const key=(p,q)=>[''+p,''+q].sort().join(':');
const edgeList=points=>points.slice(1).map((p,i)=>[points[i],p]);
const segments=Object.fromEntries([backbone,bypass,left,right].flatMap(edgeList).map(([a,b])=>[key(a,b),[a,b]]));
const nodes=[...new Map([backbone,bypass,left,right].flat().map(p=>[''+p,p])).values()];
const terminals=['0,2','5,2','2,4','3,4'];
function summary(a,b) {
  const routes=[a,b].map(name=>edgeList(wires[name]||[]).map(([p,q])=>{
    const k=key(p,q);
    assert.ok(segments[k]);
    return k;
  }));
  return { length:routes.map(r=>r.length), common:routes[0].filter(k=>routes[1].includes(k)) };
}
assert.deepEqual(summary('direct','bottom').length,[5,5]);
assert.deepEqual(summary('around','long').length,[9,13]);
assert.deepEqual(['direct','around'].flatMap(a=>['bottom','long'].map(b=>summary(a,b).common.length)),[1,2,0,7]);
function graph(cx,cy,pitch,{a,b,cut=false,names=true,labels=true,term=22,size=21,weight=8,vertex=6}={}){
  const pos=([i,j])=>[cx+(i-2.5)*pitch,cy+(j-2)*pitch];
  let img='';
  for(const [p,q] of Object.values(segments)){
    if(cut&&p[1]===0&&p[0]===2) continue;
    img+=line(...pos(p),...pos(q),a||b?grid:grey,weight*.48);
  }
  for(const [route,color] of [[a,blue],[b,orange]]){
    if(route)img+=poly(wires[route].map(pos),color,weight);
  }
  const {common}=summary(a,b);
  for(const k of common){
    const [p,q]=segments[k].map(pos);
    assert.equal(p[1],q[1]);
    img+=rect(p[0],p[1]-weight,q[0]-p[0],weight*2,'url(#conflict)',red,0,1.5);
  }
  for(const p of nodes){
    const [x,y]=pos(p),t=terminals.indexOf(''+p);
    if(t>=0){
      img+=t<=1?circle(x,y,term,blue):diamond(x,y,Math.min(pitch*.46,term*1.24),orange);
      if(names)img+=strong(x,y+size*.34,['A1','A2','B1','B2'][t],paper,size);
    }else{
      img+=circle(x,y,vertex,paper,muted,Math.max(2,vertex*.53));
      if(labels&&p[1]===2)img+=strong(x,y+([1,4].includes(p[0])?size*1.8:-size*.95),['','X','U','V','Y'][p[0]],ink,size+1);
    }
  }
  return img;
}
{
  const panels=[['direct','bottom','Two shortest paths'],['around','bottom','One detour']];
  let body=defs+rect(0,0,1120,630,'#f6f9fc','none')+line(560,46,560,584,grid,2);
  for(const [i,[a,b,title]] of panels.entries()){
    const cx=280+i*560;
    const {common}=summary(a,b);
    body+=strong(cx,71,title,ink,42)
      +graph(cx,305,83,{a,b,term:32,size:29,weight:15,labels:false,vertex:7})
      +strong(cx,582,common.length?'1 shared edge':'No shared edges',common.length?red:teal,39);
  }
  const cover='<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="630" font-family="Arial, Helvetica, sans-serif" viewBox="0 0 1120 630">'+body+'</svg>';
  const png=execFileSync('rsvg-convert',['-w','2160'],{input:cover,maxBuffer:8e6});
  execFileSync('cwebp',['-quiet','-lossless','-o',resolve(out,'cover.webp'),'--','-'],{input:png});
}
save(1,390,'Two terminal pairs on a unit grid',graph(280,191,79,{term:25,size:22}));

// Count distinct popped cells, including S and T. The neighbor order and ties are explicit.
function search(astar){
  const W=9,H=5,start=[0,2],target=[8,2];
  const blocked=([x,y])=>x===4 && y>=1;
  const h=([x,y])=>astar?Math.abs(x-target[0])+Math.abs(y-target[1]):0;
  const queue=[],best=new Map(),closed=new Map();
  let order=0;
  function push(p,g,prev) {
    const [x,y]=p;
    if(x<0||y<0||x>=W||y>=H||blocked(p)||g>=(best.get(''+p)??Infinity))return;
    best.set(''+p,g);
    queue.push({p,g,f:g+h(p),ord:order++,route:[...prev,p]});
  }
  push(start,0,[]);
  while(queue.length){
    queue.sort((a,b)=>a.f-b.f||h(a.p)-h(b.p)||a.ord-b.ord);
    const {p,g,route}=queue.shift();
    if(closed.has(''+p))continue;
    closed.set(''+p,g);
    if(''+p===''+target)return {route,closed,W,H,blocked,start,target};
    const [x,y]=p;
    for(const q of [[x+1,y],[x,y-1],[x,y+1],[x-1,y]])push(q,g+1,route);
  }
  throw Error('Unreachable');
}
{
  let b='';
  for(const astar of [false,true]){
    const {route,closed,W,H,blocked,start,target}=search(astar);
    assert.equal(closed.size,astar?20:36);
    assert.equal(route.length-1,12);
    const top=astar?343:48,step=47,x0=280-step*W/2;
    b+=label(top-18,astar?'(b) A*':'(a) Lee (BFS)')+words(536,top-18,closed.size+' cells popped',muted,21,'end');
    for(let y=0;y<H;y++)for(let x=0;x<W;x++){
      const p=[x,y],g=closed.get(''+p),on=route.some(q=>''+p===''+q);
      const fill=blocked(p)?'url(#blocked)':on?blue:g===undefined?paper:ice;
      const s=''+p===''+start?'S':''+p===''+target?'T':g;
      const a=x0+x*step,t=top+y*step;
      b+=rect(a,t,step,step,fill,grid,0,1.5);
      if(s!==undefined)b+=text(a+step/2,t+31,s,22,on?paper:muted,'middle',on?700:500);
    }
  }
  save(2,599,'Unit distance labels on a common grid, with the recovered route in blue',b);
}

// Both panels implement a,b -> AND, then n1,c -> OR. Only n1 is highlighted.
{
  let b=label(33,'(a) Logic')+words(531,33,'y = (a AND b) OR c',muted,21,'end');
  b+=path('M102,65 H145 A43,43 0 0 1 145,151 H102 Z',ink,3,tint)
    +path('M342,87 Q408,87 445,130 Q408,173 342,173 Q376,130 342,87 Z',ink,3,tint)
    +strong(140,115,'AND',ink,20)+strong(395,137,'OR',ink,20);
  // The OR gate's quadratic input edge is at x=354.55 for y=108 or y=152.
  for(const [n,y] of [['a',86],['b',130]]){
    b+=strong(35,y+7,n)+line(53,y,102,y,ink,3);
  }
  b+=strong(35,198,'c')+path('M53,191 H289 V152 H355',ink,3)
    +line(188,108,355,108,blue,5)+strong(272,96,'n1',blue)
    +line(445,130,499,130,ink,3)+strong(521,137,'y');
  b+=line(22,221,538,221,grid,2)+label(258,'(b) Pins and wires');
  b+=rect(88,317,128,102,tint,grey)+rect(344,343,128,102,tint,grey)
    +strong(152,305,'u1 (AND2)')+strong(408,331,'u2 (OR2)');
  for(const [n,y] of [['a',342],['b',394]])b+=line(50,y,98,y,muted,8)+strong(31,y+7,n);
  b+=path('M50,468 H290 V420 H354',muted,8)+strong(31,475,'c')
    +line(206,368,354,368,blue,10)+strong(280,350,'n1',blue)
    +line(462,394,505,394,muted,8)+strong(525,401,'y');
  for(const [x,y,t] of [[98,342,'A'],[98,394,'B'],[206,368,'Z'],[354,368,'A'],[354,420,'B'],[462,394,'Z']]){
    const fill=y===368?'#103f69':ink;
    b+=rect(x-9,y-9,18,18,fill,'none')+strong(x+(t==='Z'?-26:26),y+7,t,fill,20);
  }
  save(3,501,'Logic gates and the corresponding cell pins and routes',b);
}

// Plan view: an upper stripe can obscure a crossing without connecting the layers.
{
  let b='';
  for(const [cx,connect] of [[144,false],[416,true]]){
    b+=strong(cx,34,connect?'(b) Via at crossing':'(a) No via');
    for(const z of [-64,64]){
      b+=line(cx-112,166+z,cx+112,166+z,grid,1.6,'5 5')
        +line(cx+z,66,cx+z,266,grid,1.6,'5 5');
    }
    b+=rect(cx-110,147,220,38,blue,'none')
      +rect(cx-19,65,38,202,'url(#vmetal)',orange,0,2)
      +strong(cx-76,134,'M1',blue)+strong(cx+53,91,'M2',orange);
    if(connect)b+=via(cx,166,10);
    b+=words(cx,305,connect?'One net':'Two nets');
  }
  save(4,327,'Two layers overlapping in plan view, without and with a via',b);
}

// Draw electrical nodes explicitly. The discretization puts all section C at
// the downstream end. The third capacitor and the load are parallel only on A.
function ground(x,y){
  return [14,9,4].map((s,i)=>line(x-s,y+i*6,x+s,y+i*6,ink,2.7)).join('');
}
function variable(x,y,name,col){
  const [symbol, ...rest]=name;
  if(name.includes('/'))return strong(x,y,name,col,21);
  const offset=4*rest.length;
  return strong(x-offset,y,symbol,col,22)+strong(x-offset+9,y+5,rest.join(''),col,16,'start');
}
function resistor(x0,x1,y,name,col){
  const c=(x0+x1)/2;
  let pts=[[x0,y],[c-20,y]];
  for(let i=0;i<6;i++)pts.push([c-17.5+7*i,y+(i%2?8:-8)]);
  pts.push([c+20,y],[x1,y]);
  return poly(pts,col,2.7)+variable(c,y-23,name,col);
}
function capacitor(x,y,name,col){
  return line(x,y,x,y+45,col,2.7)+line(x-14,y+45,x+14,y+45,col,3)
    +line(x-14,y+54,x+14,y+54,col,3)+line(x,y+54,x,y+92,col,2.7)
    +ground(x,y+92)+variable(x,y+137,name,col);
}
function ladder(B){
  const y=217, x=[45,123,193,272,351,430,508];
  let b=label(34,B?'(b) Route B: two vias':'(a) Route A: no vias');
  // A side elevation, not a plan view. The x-axis here shows the order
  // of the components, not a physical comparison of route lengths.
  if(B){
    b+=rect(44,94,80,12,blue,'none')+rect(433,94,79,12,blue,'none')
      +rect(98,61,360,12,orange,'none')
      +rect(105,73,12,21,ink,'none')+rect(439,73,12,21,ink,'none')
      +words(279,107,'upper wire',orange)
      +words(111,139,'via',orange)+words(445,139,'via',orange);
  }else{
    b+=rect(44,94,468,12,blue,'none')+words(278,78,'lower wire',blue);
  }
  const metal=B?orange:blue;
  b+=line(19,157,541,157,grid,1.5);
  b+=resistor(x[0],x[1],y,'Rd',ink);
  b+=B?resistor(x[1],x[2],y,'Rv',orange):line(x[1],y,x[2],y,ink,2.7);
  for(let j=2;j<5;j++)b+=resistor(x[j],x[j+1],y,'rL/3',metal)
    +capacitor(x[j+1],y,'cL/3',metal)+circle(x[j+1],y,4.5,ink);
  b+=B?resistor(x[5],x[6],y,'Rv',orange):line(x[5],y,x[6],y,ink,2.7);
  b+=capacitor(x[6],y,'CL',ink)+circle(x[6],y,4.5,ink);
  // Ideal step source (left), and open-circuit probe at the load.
  b+=line(45,y,45,y+29,ink,2.7)+circle(45,y+49,20,paper,ink,2.7)
    +path('M32,273 H44 V257 H58',ink,2.5)+line(45,y+69,45,y+92,ink,2.7)+ground(45,y+92)
    +variable(45,y+137,'Vin',ink)+line(508,y,508,y-17,ink,2.7)
    +circle(508,y-21,4,paper,ink,2)+variable(514,y-33,'Vout',ink);
  return b;
}
save(14,378,'Uniform wire with three lumped sections and a separate load',ladder(false));
save('14b',378,'Two series vias bracket the three wire sections',ladder(true));

// Same length and cost to J, different entry directions.
{
  let b='';
  for(const [i,route] of [[[0,0],[2,0],[2,2],[4,2]],[[0,0],[0,2],[2,2],[4,2]]].entries()){
    const top=67+i*222;
    const pos=([x,y])=>[117+74*x,top+74*(2-y)];
    b+=label(top-38,i?'(b) East into J':'(a) North into J')+words(535,top-38,i?'6 steps, 1 bend':'6 steps, 2 bends',muted,21,'end');
    b+=poly([[2,2],[2,0],[0,0],[0,2],[2,2],[4,2]].map(pos),grid,4);
    b+=poly(route.map(pos),blue,6);
    for(const p of [[0,1],[1,0],[1,2],[2,1],[2,0],[0,2],[3,2]])b+=circle(...pos(p),5,paper,muted,2);
    for(const p of route.slice(1,-1)){
      if(i===0||p[0]===0)b+=circle(...pos(p),15,'none',orange,3);
    }
    b+=i?arrow(199,top,239,top,blue,8):arrow(265,top+61,265,top+26,blue,8);
    for(const [n,p] of [['S',[0,0]],['J',[2,2]],['T',[4,2]]]){
      const [x,y]=pos(p);
      b+=circle(x,y,7,ink)+strong(x+(n==='S'?-29:n==='T'?28:28),y+(n==='J'?39:8),n);
    }
  }
  save(5,470,'The final two eastward steps can add a turn at J',b);
}

{
  let b='';
  for(const [k,cx] of [143,417].entries()){
    const pos=([x,y])=>[cx+47*(x-2),235-47*y];
    const pins=[[0,0],[4,0],[2,3]];
    const bend=k?[2,0]:[0,3],branch=k?[2,0]:[0,0];
    const routes=[[pins[0],pins[1]],[branch,bend,pins[2]]];
    let length=0;
    b+=strong(cx,32,k?'Steiner tree':'Manhattan MST');
    for(let i=0;i<=4;i++)b+=line(...pos([i,0]),...pos([i,3]),grid,1.5);
    for(let j=0;j<=3;j++)b+=line(...pos([0,j]),...pos([4,j]),grid,1.5);
    for(const route of routes){
      for(const [[x,y],[u,v]] of edgeList(route))length+=Math.abs(x-u)+Math.abs(y-v);
      b+=poly(route.map(pos),blue,6);
    }
    for(const p of pins){
      const [x,y]=pos(p);
      b+=circle(x,y,9,ink)+words(x,y+(p[1]?-19:35),'('+p+')',muted,20);
    }
    if(k)b+=diamond(...pos(branch),11,orange)+strong(cx+19,176,'(2,0)',orange,20,'start')+line(cx+14,184,cx+6,217,orange);
    b+=strong(cx,321,'Length = '+length,blue);
    assert.equal(length,k?7:9);
  }
  save(6,345,'Three pins with and without an extra branching point',b);
}

// The two extra demands request a crossing, not any particular track.
{
  const tracks=4,demand=6;
  let b=label(32,'(a) Available tracks')+words(532,32,'Capacity = '+tracks,blue,21,'end');
  for(const [x,name] of [[60,'GCell 1'],[280,'GCell 2']]){
    b+=rect(x,55,220,185,tint,'none')+strong(x+110,86,name,muted);
  }
  for(let k=0;k<tracks;k++){
    const y=111+35*k;
    b+=line(71,y,489,y,blue,3);
  }
  b+=line(280,55,280,240,ink,2.5,'7 5');
  b+=label(285,'(b) Requested crossings')+words(532,285,'Demand = '+demand,orange,21,'end');
  b+=rect(60,307,440,182,tint,'none')+line(280,307,280,489,ink,2.5,'7 5');
  for(let i=0;i<demand;i++){
    const y=330+27*i;
    b+=circle(107,y,6,orange)+arrow(107,y,453,y,orange,3);
  }
  b+=strong(280,529,'Overflow = '+demand+' − '+tracks+' = '+(demand-tracks),red);
  save(7,551,'One shared boundary with four tracks and six requested crossings',b);
}

// In the assignment matrix, a mark denotes a requested pairing.
{
  let b=label(34,'(a) Assignment')+words(530,34,'Same worker',red,21,'end');
  b+=words(260,82,'Kim')+words(387,82,'Lee');
  for(const [i,t] of ['Task A','Task B'].entries()){
    const y=99+61*i;
    b+=words(166,y+38,t,muted,21,'end');
    for(let j=0;j<2;j++)b+=rect(196+127*j,y,127,61,j?paper:'#fff1f4',grid);
    b+=i?diamond(260,y+30,13,orange):circle(260,y+30,12,blue);
  }
  b+=border(196,99,127,122,red)+line(24,252,536,252,grid,2);
  b+=label(292,'(b) Routing')+words(530,292,'Same edge',red,21,'end');
  b+=graph(280,441,60,{a:'direct',b:'bottom',weight:9,term:20,size:19});
  save(8,604,'Two requests for one worker or one routing edge',b);
}

// The diagonal is the common direct cost. The band excludes both tie points.
{
  const X=p=>62+44*p,Y=c=>360-(c-5)*26;
  let b=label(32,'Path cost')+strong(X(6),72,'4 < p < 8',teal)
    +rect(X(4),86,X(8)-X(4),Y(5)-86,mint,'none');
  for(const v of [5,7,9,11,13,15]){
    b+=line(X(0),Y(v),X(10),Y(v),grid,1.4)+words(44,Y(v)+7,v,muted,21,'end');
  }
  for(const p of [0,2,4,6,8,10]){
    b+=line(X(p),Y(5),X(p),Y(5)+7,muted,2)+words(X(p),395,p);
  }
  b+=line(X(0),86,X(0),Y(5),muted,2)+line(X(0),Y(5),X(10),Y(5),muted,2);
  for(const [net,c,col,dash] of [['A',9,blue,''],['B',13,orange,'10 6']]){
    b+=line(X(0),Y(c),X(10),Y(c),col,4,dash)
      +strong(X(0)+11,Y(c)-14,net+' detour',col,21,'start')
      +line(X(c-5),86,X(c-5),Y(5),teal,2,'6 6');
  }
  b+=line(X(0),Y(5),X(10),Y(15),ink,4.5)+strong(X(6),294,'Via U-V: 5 + p',ink)
    +line(X(6),270,X(6),Y(11)+7,ink,1.7);
  for(const p of [4,8])b+=circle(X(p),Y(5+p),8,paper,ink,3);
  b+=words(282,435,'Extra cost on U-V (p)');
  save(9,459,'Ties at four and eight bound the interval where only A detours',b);
}

{
  let b='';
  for(const [i,[a,title,desc]] of [['direct','Try both','U-V overloaded'],[null,'Remove A','B keeps U-V'],['around','Reroute A','No shared edge']].entries()){
    const y=116+i*225;
    b+=graph(155,y,42,{a,b:'bottom',weight:8,term:12,vertex:4,labels:false,names:false});
    b+=strong(317,y-14,(i+1)+'. '+title,ink,22,'start')
      +words(317,y+21,desc,i===0?red:i===1?muted:teal,21,'start');
    if(i<2)b+=line(28,y+113,532,y+113,grid,1.5);
  }
  save(10,676,'Keep B fixed and remove A before reconnecting it on the bypass',b);
}

{
  let b=rect(18,48,262,361,ice,'none')+rect(280,48,262,361,sand,'none')
    +strong(136,32,'Left')+strong(424,32,'Right')
    +graph(280,221,70,{cut:true})+line(280,45,280,414,red,3,'9 6')
    +circle(280,221,13,'none',red,3)+strong(280,449,'2 nets, 1 crossing edge',red);
  save(11,474,'The cut intersects only U-V after the top link is removed',b);
}

// Identical M1 pins, M2 exclusion and track grid. The route uses M1 horizontally,
// M2 vertically, and a via at each change of layer.
{
  let b='';
  for(const [k,y] of [53,358].entries()){
    b+=label(y-19,k?'(b) Routed metal':'(a) Routing guide');
    for(let x=40;x<=520;x+=60)b+=line(x,y,x,y+205,grid,1.6,'4 5');
    for(let row=0;row<5;row++)b+=line(25,y+21+40*row,535,y+21+40*row,grid,1.6,'4 5');
    b+=rect(153,y+27,139,106,'url(#blocked)',grey)
      +rect(162,y+53,121,55,paper,'none')+strong(222,y+75,'M2',muted,19)+strong(222,y+98,'blocked',muted,19);
    if(!k){
      b+=path('M40,159 H312 V0 H520 V43 H368 V204 H40 Z',teal,2.5,mint,'8 5')
        .replace('<path ','<path transform="translate(0,'+y+')" ');
    }else{
      b+=rect(40,y+170,311,22,blue,'none')+rect(329,y+10,191,22,blue,'none')
        +rect(329,y+10,22,182,'url(#vmetal)',orange,0,2)+via(340,y+21,6)+via(340,y+181,6)
        +strong(411,y+112,'M2',orange)+strong(231,y+162,'M1',blue);
    }
    for(const [x,dy] of [[40,181],[520,21]])b+=rect(x-18,y+dy-18,36,36,ice,blue,0,3)+rect(x-10,y+dy-10,20,20,blue,'none');
  }
  b+=rect(65,267,20,20,ice,blue,0,2)+strong(134,284,'Pin',blue)
    +rect(255,267,32,20,mint,'none')+border(255,267,32,20,teal)+strong(349,284,'Guide',teal);
  b+=via(176,597,9)+words(285,605,'Via at each turn');
  save(12,627,'A guide region resolves into tracks and two vias around a blockage',b);
}

// Dimensions start at the polygon edges. The side obstructions in (b) are
// a separate pair of metal shapes. No grid snapping or end-of-line rules.
function measure(x0,x1,y,t,col){
  const mid=(x0+x1)/2;
  return arrow(mid,y,x0,y,col,1.9)+arrow(mid,y,x1,y,col,1.9)+strong(mid,y-10,t,col,21);
}
{
  const w=88,s=48;
  let b='';
  for(const [i,extra] of [false,true].entries()){
    const top=90+i*196;
    b+=label(top-60,i?'(b) With side metal':'(a) Two wires')+strong(534,top-60,i?'2w + 3s':'2w + s',ink,22,'end');
    let x=280-(2*w+s)/2;
    const dims=[[w,'w',blue],[s,'s',orange],[w,'w',blue]];
    if(extra){
      x-=s;
      dims.push([s,'s',orange]);
      dims.unshift([s,'s',orange]);
      b+=rect(x-48,top,48,77,'url(#blocked)','none')+rect(560-x,top,48,77,'url(#blocked)','none');
    }
    for(const [width,t,c] of dims){
      b+=rect(x,top,width,77,t==='w'?blue:sand,'none')
        +measure(x,x+width,top-8,t,c)+line(x,top-25,x,top,grey,1.5);
      x+=width;
    }
    b+=line(x,top-25,x,top,grey,1.5);
  }
  b+=label(415,'(c) Via enclosure')+rect(182,439,196,196,ice,blue,0,2)
    +rect(242,499,76,76,ink,'none')
    +strong(280,545,'Cut',paper)+strong(280,479,'Metal',blue);
  b+=measure(318,378,545,'e',orange);
  save(13,652,'Spacing is measured from edge to edge, enclosure from via cut to metal edge',b);
}
