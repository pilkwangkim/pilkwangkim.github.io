// Run with Node; the only external dependency is librsvg's rsvg-convert.
'use strict';
const {mkdirSync, writeFileSync} = require('node:fs');
const {execFileSync} = require('node:child_process');
const {join} = require('node:path');
const assert = require('node:assert/strict');
const posts = join(__dirname, '..', 'assets', 'img', 'posts');
const assignment = join(posts, '2026-12-28-assignment');
const fft = join(posts, '2026-12-29-fft');
[assignment, fft].forEach(dir => mkdirSync(dir, {recursive: true}));

const ink = '#142c42', muted = '#475f72', light = '#cedbe2', paper = '#f7f9fa';
const blue = '#155d9b', orange = '#a84411', white = '#ffffff';
const night = '#0f243a', wire = '#45617a', sky = '#88d7ff', sun = '#ffc570', ice = '#d1e2ef';
const r = v => +v.toFixed(3);
let marks = [];
function rect(x,y,w,h,fill,rad=0) {
  marks.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rad}" fill="${fill}"/>`);
}
function dot(x,y,radius,fill,stroke='none',width=0) {
  marks.push(`<circle cx="${r(x)}" cy="${r(y)}" r="${radius}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`);
}
function line(x,y,a,b,color,width=2,dash='') {
  marks.push(`<path d="M${r(x)} ${r(y)} L${r(a)} ${r(b)}" fill="none" stroke="${color}" stroke-width="${width}"${dash ? ' stroke-dasharray="'+dash+'"' : ''}/>`);
}
function arrow(x,y,a,b,color,width=4,head=15,dash='') {
  const norm = Math.hypot(a-x,b-y), dx = (a-x)/norm, dy = (b-y)/norm;
  const p = a - head*dx, q = b - head*dy, t = head*0.51;
  line(x,y,p+dx,q+dy,color,width,dash);
  marks.push(`<path d="M${r(a)} ${r(b)} L${r(p+dy*t)} ${r(q-dx*t)} ${r(p-dy*t)} ${r(q+dx*t)} Z" fill="${color}"/>`);
}
function label(x,y,text,size=28,fill=ink,weight=500,anchor='middle') {
  marks.push(`<text x="${r(x)}" y="${r(y+size*0.34)}" text-anchor="${anchor}" font-size="${size}" font-weight="${weight}" fill="${fill}">${text}</text>`);
}
function save(dir,name,height,title,width=680) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img">
<title>${title}</title>
<g font-family="Arial, Helvetica, sans-serif">
${marks.join('\n')}
</g>
</svg>\n`;
  if (name === 'cover') {
    execFileSync('rsvg-convert', ['-o',join(dir,'cover.png')], {input: svg});
  } else {
    writeFileSync(join(dir, name+'.svg'), svg);
  }
  marks=[];
}
function split(height,start=16) {
  rect(0,0,680,height,paper);
  line(340,start,340,height-16,light,2);
}
function cover(title,annotation) {
  rect(0,0,1600,1000,night);
  label(92,111,title,79,white,700,'start');
  label(1508,116,annotation,52,ice,500,'end');
  line(92,204,1508,204,wire,3);
}
const cost = [[4,1,3],[2,0,5],[3,2,2]];
const best = [1,0,2];  // zero-based column in each row
const expense = perm => perm.reduce((acc, j, i) => acc + cost[i][j],0);
const choices = [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
assert.equal(expense(best),Math.min(...choices.map(expense)));
function assignmentCover() {
  cover('Hungarian algorithm',cost.map((row,i) => row[best[i]]).join(' + ') + ' = ' + expense(best));
  const a=171, b=716, pos=[416,610,804];
  for (let i of pos) for (let j of pos) line(a,i,b,j,wire,5);
  best.forEach((j,i) => {
    line(a,pos[i],b,pos[j],night,34);
    line(a,pos[i],b,pos[j],sun,15);
  });
  label(a,282,'Row',45,ice);
  label(b,282,'Column',45,ice);
  pos.forEach((y,i) => {
    dot(a,y,60,sky);
    label(a,y,'ABC'[i],63,night,700);
    dot(b,y,60,night,sun,8);
    label(b,y,i+1,63,sun,700);
  });
  line(868,272,868,903,wire,3);
  const xs = [1060,1240,1420];
  xs.forEach((x,j) => label(x,282,j+1,50,ice,700));
  pos.forEach((y,i) => {
    label(939,y,'ABC'[i],50,sky,700);
    xs.forEach((x,j) => {
      const chosen=best[i]===j;
      rect(x-81,y-86,162,172,chosen?sun:'#1a354f',10);
      label(x,y,cost[i][j],74,chosen?night:ice,chosen?700:500);
    });
  });
  save(assignment,'cover',1000,'Optimal matching and selected costs',1600);
}
function trade() {
  split(336);
  const score = [[0.2,0.8],[1,1.4]];
  for (const flip of [0,1]) {
    const x = 340*flip, color = flip?blue:orange;
    const ys = [104,226];
    label(x+59,37,'Task',26,muted);
    label(x+275,37,'Staff',26,muted);
    if (flip) {
      line(x+59,ys[0],x+275,ys[1],color,6);
      line(x+59,ys[1],x+275,ys[0],paper,17);
      line(x+59,ys[1],x+275,ys[0],color,6);
    } else ys.forEach(y => line(x+59,y,x+275,y,color,6));
    ys.forEach((y,i) => {
      dot(x+59,y,31,color);
      label(x+59,y-2,'αβ'[i],36,white,700);
      dot(x+275,y,30,white,color,4);
      label(x+275,y,'AB'[i],34,color,700);
      const xtext=x+(flip?124:167);
      const ytext=flip?y+(i===0?-6:6):y;
      rect(xtext-30,ytext-21,60,42,paper);
      label(xtext,ytext,score[i][i^flip].toFixed(1),30,ink,700);
    });
    const s=score[0][flip], t=score[1][1^flip];
    label(x+170,301,`${s.toFixed(1)} + ${t.toFixed(1)} = ${(s+t).toFixed(1)}`,30,color,700);
  }
  save(assignment,'trade',336,'Two possible assignments, scored by task');
}
function prices() {
  rect(0,0,680,352,paper);
  label(159,36,'Cost',30,ink,700);
  label(529,36,'Reduced cost',30,ink,700);
  for (let i=0; i<3; i++) {
    const y = 136+78*i, min=Math.min(...cost[i]);
    arrow(288,y,369,y,muted,3,13);
    label(328,y-24,'−'+min,27,muted,700);
    for (const side of [0,1]) {
      const dx=side*370;
      label(dx+33,y,'ABC'[i],29,muted,700);
      for (let j=0;j<3;j++) {
        const x=dx+86+j*73, c=cost[i][j], hit=c===min;
        if (i===0) label(x,78,j+1,28,muted,700);
        rect(x-34,y-35,68,70,hit?(side?blue:'#ffe4ba'):'#e6edf2',4);
        label(x,y,c-side*min,35,hit&&side?white:ink,hit?700:500);
      }
    }
  }
  save(assignment,'prices',352,'Subtract each row minimum. Rows A and B have a zero only in column 2.');
}
function route() {
  split(458,146);
  line(25,129,655,129,light,2);
  function node(x,y,id,color,filled=false) {
    dot(x,y,27,filled?color:white,color,4);
    label(x,y,id,31,filled?white:color,700);
  }
  function edge(x,y,a,b,color,old=false) {
    const scale = 32/Math.hypot(a-x,b-y);
    arrow(x+(a-x)*scale,y+(b-y)*scale,a-(a-x)*scale,b-(b-y)*scale,color,5,16,old?'10 6':'');
  }
  // The original matched edge A--2 is traversed backwards on the long path.
  node(132,68,'B',blue,true); node(340,68,2,muted); node(548,68,'A',muted,true);
  edge(132,68,340,68,blue);
  edge(548,68,340,68,muted);
  for (const swap of [0,1]) {
    const x=340*swap, a=x+65,b=x+266;
    label(x+170,171,swap?'B → 2 → A → 3':'B → 1',29,ink,700);
    node(a,257,'B',blue,true);
    node(a,373,'A',swap?blue:muted,true);
    node(b,234,1,swap?muted:blue);
    node(b,320,2,swap?blue:muted);
    node(b,406,3,swap?blue:muted);
    if (!swap) {
      edge(a,257,b,234,blue);
      edge(a,373,b,320,muted);
    } else {
      edge(a,257,b,320,blue);
      edge(b,320,a,373,orange,true);
      edge(a,373,b,406,blue);
    }
  }
  save(assignment,'path',458,'B can take 1 directly, or take 2 while A moves from 2 to 3.');
}

function fftCover() {
  cover('Fast Fourier transform','32 samples/s');
  const n=32, tau=Math.PI*2;
  const samples = Array.from({length:n},(_,j) =>
    Math.cos(tau*3*j/n) + 0.5*Math.cos(tau*7*j/n));
  const amp = Array.from({length:n/2+1}, (_,k) => {
    const re = samples.reduce((a,x,j)=>a+x*Math.cos(tau*k*j/n),0);
    const im = samples.reduce((a,x,j)=>a-x*Math.sin(tau*k*j/n),0);
    return Math.hypot(re,im)/n*(k===0 || k===n/2 ? 1 : 2);
  });
  amp.forEach((a,k) => assert(Math.abs(a-(k===3?1:k===7?0.5:0)) < 1e-12));
  const left=218, width=1232, x=j=>left+width*j/(n-1), y=a=>387-86*a;
  const f=k=>left+width*k/(n/2), magnitude=a=>839-210*a;
  // The connecting polyline is a guide, not an inferred continuous record.
  [-1,0,1].forEach(a=>{
    line(left,y(a),1450,y(a),wire,a===0?4:2);
    label(165,y(a),a<0?'−1':a,42,ice,500,'end');
  });
  [0,8,16,24,31].forEach(j=>{
    line(x(j),258,x(j),516,wire,2);
    label(x(j),550,j,40,ice);
  });
  label(110,553,'n',46,sky,700,'start');
  for (let i=1;i<n;i++) line(x(i-1),y(samples[i-1]),x(i),y(samples[i]),sky,6);
  samples.forEach((a,j)=>dot(x(j),y(a),11,sky));
  [0,0.5,1].forEach(a=>{
    line(left,magnitude(a),1450,magnitude(a),wire,a===0?4:2);
    label(165,magnitude(a),a,42,ice,500,'end');
  });
  amp.forEach((a,k)=>{
    const peak=a>0.1;
    if (peak) line(f(k),magnitude(0),f(k),magnitude(a),sun,12);
    dot(f(k),magnitude(a),peak?17:7,peak?sun:ice);
    if (peak || k%4===0) label(f(k),907,k,43,peak?sun:ice,peak?700:500);
  });
  label(91,907,'Hz',46,sun,700,'start');
  label(1450,680,'Amplitude',42,ice,500,'end');
  save(fft,'cover',1000,'Sampled record and its one-sided amplitude spectrum',1600);
}
function wheel() {
  rect(0,0,680,389,paper);
  const h=112;
  for (let i=0;i<4;i++) {
    const x=54+h*i;
    arrow(x,93,x+h,93,blue,6,19);
    label(x+h/2,49,'1',32,blue,700);
  }
  dot(54,93,6,ink);
  label(588,93,'= 4',40,ink,700);
  line(28,139,652,139,light);
  // The negative sign in the forward transform rotates one clockwise quarter turn.
  const corners = [[111,211],[223,211],[223,323],[111,323]];
  const terms = ['1','−i','−1','i'];
  corners.forEach(([x,y],i)=>{
    const [a,b]=corners[(i+1)%4];
    arrow(x,y,a,b,orange,6,19);
    label((x+a)/2+(b-y)*0.31,(y+b)/2-(a-x)*0.31,terms[i],30,orange,700);
  });
  dot(111,211,6,ink);
  label(465,267,'1 − i − 1 + i = 0',36,ink,700);
  save(fft,'wheel',389,'Four aligned unit vectors sum to 4; four quarter turns close the square.');
}
function roots() {
  rect(0,0,680,389,paper);
  const cy=216, R=103;
  for (const N of [8,4]) {
    const cx=N===8?164:516;
    label(cx,38,'N = '+N,31,ink,700);
    line(cx-R,cy,cx+R,cy,light,3);
    line(cx,cy-R,cx,cy+R,light,3);
    dot(cx,cy,R,'none','#869cad',3);
    for (let k=0;k<N;k++) {
      const t=2*Math.PI*k/N, dx=Math.cos(t), dy=Math.sin(t);
      const x=cx+R*dx,y=cy+R*dy;
      const key=k%4===1;
      if (key) line(cx,cy,x,y,orange,5);
      dot(x,y,key?10:7,key?orange:blue);
      label(cx+dx*137,cy+dy*137,k,key?34:28,key?orange:ink,key?700:500);
    }
    dot(cx,cy,4,muted);
  }
  arrow(302,216-38,378,216-38,ink,4,17);
  label(340,135,'z²',33,ink,700);
  save(fft,'split',389,'Clockwise root indices. Eighth roots 1 and 5 both square to fourth root 1.');
}
function butterfly() {
  rect(0,0,680,438,paper);
  const cx=250,cy=226,s=105;
  const x=t=>cx+t*s, y=t=>cy-t*s;
  const d=Math.SQRT2, p=x(1+d), q=y(-d), a=x(1-d), b=y(d);
  for (const t of [-1,1,2,3]) line(x(t),50,x(t),404,light);
  for (const t of [-1,1]) line(103,y(t),595,y(t),light);
  // Leave the axes legible even when the page shrinks to a phone width.
  rect(433,cy+10,54,37,paper);
  rect(182,y(1)-18,62,36,paper);
  rect(182,y(-1)-18,62,36,paper);
  rect(83,b-32,96,57,paper);
  rect(515,q-25,96,58,paper);
  arrow(103,cy,602,cy,muted,3,13);
  arrow(cx,408,cx,33,muted,3,13);
  label(634,cy,'Re',26,muted,700);
  label(cx+37,32,'Im',26,muted,700);
  label(x(2),cy+28,'2',25,muted);
  label(cx-25,y(1),'i',27,muted);
  label(cx-33,y(-1),'−i',27,muted);
  label(cx-21,cy+25,'0',25,muted);
  arrow(cx,cy,x(1),cy,ink,6,17);
  dot(cx,cy,5,ink);
  label(cx+s/2,cy+35,'E = 1',27,ink,700);
  arrow(x(1),cy,p,q,blue,6,20);
  arrow(x(1),cy,a,b,orange,6,20);
  label(a-24,b,'X[5]',33,orange,700,'end');
  label(p+24,q,'X[1]',33,blue,700,'start');
  label(407,154,'−WO',30,orange,700);
  label(512,298,'+WO',30,blue,700);
  save(fft,'butterfly',438,'Start at E = 1 and add or subtract W O, with O = 2 and W = exp(−iπ/4).');
}

function arrival() {
  const tau=2*Math.PI, fs=32, hop=4, len=32;
  const A=Array.from({length:128}, (_,n)=>Math.cos(tau*(n<64?3:7)*n/fs));
  const B=A.slice().reverse();
  const magnitude = (signal,k) => {
    const phase=tau*k/signal.length;
    const re=signal.reduce((sum,s,n)=>sum+s*Math.cos(n*phase),0);
    const im=signal.reduce((sum,s,n)=>sum-s*Math.sin(n*phase),0);
    return Math.hypot(re,im);
  };
  // Check the entire DFT, including negative frequencies, before plotting.
  const global=A.map((_,k)=>magnitude(A,k));
  global.forEach((m,k)=>assert(Math.abs(m-magnitude(B,k))<1e-11));
  const window=Array.from({length:len},(_,j)=>(1-Math.cos(tau*j/len))/2);
  const palette=[[15,36,58],[22,84,132],[73,143,182],[160,204,209],[255,204,97]];
  const color=m=>{
    assert(m>=0 && m<8+1e-11);
    const i=Math.min(3,Math.floor(m/2)), t=Math.min(1,m/2-i);
    const rgb=palette[i].map((v,j)=>Math.round((1-t)*v+t*palette[i+1][j]));
    return 'rgb('+rgb.join(',')+')';
  };
  rect(0,0,680,943,paper);
  label(24,37,'Windowed |DFT|',27,ink,700,'start');
  const stops=palette.map((rgb,i)=>`<stop offset="${i/4}" stop-color="rgb(${rgb.join(',')})"/>`).join('');
  marks.push(`<defs><linearGradient id="scale">${stops}</linearGradient></defs>`);
  rect(377,25,240,24,'url(#scale)');
  label(350,37,'0',26,muted);
  label(643,37,'8',26,muted);
  const x=t=>91+136*t;
  for(const [row,signal] of [A,B].entries()) {
    const mid=114+338*row, tColor=row?orange:blue;
    label(45,mid,'AB'[row],40,tColor,700);
    line(x(0),mid,x(4),mid,light,2);
    for (let t=0;t<=4;t++) line(x(t),mid-42,x(t),mid+42,light,1.8);
    const trace=signal.map((v,n)=>r(x(n/fs))+' '+r(mid-37*v));
    marks.push(`<polyline points="${trace.join(' ')}" fill="none" stroke="${tColor}" stroke-width="3.4" stroke-linejoin="round"/>`);
    const y=k=>mid+224-10*k;
    // Only full frames are plotted. Their centers are 0.5 to 3.5 s.
    marks.push('<g shape-rendering="crispEdges">');
    for(let first=0;first<=signal.length-len;first+=hop) {
      const local=window.map((w,j)=>w*signal[first+j]);
      const cx=x((first+len/2)/fs);
      for(let k=0;k<=16;k++) {
        const m=magnitude(local,k);
        rect(cx-8.5,y(k)-5,17,10,color(m));
        if (first===0 || first===96) {
          const peak=(first===0)!==Boolean(row)?3:7;
          if (k===peak) assert(Math.abs(m-8)<1e-11);
        }
      }
    }
    marks.push('</g>');
    for(const k of [0,3,7,16]) {
      label(125,y(k),k,25,ink,k===3||k===7?700:500,'end');
      line(131,y(k),144,y(k),muted,2);
    }
    label(48,y(8),'Hz',27,muted,700);
    for(let t=0.5;t<4;t+=1) {
      line(x(t),mid+233,x(t),mid+242,muted,2);
      label(x(t),mid+260,t,25,ink);
    }
    label(617,mid+260,'s',26,muted,700);
  }
  line(25,742,655,742,light,2);
  label(26,779,'Full record',27,ink,700,'start');
  label(652,779,'|DFT(A)| = |DFT(B)|',27,ink,700,'end');
  const freq=f=>91+34*f;
  line(freq(0),885,freq(16),885,light,2);
  for(let k=0;k<=64;k++) line(freq(k/4),885,freq(k/4),885-2.25*global[k],ink,4);
  label(70,813,32,25,muted,500,'end');
  label(70,885,0,25,muted,500,'end');
  for(const f of [0,3,7,12,16]) label(freq(f),913,f,26,ink);
  label(39,913,'Hz',25,muted,700);
  save(fft,'arrival',943,'Reversing the samples swaps the order of the 3 and 7 Hz bands in a spectrogram, but preserves the full-record DFT magnitude.');
}

function cycle() {
  const C=[[3,1,9],[9,3,1],[1,9,3]];
  const total=p=>p.reduce((sum,j,i)=>sum+C[i][j],0);
  const swaps=choices.filter(p=>p.filter((j,i)=>j===i).length===1);
  assert.deepEqual(swaps.map(total),[13,13,13]);
  assert.equal(Math.min(...choices.map(total)),3);
  rect(0,0,680,506,paper);
  for (const x of [229,451]) line(x,18,x,488,light);
  const panels=[
    ['Start',[0,1,2],muted],
    ['Swap A, B',[1,0,2],orange],
    ['3-cycle',[1,2,0],blue]
  ];
  panels.forEach(([title,p,color],k)=>{
    const cx=118+222*k, x=i=>cx+(i-1)*73;
    label(cx,34,title,29,color,700);
    p.forEach((j,i)=>{
      const c=k===1&&j===i?muted:color;
      // Interrupt the lower stroke at a crossing; a crossing is not a join.
      line(x(i),91,x(j),205,paper,14);
      line(x(i),91,x(j),205,c,5);
    });
    p.forEach((j,i)=>{
      const c=k===1&&j===i?muted:color;
      dot(x(i),91,25,c);
      label(x(i),91,'ABC'[i],28,white,700);
      dot(x(j),205,23,white,c,4);
      label(x(j),205,j+1,28,c,700);
    });
    const column=j=>cx-34+54*j;
    p.forEach((j,i)=>{
      const y=304+52*i;
      label(cx-84,y,'ABC'[i],25,muted,700);
      label(column(i),254,i+1,25,muted,700);
      C[i].forEach((v,l)=>{
        const c=k===1&&j===i?muted:color;
        rect(column(l)-25,y-24,50,48,j===l?c:'#e6edf2',4);
        label(column(l),y,v,30,j===l?white:ink,j===l?700:500);
      });
    });
    label(cx,468,p.map((j,i)=>C[i][j]).join(' + ')+' = '+total(p),27,color,700);
  });
  save(assignment,'cycle',506,'The diagonal costs 9. Each individual swap costs 13; a three-way exchange costs 3.');
}

function network() {
  const order=[0,4,2,6,1,5,3,7];
  const rows=order.map((_,n)=>n);
  const y=i=>98+67*i;
  const stages=[[90,228],[228,365],[457,590]];
  // Each destination reads from its own slot and the slot one half-block away.
  // Trace both selected outputs backwards, without changing the DIT wiring.
  const active=[null,null,null,new Set([1,5])];
  for (let s=2;s>=0;s--) {
    active[s]=new Set([...active[s+1]].flatMap(i=>[i,i^(1<<s)]));
  }
  assert.equal(active[0].size,8);
  assert.deepEqual([...active[2]].sort(),[1,5]);
  // Every impulse must propagate with the same phase as the direct DFT.
  for (const n of rows) {
    let signal=order.map(i=>[Number(i===n),0]);
    for(let s=0;s<3;s++) {
      const stride=1<<s;
      signal=rows.map(i=>{
        const [a,b]=signal[i&~stride], [c,d]=signal[i|stride];
        const t=-Math.PI*(i%(2*stride))/stride;
        return [a+c*Math.cos(t)-d*Math.sin(t),b+d*Math.cos(t)+c*Math.sin(t)];
      });
    }
    signal.forEach(([a,b],k)=>{
      const t=-2*Math.PI*k*n/8;
      assert(Math.hypot(a-Math.cos(t),b-Math.sin(t))<1e-12);
    });
  }
  rect(0,0,680,614,paper);
  const shade=i=>i<4?blue:orange;
  stages.forEach(([a,b],s)=>{
    label((a+b)/2,37,(2<<s)+'-point',28,ink,700);
    arrow(a+7,65,b-7,65,muted,2.5,11);
    const wires=rows.flatMap(j=>[j,j^(1<<s)].map(i=>({i,j,hot:active[s+1].has(j)})));
    for(const {i,j} of wires) line(a,y(i),b,y(j),'#abbecd',2.8);
    for(const {i,j,hot} of wires) {
      if(!hot) continue;
      line(a,y(i),b,y(j),paper,10);
      line(a,y(i),b,y(j),shade(i),4.7);
    }
  });
  rows.forEach(i=>{
    label(69,y(i),'x['+order[i]+']',29,ink,500,'end');
    label(611,y(i),'X['+i+']',29,ink,active[3].has(i)?700:500,'start');
    if(active[2].has(i)) label(411,y(i),i===1?'E[1]':'O[1]',28,shade(i),700);
    else line(365,y(i),457,y(i),'#abbecd',2.8);
    [90,228,365,457,590].forEach((x,j)=>{
      const stage=[0,1,2,2,3][j];
      const hot=active[stage].has(i);
      dot(x,y(i),hot?8:6,hot?(stage===3?ink:shade(i)):'#758ea2',paper,1.8);
    });
  });
  save(fft,'network',614,'Eight-point radix-2 FFT: four butterflies per stage, with the dependencies of X[1] and X[5] highlighted. Weights omitted.');
}

assignmentCover();
trade();
prices();
route();
fftCover();
wheel();
roots();
butterfly();
arrival();
cycle();
network();
