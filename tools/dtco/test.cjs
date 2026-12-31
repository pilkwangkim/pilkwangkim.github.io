// Regression cases from the worked examples. Run after build.cjs.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
global.window={};
require('../../assets/js/dtco-models.js');
const models=window.dtcoModels;
// Check registration, lengths and clearances on the emitted metal plans.
{
  const plans=models['01'].diagrams[4].draw().split('<g transform="translate(').slice(1);
  assert.equal(plans.length,2);
  const boxes=(s,fill)=>[...s.matchAll(/<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"[^>]*fill="([^"]+)"/g)]
    .filter(m=>m[5]===fill).map(m=>m.slice(1,5).map(Number));
  const runs=plans.map((s,i)=>{
    const [[sx,sy,sw,sh],[tx,ty,tw,th]]=boxes(s,'#104881');
    const [[mx,my,mw,mh]]=boxes(s,'#89441d');
    const [[hx,hy,hw,hh]]=boxes(s,'url(#pin-space)');
    const [x,y,elbow,end,last,w]=s.match(/<path d="M(\d+) (\d+) V(\d+)(?: H(\d+) V(\d+))?"[^>]*stroke-width="(\d+)"/).slice(1).map(Number);
    const pitch=sw-tw, target=tx+tw/2;
    assert.equal(y,sy+sh/2);
    assert.equal(last||elbow,ty+th/2);
    assert.equal(end||x,target);
    assert.equal(x,sx+sw-tw/2);
    assert.equal(x-target,i?0:pitch);
    assert(sy+sh<hy && ty>hy+hh && x-w/2>hx+hw && elbow-w/2>hy+hh);
    assert.equal(my-hy,hx+hw-mx-mw);
    assert.equal(my-hy,hy+hh-my-mh);
    // The rejected shortcut misses the wire but intrudes into its spacing envelope.
    assert(x-pitch-w/2>mx+mw && x-pitch-w/2<hx+hw);
    assert.equal((ty+th/2-y+x-target)/pitch,i?5:6);
    return [sx,sy,sw,sh,mx,my,mw,mh,hx,hy,hw,hh,x,y,w,ty,tw,th];
  });
  assert.deepEqual(runs[0],runs[1]);
}
const render=(k,v,kr=false)=>models[k].render(v,kr);
// Inspect the finished SVG, not just the quantities used to construct it.
// A rail coincident with a clip boundary loses half its stroke.
let frames=0;
function checkFrames(svg,id) {
  for(const frame of svg.matchAll(/<svg [^>]*viewBox="([^"]+)" overflow="hidden">([\s\S]*?)<\/svg>/g)){
    frames++;
    const [x,y,w,h]=frame[1].split(' ').map(Number);
    for(const shape of frame[2].matchAll(/<(?:polyline|polygon) points="([^"]+)"([^>]*)>/g)){
      const half=Number(shape[2].match(/stroke-width="([^"]+)"/)?.[1]??0)/2;
      for(const p of shape[1].split(' ')){
        const [a,b]=p.split(',').map(Number);
        assert(Math.min(a-x,b-y,x+w-a,y+h-b)>=half+5,id+': insufficient clearance at '+p);
      }
    }
  }
}
const yLabels=s=>[...s.matchAll(/<text [^>]*text-anchor="end"[^>]*>(-?[\d.]+)<\/text>/g)].map(m=>+m[1]);
{
  for(const ko of [false,true])for(const v of [{x:0,b:1.5},{x:.8,b:.5},...models['02'].cases.map(c=>c.inputs)]){
    const a=render('02',v,ko),b=models['02'].render(v,ko,true);
    assert.deepEqual(yLabels(a.charts[0]),[0,.5,2,10,50,250]);
    assert.deepEqual(yLabels(b.charts[0]),[0,50,100,150,200,250]);
    assert.equal(a.readout,b.readout);
    assert.equal(a.charts[1],b.charts[1]);
    checkFrames(b.charts[0],'02 linear');
  }
}
// A step up in resistance must not look like a reduction in time saved.
// SVG y increases downwards. Compare coordinates, not just text outputs.
const endpoint=(svg,color)=>[...svg.matchAll(/<polyline points="([^"]+)" [^>]+stroke="([^"]+)"[^>]*>/g)]
  .find(m=>m[2]===color&&!m[0].includes('stroke-width="0"'))[1].split(' ').at(-1).split(',').map(Number);
{
  const [a,b]=[2,2.1].map(r=>render('13',{L:600,d:400,r}));
  assert.match(a.readout,/15\.6/);
  assert.match(b.readout,/16\.38/);
  assert.deepEqual(endpoint(b.charts[1],'#104881'),endpoint(a.charts[1],'#104881'));
  assert(endpoint(b.charts[1],'#b34b00')[1]<endpoint(a.charts[1],'#b34b00')[1]);
  const [u,v]=[.8,1.4].map(mu=>render('09',{c:1.25,mu}).charts);
  assert.deepEqual(u[1],v[1]);
  assert(endpoint(v[0],'#104881')[1]<endpoint(u[0],'#104881')[1]);
  const [early,late]=[3,15].map(g=>endpoint(render('22',{g,v:.8}).charts.at(-1),'#b34b00'));
  assert.equal(early[1],late[1]);
  assert(early[0]<297 && late[0]>297);
}
assert.match(render('01',{c:2,i:110,b:1.3}).readout,/A: 12.00 ps, B: 12.00/);
assert.match(render('02',{x:.4,b:1}).readout,/0.4000 V, I = 11.475/);
// Independent values from the notebook's voltage-balance / slope bisections.
// Also check that the two dots, not just the reported numbers, use the roots.
{
  const {il,ih,ol,oh}=models['02'].noiseLimits();
  const vtc=models['02'].diagrams[1].draw();
  const grid=[...vtc.matchAll(/<line x1="([\d.]+)" y1="([\d.]+)" [^>]*stroke-width="1"/g)];
  const [x0,x1,y0,y1]=[+grid[0][1],+grid[4][1],+grid[5][2],+grid[9][2]];
  const markers=[...vtc.matchAll(/<circle cx="([\d.]+)" cy="([\d.]+)" r="5" fill="#b34b00"/g)];
  assert.equal(markers.length,2);
  for(const [i,[vin,vout,ref]] of [[il,oh,.3609060162],[ih,ol,.4390939838]].entries()){
    assert(Math.abs(vin-ref)<1e-8);
    assert(Math.abs(+markers[i][1]-(x0+(x1-x0)*vin/.8))<.001);
    assert(Math.abs(+markers[i][2]-(y0+(y1-y0)*vout/.8))<.001);
  }
  assert(Math.abs(il-ol-.32350652)<1e-7 && Math.abs(oh-ih-.32350652)<1e-7);
}
const ref=[[5.72755,13.5059,26.4702],[10.6286,18.3958,31.3532],[21.6984,34.0973,47.7002]];
for(const [i,r] of [2,20,80].entries())for(const [j,c] of [2,5,10].entries()){
  const sim=Number(render('03',{r,c}).readout.match(/= ([.\d]+)/)[1]);
  assert.equal(sim,Number(ref[i][j].toFixed(2)), '03: match the published table at '+r+' ps / '+c+' fF');
}
for(const [r,i] of [[2,'148.0'],[20,'108.0'],[80,'57.1']]){
  const trace=render('03',{r,c:5});
  assert(trace.readout.endsWith('Iavg = '+i+' µA, Ieff = 77.25 µA'));
  assert(trace.charts[1].includes('DC mean: 77.25 µA'));
}
for(const [d,peak] of [[0,80],[20,60]]){
  const output=render('04',{d,k:.5,s:-.8}).readout;
  assert(output.includes('1.60 fC')&&output.includes(peak+'.0 µA'));
}
// A disabled control must really be immaterial, including on the plots.
for(const [key,start,end] of [
  ['d',{s:0,d:-20,k:.5},{s:0,d:20,k:.5}],
  ['k',{s:.8,d:0,k:.1},{s:.8,d:0,k:1}]
]){
  const a=render('04',start),b=render('04',end);
  assert.equal(a.inactive,key);
  assert.deepEqual(a,b);
}
assert.equal(render('04',{s:.8,d:20,k:1}).inactive,null);
// Integrate the prescribed drain motion independently, in fC and ps.
for (let d=0;d<=14;d+=.5) {
  const r=render('04b',{onset:d});
  const times=[...r.readout.matchAll(/[AB]: ([0-9.]+) ps/g)].map(m=>Number(m[1]));
  assert.equal(times.length,2);
  for (const [i,t] of times.entries()) {
    const q=(i ? .110 : .100)*t-.020*Math.max(0,t-d);
    assert(Math.abs(q-(i?1.22:1.10))<.00006);
  }
  assert.equal(Math.sign(times[1]-times[0]),Math.sign(d-7));
}
// Look at the physical marker, not the text or legend. A move across a
// crossover must change sides; equal values must land exactly on zero.
function offset(k,v) {
  const svg=render(k,v).charts.at(-1);
  assert(svg.includes('expanded near zero'));
  const dots=[...svg.matchAll(/<circle cx="([\d.]+)" cy="[\d.]+" r="8"/g)];
  assert.equal(dots.length,1);
  return Number(dots[0][1])-280;
}
assert.equal(offset('10',{r:.8,u:.50}),0);
assert(offset('10',{r:.8,u:.48}) < -20);
assert(offset('10',{r:.8,u:.52}) > 20);
assert(offset('13',{L:375,d:400,r:2}) < -12);
assert(offset('13',{L:380,d:400,r:2}) > 12);
assert(offset('17',{x:1,m:4,q:0})<0);
assert.equal(offset('17',{x:1,m:4,q:0}),offset('17',{x:1,m:4,q:1}));
assert(offset('20',{c:14,r:.6})<0);
assert.equal(offset('20',{c:15,r:1}),0);
assert(offset('20',{c:14,r:.95})>0);
assert.match(render('14',{s:15,c:6}).readout,/22.3482 ps, Slew 22.5111/);
assert.match(render('14',{s:12,c:5}).readout,/18.3958 ps, Slew 18.7235/);
assert.match(render('16',{a:4,u:40,n:22}).readout,/Available 22/);
// Reading H off the diagram and applying floor(H / 2) - 2 must work at
// every setting, especially just below 42 µm (21% saving, 43% utilization).
for(let a=0;a<=30;a++)for(let u=40;u<=85;u++){
  const svg=render('16',{a,u,n:19}).charts[0];
  const side=Number(svg.match(/>([\d.]+) µm</)[1]);
  const capacity=Math.floor(Math.sqrt(960*(100-a)/u)/2)-2;
  assert.equal(Math.floor(side/2)-2,capacity,'16: displayed side at '+a+'%, '+u+'%');
  assert(svg.includes('>'+capacity+' tracks available<'));
  assert(svg.includes('>'+Math.max(0,19-capacity)+' blocked<'));
}
assert.match(render('20',{c:5,r:1}).readout,/X1 = X2 : 32.578/);
const status=r=>[...render('20',{c:14,r}).charts[1].matchAll(/>(Pass|Late)</g)].map(m=>m[1]);
assert.deepEqual(status(1),['Late','Late','Late','Late']);
assert.deepEqual(status(.6),['Late','Pass','Pass','Late']);
// Paired X2/X3 estimates: the single-pole ranking survives, acceptance need not.
for(const [c,expected] of [[14,[.332,.077,.424,.153]],[14.1,[.193,-.061,.332,.060]],[14.2,[.054,-.200,.239,-.032]]]){
  const panel=render('20',{c,r:.6}).charts[0];
  const zero=+panel.match(/<text x="([\d.]+)"[^>]*>0<\/text>/)[1];
  const readings=[...panel.matchAll(/>([+−]\d+\.\d{3})<\/text>/g)].map(m=>+m[1].replace('−','-'));
  assert.deepEqual(readings,expected);
  const positions=[...panel.matchAll(/<circle cx="([\d.]+)" cy="[\d.]+" r="8"/g)].map(m=>+m[1]);
  assert.deepEqual(positions.map(x=>Math.sign(x-zero)),expected.map(Math.sign));
}
assert.match(render('22',{g:9,v:.8}).readout,/220.0 mV.*280.0 mV/);
// With g_d fixed at 0.90 mS, g_eq = g_d/(1 + g_d/g_a).
// The initial current and time to 50 mV must change in opposite directions.
for(const g of [3,9,15])for(const ko of [false,true]){
  const {note}=render('22',{g,v:.8},ko);
  const geq=.90/(1+g);
  assert(note.includes((800*geq).toFixed(1)+' µA'));
  assert(note.includes((-20/geq*Math.log1p(-.05/.8)).toFixed(2)+' ps'));
}
for(const l of [0,12])assert.match(render('22b',{l,b:l,t:20}).readout,/60.00 mV ≥/);
for(const [b,mv,sign] of [[10,50,'≥'],[12,48,'<']]){
  assert(render('22b',{l:0,b,t:20}).readout.includes(mv+'.00 mV '+sign));
}
const last=render('23',{n:8,w:2});
assert.match(last.readout,/63\.201 ps,\s+x = 25/);
assert(!last.charts.some(s=>s.includes('Next query')));
// 23b: a forecast changes only the expected gain, never the observed set.
for(let k=1;k<12;k++){
  const views=[0,1,2,3].map(result=>render('23b',{k,result}));
  assert(views[0].readout.includes(k===8?'Tie':(k>8?'A (':'B (')));
  views.forEach(({charts,note},i)=>{
    assert.equal(charts[0],views[0].charts[0]);
    assert.equal(charts[1],render('23b',{k:6,result:i}).charts[1]);
    assert.equal(charts[1].includes('A over limit'),i===2);
    assert.equal(charts[1].includes('#ffe3c3'),i===1||i===3);
    if(i)assert(note.includes('gain: '+[0,30,0,20][i]+' mW'));
  });
}
// 18: the two fixed-layout rows must depict identical wire widths.
const fixedRoutes = [...models['18'].diagrams[1].draw().matchAll(/<polyline [^>]*stroke-width="([^"]+)"/g)];
assert.equal(fixedRoutes.length,4);
assert.deepEqual(fixedRoutes.slice(0,2).map(m=>m[1]),fixedRoutes.slice(2).map(m=>m[1]));
// 19: even without a buffer D₂ ends at a receiver output, not on the
// shared wire. Trace the lower branch through every triangle to its arrow.
{
  const s=models['19'].diagrams[0].draw();
  const forks=[...s.matchAll(/M(\d+) \d+H\d+V(\d+)H(\d+)"/g)];
  assert.equal(forks.length,2);
  for(const [i,[,gateX,y,branchEnd]] of forks.entries()){
    const gates=[...s.matchAll(new RegExp('M(\\d+) [\\d.]+ L(\\d+) '+y+' L\\1 [\\d.]+ Z','g'))];
    assert.equal(gates.length,i+1);
    assert.equal(gates[0][1],branchEnd);
    assert.equal(gates.at(-1)[1],gateX);
    if(i)assert(s.includes('<line x1="'+gates[0][2]+'" y1="'+y+'" x2="'+gateX+'" y2="'+y+'"'));
    assert(s.includes('<line x1="'+gates.at(-1)[2]+'" y1="'+y+'"'));
  }
}
// The buffer at size 2 becomes affordable exactly at 9 mW.
assert.match(render('19',{a:3,p:8.5}).readout,/b = 0.*84 ps/);
assert.match(render('19',{a:3,p:9}).readout,/b = 1.*71 ps/);
const data=JSON.parse(fs.readFileSync('_data/dtco.json')).articles;
// Compare the complete grid and ticks before each nested plot viewport.
const axes=charts=>charts.flatMap(svg=>svg.split(' overflow="hidden">').slice(0,-1)
  .map(prefix=>prefix.slice(prefix.lastIndexOf('<text x="15" y="28"'))));
let count=0,corners=0;
for(const [k,d] of Object.entries(models)){
  assert.equal(d.diagrams.length,data[k].diagrams.length);
  d.diagrams.forEach((diag,i)=>{
    const svg=diag.draw();
    assert.equal(svg,fs.readFileSync('.'+data[k].diagrams[i].src,'utf8').trim());
    checkFrames(svg,k+' plate '+(i+1));
  });
  const v=Object.fromEntries(d.controls.map(c=>[c[0],c[6]]));
  const baseline=axes(d.render(v,false).charts);
  const combinations=d.controls.reduce((rows,[key,,,lo,hi,,mid])=>
    rows.flatMap(r=>[lo,mid,hi].map(n=>({...r,[key]:n}))),[{}]);
  for(const input of combinations){
    const charts=d.render(input,false).charts;
    assert.deepEqual(axes(charts),baseline,k+' scale changed at '+JSON.stringify(input));
    checkFrames(charts.join(''),k+' '+JSON.stringify(input));
    corners++;
  }
  assert.equal(d.cases.length,3);
  const visual=new Set();
  for (const {inputs:z,label} of d.cases){
    assert.equal(label.length,2);
    for(const [key,,,lo,hi,step] of d.controls) {
      const ix=(z[key]-lo)/step;
      assert(z[key]>=lo&&z[key]<=hi&&Math.abs(ix-Math.round(ix))<1e-6,k+': '+key);
    }
    const charts=d.render(z,false).charts;
    assert.deepEqual(axes(charts),baseline,k+' preset changed axes');
    assert.deepEqual(charts,d.render(z,true).charts);
    visual.add(charts.join('').replace(/<text[^>]*>.*?<\/text>/g,''));
  }
  assert.equal(visual.size,d.cases.length,'unchanged geometry in '+k);
  d.render(v,false).charts.forEach((chart,i)=>assert.equal(chart,fs.readFileSync('.'+data[k].plots[i].src,'utf8').trim()));
  for(const [key,,,lo,hi,step] of d.controls){
    let last;
    for(let j=0;j<=Math.round((hi-lo)/step);j++){
      v[key]=+(lo+step*j).toFixed(7);
      const r=d.render(v,false),kr=d.render(v,true);
      checkFrames(r.charts.join(''),k+' '+key+'='+v[key]);
      assert.deepEqual(axes(r.charts),baseline,k+' scale changed at '+key+'='+v[key]);
      assert.deepEqual(r.charts,kr.charts,k+' mismatched plots');
      const shape=r.charts.join('').replace(/<text[^>]*>.*?<\/text>/g,'');
      assert.notEqual(shape,last,k+': unchanged plot at '+key+'='+v[key]);
      last=shape;
      for(const s of [r,kr])assert(!/NaN|Infinity|undefined/.test(JSON.stringify(s)),k+' invalid lab result');
      count++;
    }
    v[key]=d.controls.find(c=>c[0]===key)[6];
  }
}
assert(frames>1000);
console.log('All worked regression cases passed;',count,'paired slider settings;',corners,'joint settings;',frames,'plot frames.');
