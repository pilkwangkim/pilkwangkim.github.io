// Regression cases from the worked examples. Run after build.cjs.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
global.window={};
require('../../assets/js/dtco-models.js');
const models=window.dtcoModels;
const render=(k,v,kr=false)=>models[k].render(v,kr);
assert.match(render('01',{c:2,i:110,b:1.3}).readout,/A: 12.00 ps · B: 12.00/);
assert.match(render('02',{x:.4,b:1}).readout,/0.4000 V · I = 11.475/);
const ref=[[5.72755,13.5059,26.4702],[10.6286,18.3958,31.3532],[21.6984,34.0973,47.7002]];
for(const [i,r] of [2,20,80].entries())for(const [j,c] of [2,5,10].entries()){
  const sim=Number(render('03',{r,c}).readout.match(/= ([.\d]+)/)[1]);
  assert.equal(sim,Number(ref[i][j].toFixed(2)), '03: match the published table at '+r+' ps / '+c+' fF');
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
assert.match(render('14',{s:15,c:6}).readout,/22.3482 ps · Slew 22.5111/);
assert.match(render('16',{a:4,u:40,n:22}).readout,/Available 22/);
assert.match(render('20',{c:5,r:1}).readout,/X1 = X2 : 32.578/);
assert.match(render('22',{g:9,v:.8}).readout,/220.0 mV.*280.0 mV/);
for(const l of [0,12])assert.match(render('22b',{l,b:l,t:20}).readout,/60.00 mV ≥/);
for(const [b,mv,sign] of [[10,50,'≥'],[12,48,'<']]){
  assert(render('22b',{l:0,b,t:20}).readout.includes(mv+'.00 mV '+sign));
}
const last=render('23',{n:8,w:2});
assert.match(last.readout,/63\.201 ps\s+·\s+x = 25/);
assert(!last.charts.some(s=>s.includes('Next query')));
// 18: the two fixed-layout rows must depict identical wire widths.
const fixedRoutes = [...models['18'].diagrams[1].draw().matchAll(/<polyline [^>]*stroke-width="([^"]+)"/g)];
assert.equal(fixedRoutes.length,4);
assert.deepEqual(fixedRoutes.slice(0,2).map(m=>m[1]),fixedRoutes.slice(2).map(m=>m[1]));
// 19: the buffer at size 2 becomes affordable exactly at 9 mW.
assert.match(render('19',{a:3,p:8.5}).readout,/b = 0.*84 ps/);
assert.match(render('19',{a:3,p:9}).readout,/b = 1.*71 ps/);
const data=JSON.parse(fs.readFileSync('_data/dtco.json')).articles;
let count=0;
for(const [k,d] of Object.entries(models)){
  assert.equal(d.diagrams.length,data[k].diagrams.length);
  d.diagrams.forEach((diag,i)=>assert.equal(diag.draw(),fs.readFileSync('.'+data[k].diagrams[i].src,'utf8').trim()));
  const v=Object.fromEntries(d.controls.map(c=>[c[0],c[6]]));
  assert.equal(d.cases.length,3);
  const visual=new Set();
  for (const {inputs:z,label} of d.cases){
    assert.equal(label.length,2);
    for(const [key,,,lo,hi,step] of d.controls) {
      const ix=(z[key]-lo)/step;
      assert(z[key]>=lo&&z[key]<=hi&&Math.abs(ix-Math.round(ix))<1e-6,k+': '+key);
    }
    const charts=d.render(z,false).charts;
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
console.log('All worked regression cases passed;',count,'paired slider settings.');
