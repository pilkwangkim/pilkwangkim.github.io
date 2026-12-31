'use strict';
// Rebuild the spare-allocation figures with node tools/memory-repair/yield.cjs.
const fs = require('node:fs');
const {resolve} = require('node:path');
const assert = require('node:assert/strict');
const {svg, line, rect, path, text, circle, arrow} = require('../dtco/graphics.cjs')();
const out = resolve(__dirname,'../../assets/img/posts/memory-repair');
fs.mkdirSync(out,{recursive:true});
const ink='#162e43', muted='#465e71', grid='#cddbe6', white='#fff', wash='#f2f6fa';
const blue='#155997', orange='#b34e13', red='#ad2949', teal='#13695f', ice='#dcecfb', sand='#ffead3';
const label=(x,y,t,c=ink,s=21,a='middle',w=600)=>text(x,y,t,s,c,a,w);
const seq=n=>Array.from({length:n},(_,i)=>i+1);
const times=(x,y,r,c)=>path('M'+(x-r)+' '+(y-r)+'l'+(r*2)+' '+(r*2)+'m0 '+(-2*r)+'l'+(-2*r)+' '+(2*r),c,3.8);
const mix='<defs><pattern id="mix" width="12" height="12" patternUnits="userSpaceOnUse">'+
  rect(0,0,12,12,ice,'none')+path('M-3 3L3 -3 M0 12L12 0 M9 15L15 9',sand,7)+'</pattern></defs>';
function save(id,h,title,body){
  const file=resolve(out,id+'.svg');
  const figure=svg(h,'<title>'+title+'</title>'+body).replaceAll('><','>\n<')+'\n';
  if(!fs.existsSync(file)||fs.readFileSync(file,'utf8')!==figure) fs.writeFileSync(file,figure);
}

// Same binomial model as Lab 07. The contribution from each new spare row
// is exactly the probability that this many distinct rows have defects.
{
  const n=1024, p=1e-6, a=-Math.log1p(-p), t=p/(1-p), rowOdds=Math.expm1(n*a);
  const y0=Math.exp(-a*n*n), pairs=n*(n-1)/2;
  const rowOnly=[y0];
  let prob=y0;
  for (const k of seq(3)) {
    prob*=(n-k+1)*rowOdds/k;
    rowOnly.push(rowOnly[k-1]+prob);
  }
  const oneEach=y0*(1+n*n*t+2*n*(rowOdds-n*t)+n*n*(1+t)*Math.expm1((n-1)*a)**2-2*(pairs*t)**2);
  const counts=[...rowOnly,oneEach];
  assert.deepEqual(counts.map(v=>(100*v).toFixed(2)),['35.04','71.81','91.07','97.80','91.09']);
  const x0=118, x1=435, X=v=>x0+(x1-x0)*v;
  let z=label(16,27,'Array yield',ink,22,'start')+label(543,27,'1 Mibit, p = 1 ppm',muted,20,'end');
  for (const tick of [0,.25,.5,.75,1]) {
    z+=line(X(tick),72,X(tick),289,grid,1.5)+label(X(tick),62,100*tick+'%',muted,19);
  }
  for(const [i,v] of counts.entries()){
    const y=90+45*i,c=i===4?orange:blue;
    z+=label(103,y+7,['None','1R','2R','3R','1R + 1C'][i],i===4?orange:ink,21,'end')
      +rect(x0,y-13,X(v)-x0,26,c,'none')
      +label(541,y+7,(100*v).toFixed(2)+'%',c,22,'end');
  }
  // Use position, not bar length, for this expanded percentage scale.
  const zoom=pct=>82+(pct-91.06)*9900;
  const a2=zoom(100*rowOnly[2]), ab=zoom(100*oneEach);
  z+=line(20,309,540,309,grid,2)+label(280,340,'Two spares: expanded scale',ink,21)
    +label(a2,375,'2R',blue,21)+label(ab,375,'1R + 1C',orange,21)
    +line(82,396,478,396,muted,2);
  for (const tick of [91.06,91.08,91.10]) {
    const x=zoom(tick);
    z+=line(x,389,x,404,muted,2)+label(x,433,tick.toFixed(2)+'%',muted,20);
  }
  z+=circle(a2,396,8,blue)+rect(ab-8,388,16,16,orange,'none');
  save(17,448,'Yield with zero to three spare rows or a spare row and column',z);
}

// The same two failed cells are covered by either cross. A third failure
// at one crossing belongs only to that cross; the other choice now misses it.
{
  const d=47;
  const base=[[1,1],[3,3]], extra=[1,3];
  const covers=(f,r,c)=>f.every(([i,j])=>i===r||j===c);
  let z=mix;
  for (const [panel,faults] of [base,[...base,extra]].entries()) {
    const y=65+263*panel;
    const solutions=seq(3).flatMap(r=>seq(3).filter(c=>covers(faults,r,c)).map(c=>[r,c]));
    assert.deepEqual(solutions,panel?[[1,3]]:[[1,3],[3,1]]);
    z+=label(280,y-37,panel?'Add a fault at R1C3':'Two faults on a diagonal',ink,23);
    for(const [k,[row,col]] of [[1,3],[3,1]].entries()) {
      const x=82+264*k;
      for(const r of seq(3)) {
        for(const c of seq(3)) {
          const fill=r===row&&c===col?'url(#mix)':r===row?ice:c===col?sand:white;
          z+=rect(x+d*(c-1),y+d*(r-1),d,d,fill,grid,0,1.6);
        }
        z+=label(x-11,y+d*(r-.5)+7,'R'+r,r===row?blue:muted,19,'end')
          +label(x+d*(r-.5),y-9,'C'+r,r===col?orange:muted,19);
      }
      z+=rect(x,y+d*(row-1),3*d,d,'none',blue,0,3)
        +rect(x+d*(col-1),y,d,3*d,'none',orange,0,3);
      for(const [i,j] of faults){
        const cx=x+d*(j-.5), cy=y+d*(i-.5), missed=i!==row&&j!==col;
        if(missed) z+=circle(cx,cy,18,red);
        z+=times(cx,cy,missed?8:10,missed?white:ink);
      }
      const works=covers(faults,row,col);
      z+=label(x+1.5*d,y+169,'R'+row+' + C'+col+': '+(works?'covers all':'misses one'),works?teal:red,20);
    }
  }
  save(18,513,'Two possible cross centers reduce to one with a third fault',z);
}

// Fault positions and tie-breaking match the default map in Lab 08.
{
  const faults=[[1,2],[1,6],[3,3],[3,7]], d=24;
  let z='';
  for(const pooled of [false,true]) {
    const y=pooled?321:74;
    const assigned=pooled?[1,3]:[1];
    const misses=faults.filter(([r])=>!assigned.includes(r)).length;
    assert.equal(misses,pooled?0:2);
    z+=label(17,y-47,pooled?'Two shared spares':'One spare per bank',ink,22,'start')
      +label(542,y-47,misses?'2 faults left':'All covered',misses?red:teal,21,'end');
    for(const [k,name] of ['A','B'].entries()){
      const x=50+279*k;
      z+=label(x+4*d,y-13,'Bank '+name,muted,21);
      for(const r of seq(4)) {
        const top=y+(r-1)*d, cy=top+d/2, id=k===0?assigned.indexOf(r):-1;
        for(const c of seq(8)) z+=rect(x+(c-1)*d,top,d,d,id>=0?ice:white,grid,0,1.6);
        z+=label(x-8,cy+6,'R'+r,id>=0?blue:muted,18,'end');
        if (id>=0) z+=rect(x,top,d*8,d,'none',blue,0,2.6)+label(x+d*8+8,cy+6,'S'+(id+1),blue,18,'start');
      }
      if (k===0) for(const [r,c] of faults){
        const cx=x+(c-.5)*d, cy=y+(r-.5)*d, missed=!assigned.includes(r);
        if(missed) z+=circle(cx,cy,10,red);
        z+=missed?times(cx,cy,4.8,white):
          path('M'+(cx-6)+' '+cy+'l4 5l9 -11',blue,3.3);
      }
      const labelX=x+4*d;
      if (!pooled) z+=line(x-18,y+112,x+8*d+18,y+112,muted,2)
        +label(labelX,y+137,k?'S2: unused':'S1: A / R1',k?muted:blue,20);
    }
    if (pooled) z+=line(32,y+112,539,y+112,blue,3)
      +label(199,y+137,'S1: A / R1',blue,20)+label(361,y+137,'S2: A / R3',blue,20);
    else z+=line(280,y-28,280,y+142,grid,2)+line(17,y+155,542,y+155,grid,2);
  }
  save(19,474,'Sharing two row spares lets both replace rows in bank A',z);
}

// Entries are probabilities over ALL arrays. Three or more faulty rows in
// either bank preclude repair; truncating the grid does not renormalize it.
{
  const n=512, logQ=1024*Math.log1p(-1e-6), bad=-Math.expm1(logQ);
  const p=[1,n,n*(n-1)/2].map((choose,k)=>choose*bad**k*Math.exp((n-k)*logQ));
  const pct=v=>(100*v).toFixed(2)+'%';
  const hatch='<defs><pattern id="shared" width="12" height="12" patternUnits="userSpaceOnUse">'+
    rect(0,0,12,12,sand,'none')+path('M-3 3L3 -3 M0 12L12 0 M9 15L15 9','#f1c092',3)+'</pattern></defs>';
  const x=132,y=111,w=135,h=72;
  let z=hatch+label(17,30,'Faulty rows per bank',ink,23,'start')+
    label(542,30,'1 Mibit, p = 1 ppm',muted,20,'end')+
    label(x+1.5*w,67,'Bank B',ink,23)+
    '<g transform="translate(61 219) rotate(-90)">'+label(0,8,'Bank A',ink,23)+'</g>';
  let both=0,extra=0;
  for(const [a,pa] of p.entries()){
    z+=label(109,y+(a+.5)*h+8,a,muted,23)+label(x+(a+.5)*w,98,a,muted,23);
    for(const [b,pb] of p.entries()){
      const cx=x+b*w,cy=y+a*h,prob=pa*pb;
      const local=a<2&&b<2, sharedOnly=!local&&a+b===2;
      if(local) both+=prob;
      if(sharedOnly) extra+=prob;
      z+=rect(cx,cy,w,h,local?ice:sharedOnly?sand:wash,white,0,4);
      if(sharedOnly) z+=rect(cx+2,cy+2,w-4,h-4,'url(#shared)',orange,0,3)+
        rect(cx+16,cy+18,w-32,h-36,sand,'none');
      z+=label(cx+w/2,cy+h/2+8,pct(prob),local?blue:sharedOnly?orange:muted,23);
    }
  }
  assert.deepEqual([both,extra,both+extra].map(pct),['81.45%','9.62%','91.07%']);
  z+=rect(x+1.5,y+1.5,2*w-3,2*h-3,'none',blue,0,3);
  for(const [left,fill,border,color,key] of [
    [17,ice,blue,blue,'Both designs'],[218,'url(#shared)',orange,orange,'Shared only'],[412,wash,grid,muted,'Neither']
  ]) {
    z+=rect(left,353,29,23,fill,border,0,2.5)+label(left+39,373,key,color,21,'start');
  }
  save('bank-yield',397,'Array yield by faulty row counts in banks A and B. Only sharing covers (2, 0) and (0, 2).',z);
}

// Draw the new cells at exactly the pitch of the original 4 by 8 array.
{
  const x=74,y=77,d=43,m=4,n=8,X=x+n*d,Y=y+m*d;
  const dimension=(x0,y0,x1,y1,c)=>arrow(x0,y0,x1,y1,c,2)+arrow(x1,y1,x0,y0,c,2);
  let z=mix;
  const counts=[0,0,0,0];
  for(const r of seq(m+1)) for(const c of seq(n+1)){
    const type=Number(r>m)+2*Number(c>n);
    counts[type]++;
    z+=rect(x+(c-1)*d,y+(r-1)*d,d,d,[wash,ice,sand,'url(#mix)'][type],grid,0,1.6);
  }
  assert.deepEqual(counts,[32,8,4,1]);
  z+=rect(x,y,n*d,m*d,'none',muted,0,2.5)+rect(x,Y,n*d,d,'none',blue,0,3)
    +rect(X,y,d,m*d,'none',orange,0,3)+rect(X,Y,d,d,'none',ink,0,3);
  for(const a of [x,X,X+d]) z+=line(a,y-30,a,y-6,muted,1.6);
  for(const b of [y,Y,Y+d]) z+=line(x-30,b,x-6,b,muted,1.6);
  z+=dimension(x,y-20,X,y-20,muted)+dimension(X,y-20,X+d,y-20,orange)
    +dimension(x-20,y,x-20,Y,muted)+dimension(x-20,Y,x-20,Y+d,blue)
    +label((x+X)/2,33,'8 columns',ink,22)+label(X+d/2,33,'1',orange,22)
    +label(28,(y+Y)/2+7,'4',ink,22)+label(28,Y+d/2+7,'1',blue,22);
  const cx=(x+X)/2,cy=(y+Y)/2;
  z+=line(cx,Y+d,cx,Y+d+18,blue,2.5)+label(cx,Y+d+44,'+8 cells',blue,22)
    +line(X+d,cy,X+d+25,cy,orange,2.5)+label(X+d+32,cy+8,'+4',orange,22,'start')
    +line(X+d,Y+d/2,X+d+25,Y+d/2,ink,2.5)+label(X+d+32,Y+d/2+8,'+1',ink,22,'start')
    +label(280,389,'5 × 9 = 32 + 8 + 4 + 1 = 45 cells',ink,23);
  save(20,407,'One spare row and one spare column add thirteen cells, including their intersection',z);
}
