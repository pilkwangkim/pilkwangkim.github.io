'use strict';
// node tools/memory-repair/figures.cjs (requires librsvg + cwebp for the cover)
const fs = require('node:fs');
const { resolve } = require('node:path');
const { execFileSync } = require('node:child_process');
const assert = require('node:assert/strict');
const { svg, line, rect, path, poly, text, circle, arrow } = require('../dtco/graphics.cjs')();
const dir = resolve(__dirname, '../../assets/img/posts/memory-repair');
fs.mkdirSync(dir, { recursive: true });
const ink='#162e43', muted='#465e71', fine='#95a9b9', grid='#cddbe6', wash='#f2f6fa', white='#fff';
const blue='#155997', orange='#b34e13', red='#ad2949', teal='#13695f';
const ice='#dcecfb', sand='#ffead3', blush='#feedf2';
const txt=(x,y,t,c=ink,s=21,a='middle',w=500)=>text(x,y,t,s,c,a,w);
const bold=(x,y,t,c=ink,s=22,a='middle')=>txt(x,y,t,c,s,a,700);
const l=(x,y,t,c=ink,s=22)=>bold(x,y,t,c,s,'start');
const r=(x,y,t,c=ink,s=22)=>bold(x,y,t,c,s,'end');
const stroke=(p,c=ink,w=3,dash='')=>poly(p,c,w,dash);
const junction=(x,y,c=ink)=>circle(x,y,5,c);
const box=(x,y,w,h,t,bg=white,c=ink,s=20)=>rect(x,y,w,h,bg,c,3,2)+bold(x+w/2,y+h/2+s*.34,t,c,s);
const both=(x,y0,y1,c=ink,w=3)=>arrow(x,y0,x,y1,c,w)+arrow(x,y1,x,y0,c,w);
const times=(x,y,h,c,w=3.5)=>path('M'+(x-h)+' '+(y-h)+'l'+(2*h)+' '+(2*h)+'m0 '+(-2*h)+'l'+(-2*h)+' '+(2*h),c,w);
const range=n=>Array.from({length:n},(_,i)=>i+1);
const defs='<defs><pattern id="mix" width="12" height="12" patternUnits="userSpaceOnUse">'+
  rect(0,0,12,12,ice,'none')+path('M-3 3L3 -3 M0 12L12 0 M9 15L15 9',sand,7)+'</pattern></defs>';
function save(id,h,title,body){
  const src=svg(h,'<title>'+title+'</title>'+defs+body).replaceAll('><','>\n<');
  fs.writeFileSync(resolve(dir,String(id).padStart(2,'0')+'.svg'),src+'\n');
}

const A=[[1,1],[1,5],[1,6],[2,1]];
const B=[[1,1],[1,5],[2,5],[2,1]];
const G=[[1,1],[1,2],[1,3],[2,1],[2,4],[3,2],[3,3]];
const rem=(F,rows,cols)=>F.filter(([i,j])=>!rows.includes(i)&&!cols.includes(j));
assert.equal(rem(A,[1],[1]).length,0);
assert.deepEqual(rem(B,[1],[1]),[[2,5]]);
assert.ok(range(4).every(i=>range(8).every(j=>rem(B,[i],[j]).length)));
assert.deepEqual(range(3).map(i=>new Set(rem(G,[i],[]).map(([_,j])=>j)).size),[4,3,4]);
assert.equal(rem(G,[2],[1,2,3]).length,0);

// Use the same indexing, line geometry and overlay logic in the cover and worked examples.
function map(x,y,d,F,rows,cols,{m=4,n=8,size=21,raw=false}={}){
  let z='';
  for(const i of range(m)){
    for(const j of range(n)){
      const row=rows.includes(i),col=cols.includes(j);
      z+=rect(x+(j-1)*d,y+(i-1)*d,d,d,row&&col?'url(#mix)':row?ice:col?sand:white,grid,0,1.5);
    }
    z+=txt(x-11,y+(i-.5)*d+size*.34,'R'+i,rows.includes(i)?blue:muted,size,'end',rows.includes(i)?700:500);
  }
  for(const i of rows)z+=rect(x,y+(i-1)*d,n*d,d,'none',blue,0,3);
  for(const j of range(n)){
    if(cols.includes(j))z+=rect(x+(j-1)*d,y,d,d*m,'none',orange,0,3);
    z+=txt(x+(j-.5)*d,y-11,'C'+j,cols.includes(j)?orange:muted,size,'middle',cols.includes(j)?700:500);
  }
  for(const [i,j] of F){
    const cx=x+(j-.5)*d,cy=y+(i-.5)*d;
    const bad=!raw&&!rows.includes(i)&&!cols.includes(j);
    if(bad)z+=circle(cx,cy,d*.386,red);
    z+=times(cx,cy,d*(bad?.164:.202),bad?white:ink,d*.092);
  }
  return z;
}
{
  let z=defs+rect(0,0,1120,630,'#f7fafc','none')+bold(560,79,'One spare row + one spare column',ink,51)
    +line(560,142,560,560,grid,2);
  for(const [i,F] of [A,B].entries()){
    const cx=282+i*556;
    z+=map(cx-200,195,56,F,[1],[1],{size:30});
    const k=rem(F,[1],[1]).length;
    z+=bold(cx,512,k?'One left over':'All four covered',k?red:teal,44);
  }
  const src='<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="630" viewBox="0 0 1120 630" font-family="Arial, Helvetica, sans-serif">'+z+'</svg>';
  const png=execFileSync('rsvg-convert',['-w','2160'],{input:src,maxBuffer:8e6});
  execFileSync('cwebp',['-quiet','-lossless','-o',resolve(dir,'cover.webp'),'--','-'],{input:png});
}
{
  const N=2**20,p=1e-6;
  const pr=[Math.exp(N*Math.log1p(-p))];
  for(const k of [1,2])pr.push(pr[k-1]*(N-k+1)*p/((1-p)*k));
  pr.push(1-pr.reduce((a,b)=>a+b,0));
  const Y=v=>278-505*v;
  let z=l(19,31,'Share of arrays')+r(542,31,'1 Mibit',muted,20);
  for(const i of [0,10,20,30,40]){
    z+=line(65,Y(i/100),543,Y(i/100),i?grid:muted,1.5)+txt(54,Y(i/100)+7,i+'%',muted,20,'end');
  }
  for(const [k,v] of pr.entries()){
    const x=123+k*120,c=k?blue:teal;
    z+=rect(x-49,Y(v),98,278-Y(v),c,'none')
      +bold(x,Y(v)+29,(v*100).toFixed(2)+'%',white,22)+bold(x,307,k===3?'3+':k);
  }
  z+=txt(303,344,'Failed bit positions per array');
  save(1,362,'Binomial probabilities before repair',z);
}
{
  // Read path: two active-high NMOS gates are wired to WL. Their channels
  // bridge BL to Q and BLbar to Qbar. Two opposite inverters close the loop.
  let z=l(18,28,'Read: WL = 1',orange)
    +line(31,54,529,54,orange,4);
  for(const right of [false,true]){
    const x=right?437:123,bl=right?515:45,q=right?365:195,c=right?blue:orange;
    z+=line(x,54,x,174,orange,3)+junction(x,54,orange)
      +line(x-24,174,x+24,174,ink,4)+line(x-24,183,x+24,183,ink,5)
      +line(bl,107,bl,301,c,3.6)+junction(bl,211,c)
      +stroke([[bl,211],[x+(right?23:-23),211],[x+(right?23:-23),183]],c)
      +stroke([[x+(right?-23:23),183],[x+(right?-23:23),211],[q,211]],c)
      +line(q,132,q,290,c,3.3)+junction(q,211,c)
      +bold(bl,94,'BL',ink,23)
      +bold(q+(right?13:-13),120,'Q = '+(right?0:1),c,22)
      +(right?line(bl-15,73,bl+15,73,ink,2)+line(352,100,370,100,c,2):'')
      +bold(bl,333,right?'Falls':'High',c,21);
  }
  z+=line(195,132,248,132,orange,3.3)+path('M248 97L302 132L248 167Z',ink,3,white)
    +circle(311,132,9,white,ink,3)+line(320,132,365,132,blue,3.3)
    +line(365,290,312,290,blue,3.3)+path('M312 255L258 290L312 325Z',ink,3,white)
    +circle(249,290,9,white,ink,3)+line(240,290,195,290,orange,3.3)
    +arrow(486,241,486,299,blue,3);
  save(2,354,'Cross-coupled CMOS inverters and two NMOS access gates during a read',z);
}
// An eight-bit word occupies a full row. The arrows below an array show
// bidirectional data paths, not simultaneous read and write current.
{
  const x=175,y=76,d=44;
  let z=box(10,13,113,40,'Address 01',ice,blue,19)+r(540,32,'One word per row',muted,20)
    +arrow(66,53,66,77,blue,3)
    +rect(10,77,113,174,white,ink,3,2)
    +bold(66,159,'Row',ink,20)+bold(66,186,'decoder',ink,20);
  for(const i of range(4)){
    const cy=y+d*(i-.5);
    z+=line(123,cy,x+8*d,cy,i===2?blue:fine,i===2?4:2)
      +bold(149,cy-7,'R'+i,i===2?blue:muted,18);
  }
  for(const j of range(8)){
    const cx=x+d*(j-.5),c=j===5?orange:fine;
    z+=txt(cx,y-10,'C'+j,j===5?orange:muted,19,'middle',j===5?700:500);
    for(const a of [-1,1])z+=line(cx+a*7,y,cx+a*7,275,c,j===5?3:1.7);
    for(const i of range(4)){
      const cy=y+d*(i-.5);
      z+=rect(cx-14,cy-12,28,24,i===2?j===5?sand:ice:white,i===2?j===5?orange:blue:fine,2,2);
    }
    z+=both(cx,323,363,j===5?orange:muted,j===5?3.5:2)
      +txt(cx,387,'D'+j,j===5?orange:muted,19,'middle',j===5?700:500);
  }
  z+=box(x,275,d*8,48,'Sense amps + write drivers',wash,ink,21)
    +l(26,305,'Column I/O',muted,20)+l(26,388,'Data',muted,20);
  save(3,406,'Decoder selects the second SRAM row, with a bitline pair per column',z);
}
{
  // The spare and regular wordlines have independent enables. Select one only.
  let z='';
  for(const [i,on] of [false,true].entries()){
    const x=48+i*271,y=184,d=42;
    z+=bold(x+110,30,on?'R2 remapped':'Original address')
      +box(x+16,51,188,45,'Address 01',ice,blue,22)
      +arrow(x+110,96,x+110,122,blue,3)
      +box(x+16,122,188,46,on?'Match: use S':'Decode R2',on?ice:wash,on?blue:ink,20);
    const pick=on?5:2;
    const ys=j=>y+(j-.5)*d+(j===5?11:0);
    z+=stroke([[x+16,145],[x-21,145],[x-21,ys(pick)],[x+18,ys(pick)]],blue,4)
      +arrow(x+1,ys(pick),x+35,ys(pick),blue,4);
    for(const j of range(5)){
      const cy=ys(j);
      z+=rect(x+35,cy-d/2,168,d,j===pick?ice:white,j===pick?blue:grid,0,j===pick?3:1.5);
      for(const k of range(7))z+=line(x+35+21*k,cy-d*.44,x+35+21*k,cy+d*.44,j===pick?blue:grid,1.4);
      z+=txt(x+3,cy-7,j===5?'S':'R'+j,j===pick?blue:muted,19,'middle',j===pick?700:500);
    }
    z+=rect(x+35,ys(pick)-d/2,168,d,'none',blue,0,3)
      +times(x+35+21*4.5,ys(2),7,red,3.5);
  }
  z+=line(280,45,280,417,grid,1.5);
  save(4,427,'Address 01 activates R2 before remapping and spare row S after remapping',z);
}
{
  // Show C5, its two neighboring lanes and the spare. The spare is drawn next
  // to C5 to make the bidirectional selector visible, not as a floorplan.
  let z='';
  for(const [i,on] of [false,true].entries()){
    const cx=145+270*i;
    z+=bold(cx,30,on?'C5 replaced':'No repair');
    for(const [j,name] of ['C4','C5','SC','C6'].entries()){
      const x=cx+(j-1.5)*53,pick=on?j===2:j===1;
      z+=txt(x,72,name,pick?orange:muted,21,'middle',pick?700:500);
      for(const k of range(4))z+=rect(x-26.5,84+(k-1)*29,53,29,pick?sand:white,grid,0,1.5);
      if(j===1)z+=times(x,127.5,9,red,4);
      if(j===0||j===3)z+=both(x,200,328,muted,2.5)+txt(x,353,j===0?'D4':'D6',muted);
      else z+=line(x,200,x,234,pick?orange:fine,pick?4:2);
    }
    z+=rect(cx+(on?0:-53),84,53,116,'none',orange,0,3)
      +path('M'+(cx-40)+' 234h80l-14 46h-52Z',ink,2,wash)
      +stroke([[cx+(on?26.5:-26.5),234],[cx,280]],orange,4)
      +both(cx,280,328,orange,3.5)+bold(cx,353,'D5',orange);
  }
  z+=line(280,49,280,362,grid,1.5);
  save(5,377,'D5 reads and writes C5 or the spare, while neighboring lanes keep their columns',z);
}
{
  let z=l(20,32,'MBIST',ink)+r(540,32,'R2, C5 stuck at 1',red);
  const x=157,d=95;
  for(const [k,t] of ['w0','r0','w1','r1'].entries()){
    const cx=x+(k+.5)*d;
    z+=rect(cx-d/2,55,d,112,k===1?blush:wash,grid,0,1.5)
      +bold(cx,82,t,ink,22)
      +txt(cx,117,k%2?(k===1?'0':'1'):'',muted,22)
      +bold(cx,153,k%2?'1':'',k===1?red:teal,24);
  }
  z+=l(20,82,'Operation',muted,20)+l(20,117,'Expected',muted,20)+l(20,153,'Read back',muted,20)
    +arrow(x+1.5*d,167,x+1.5*d,200,red,3)
    +bold(x+1.5*d,224,'Mismatch',red)
    +line(21,248,539,248,grid,1.5);
  for(const [i,t] of ['BIRA','Remap','Retest'].entries()){
    const cx=97+183*i;
    z+=bold(cx,284,t);
    if(i<2)z+=arrow(cx+61,276,cx+121,276,muted,2.5);
  }
  z+=map(50,330,29,[[2,5]],[2],[],{n:5,m:3,size:17})
    +box(236,325,88,39,'R2',white,ink,21)
    +arrow(280,364,280,390,blue,3)
    +box(236,390,88,39,'S',ice,blue,21);
  for(const [i,t] of ['w0 r0','w1 r1'].entries()){
    const cx=416+84*i;
    z+=bold(cx,337,t,muted,20)+arrow(cx,350,cx,382,teal,3)+bold(cx,413,i,teal,26);
  }
  save(6,452,'A read mismatch triggers a row replacement followed by the same writes and reads',z);
}
{
  let z='';
  for(const [i,F] of [A,B].entries()){
    const y=81+i*300;
    const left=rem(F,[1],[1]);
    z+=l(24,y-52,'Map '+(i?'B':'A'))+r(537,y-52,left.length?'R2, C5 still fails':'All covered',left.length?red:teal)
      +map(103,y,50,F,[1],[1],{size:22});
  }
  z+=line(20,303,540,303,grid,1.5);
  save(7,606,'R1 and C1 bypass all four failures on A but miss one on B',z);
}
{
  let z='';
  for(const [i,j] of [1,2].entries()){
    const cx=145+270*i,rows=[j],cols=[1,2,3];
    const required=new Set(rem(G,rows,[]).map(p=>p[1]));
    z+=bold(cx,36,i?'Choose R2':'Try R1 first')
      +map(cx-80,104,48,G,rows,[],{m:3,n:4,size:20})
      +bold(cx,287,'Needs '+required.size+' columns',i?teal:red,21)
      +arrow(cx,305,cx,344,muted,3)
      +map(cx-80,396,48,G,rows,cols,{m:3,n:4,size:20})
      +bold(cx,579,i?'All covered':'R2, C4 still fails',i?teal:red,21);
  }
  z+=line(280,58,280,584,grid,1.5);
  save(8,604,'The busiest row leaves four distinct columns to replace. Choosing R2 leaves only three.',z);
}
// Use one order on the compressed fail map and in both graphs. This puts
// the two matching edges on separate, parallel lines.
const edgeKey=([i,j])=>'R'+i+'C'+j;
const matched=['R1C5','R2C1'];
const columnOrder=[5,6,1], focus='R1C5', violet='#703a9f';
const faultColumns=F=>columnOrder.filter(j=>F.some(edge=>edge[1]===j));
function graph(cx,y,F,rows,cols,match){
  const labels=faultColumns(F);
  const dx=83;
  const R=i=>[cx-dx,y+(i===1?0:159)];
  const C=j=>[cx+dx,y+159*labels.indexOf(j)/(labels.length-1)];
  let z='';
  for(const edge of F){
    const [i,j]=edge,key=edgeKey(edge);
    const hot=match?matched.includes(key):key===focus;
    // At the crossing in B leave a visible break in the underpass. The
    // dash at the midpoint of the overpass must be solid across the gap.
    const bridge=key==='R2C5';
    if(bridge)z+=line(...R(i),...C(j),white,20);
    z+=line(...R(i),...C(j),hot?(match?teal:violet):muted,hot?8:3,match&&!hot?'12 6':'');
  }
  for(const i of [1,2]){
    const [x0,y0]=R(i),on=rows.includes(i);
    z+=circle(x0,y0,27,on?blue:white,on?blue:muted,2.5)+bold(x0,y0+7,'R'+i,on?white:ink,21);
  }
  for(const j of labels){
    const [x0,y0]=C(j),on=cols.includes(j);
    z+=rect(x0-26,y0-26,52,52,on?orange:white,on?orange:muted,1.5,2.5)
      +bold(x0,y0+7,'C'+j,on?white:ink,21);
  }
  return z;
}
{
  const cols=faultColumns(A);
  let z=bold(141,35,'Map A')+bold(419,35,'Fault graph')
    +txt(141,79,'Columns reordered',muted,21)
    +txt(336,79,'Rows',muted,21)+txt(502,79,'Columns',muted,21)
    +graph(419,126,A,[1],[1],false);
  // Isolated lines are omitted on both sides of the comparison.
  for(const [a,i] of [1,2].entries()){
    for(const [b,j] of cols.entries()){
      const x=66+60*b,y=149+60*a;
      z+=rect(x,y,60,60,i===1&&j===1?'url(#mix)':i===1?ice:j===1?sand:white,grid,0,1.5);
      if(edgeKey([i,j])===focus){
        z+=circle(x+30,y+30,22,white,violet,3)+times(x+30,y+30,11,violet,6);
      }else if(A.some(([p,q])=>i===p&&j===q))z+=times(x+30,y+30,13,ink,5);
      if(!a)z+=bold(x+30,y-15,'C'+j,j===1?orange:muted);
      if(!b)z+=bold(x-26,y+38,'R'+i,a?muted:blue);
    }
  }
  z+=rect(66,149,180,60,'none',blue,0,3)+rect(66+60*cols.indexOf(1),149,60,120,'none',orange,0,3)
    +arrow(258,209,292,209,muted,3)
    +bold(141,355,'4 failed cells')+bold(419,355,'4 edges');
  save(9,380,'Map A, columns reordered. The circled fault at R1, C5 becomes the thick edge. R1 and C1 cover every edge.',z);
}
{
  let z='';
  for(const [i,F] of [A,B].entries()){
    const cx=145+270*i,rows=i?[1,2]:[1],cols=i?[]:[1];
    assert.ok(matched.every(key=>F.some(e=>edgeKey(e)===key)));
    assert.equal(rem(F,rows,cols).length,0);
    z+=bold(cx,32,i?'Map B':'Map A')+graph(cx,102,F,rows,cols,true)
      +bold(cx,344,i?'R1 + R2':'R1 + C1');
  }
  z+=line(280,46,280,355,grid,1.5)
    +line(33,393,87,393,teal,8)+txt(101,400,'Matching edges',muted,21,'start')
    +circle(314,393,11,blue)+rect(333,382,22,22,orange,'none')+txt(369,400,'Cover vertices',muted,21,'start');
  save(10,423,'Each graph has a matching of size two and a two-vertex cover, with different line budgets.',z);
}
