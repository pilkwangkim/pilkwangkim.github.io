'use strict';
// node tools/memory-repair/ecc.cjs
const fs = require('node:fs');
const { resolve } = require('node:path');
const assert = require('node:assert/strict');
const { svg, line, rect, path, text, circle, arrow } = require('../dtco/graphics.cjs')();
const dir = resolve(__dirname, '../../assets/img/posts/memory-repair');
fs.mkdirSync(dir, { recursive: true });
const ink='#162e43', muted='#465e71', fine='#95a9b9', grid='#cddbe6', wash='#f2f6fa', white='#fff';
const blue='#155997', orange='#b34e13', red='#ad2949', teal='#13695f';
const ice='#dcecfb', sand='#ffead3', blush='#feedf2';
const txt=(x,y,t,c=ink,s=21,a='middle',w=500)=>text(x,y,t,s,c,a,w);
const bold=(x,y,t,c=ink,s=22,a='middle')=>txt(x,y,t,c,s,a,700);
const left=(x,y,t,c=ink,s=22)=>bold(x,y,t,c,s,'start');
const right=(x,y,t,c=ink,s=22)=>bold(x,y,t,c,s,'end');
const times=(x,y,h,c,w=3.5)=>path('M'+(x-h)+' '+(y-h)+'l'+(2*h)+' '+(2*h)+'m0 '+(-2*h)+'l'+(-2*h)+' '+(2*h),c,w);
const bitPositions=[1,2,3,4,5,6,7,8];
function save(n,h,title,body) {
  const src=svg(h,'<title>'+title+'</title>'+body).replaceAll('><','>\n<');
  fs.writeFileSync(resolve(dir,n+'.svg'),src+'\n');
}

// Row subsets in exactly the order tried by repair(). Drop the same
// healthy lines in both views; keep C6 visible even when B never uses it.
{
  const maps=[[[1,1],[1,5],[1,6],[2,1]],[[1,1],[1,5],[2,5],[2,1]]];
  const cols=[1,5,6], pitch=45;
  let z=bold(57,32,'take',muted)+bold(221,32,'Map A')+bold(444,32,'Map B')
    +line(12,47,548,47,grid,2)+line(333,52,333,623,grid,1.8);
  const trace=[];
  maps.forEach((faults,k)=>{
    const mid=k?444:221;
    for(const take of [0,1,2]){
      const y=91+take*193, x=mid-54;
      const need=cols.filter(c=>faults.some(([r,j])=>r!==take && j===c));
      trace.push(need);
      if(!k || take===2) z+=bold(57,y+53,take?'R'+take:'None',take?blue:muted,21);
      if(k && take)z+=line(12,y-42,548,y-42,grid,1.4);
      for(const r of [1,2]){
        const top=y+(r-1)*pitch;
        z+=right(x-10,top+30,'R'+r,r===take?blue:muted,20);
        cols.forEach((c,j)=>{
          const u=x+j*pitch, cx=u+pitch/2,cy=top+pitch/2;
          if(r===1) z+=bold(cx,y-11,'C'+c,need.includes(c)?orange:muted,20);
          z+=rect(u,top,pitch,pitch,r===take?ice:need.includes(c)?sand:white,grid,0,1.4);
          if(faults.some(([a,b])=>r===a && c===b)){
            if(r!==take) z+=circle(cx,cy,16,red);
            z+=times(cx,cy,8,r===take?blue:white,3.5);
          }
        });
      }
      if(take) z+=rect(x,y+(take-1)*pitch,3*pitch,pitch,'none',blue,0,2.5);
      z+=bold(mid,y+122,'Need '+need.map(j=>'C'+j).join(', '),need.length===1?teal:ink,20);
      if(need.length<=1) {
        z+=bold(mid,y+193+43,'Stop: R1 + C1',teal)
          +bold(mid,y+193+76,'fits the budget',teal,21);
        break;
      }
    }
  });
  assert.deepEqual(trace,[[1,5,6],[1],[1,5],[1,5],[1,5]]);
  save('row-choices',628,'With one spare column, only map A has a row choice that works',z);
}

// Only the two faulty rows and columns of map B are shown.
function branch(x,y,selected='') {
  const d=58, row=selected==='R1', col=selected==='C1';
  let z='';
  for (const i of [0,1]) {
    z+=txt(x-11,y+d*(i+.5)+7,'R'+(i+1),!i&&row?blue:muted,21,'end',!i&&row?700:500);
    for (const j of [0,1]) {
      const cx=x+d*(j+.5),cy=y+d*(i+.5);
      const covered=(!i&&row)||(!j&&col), residual=selected&&!covered;
      if(!i)z+=txt(cx,y-10,j?'C5':'C1',!j&&col?orange:muted,21,'middle',!j&&col?700:500);
      z+=rect(cx-d/2,cy-d/2,d,d,covered?(row?ice:sand):white,grid,0,1.6);
      if(residual)z+=circle(cx,cy,21,red);
      if(!selected&&!i&&!j)z+=circle(cx,cy,22,blush,red,3);
      z+=times(cx,cy,11,residual?white:ink,4.5);
    }
  }
  if(row)z+=rect(x,y,d*2,d,'none',blue,0,3);
  if(col)z+=rect(x,y,d,d*2,'none',orange,0,3);
  return z;
}
{
  let z=left(19,31,'Map B')+right(541,31,'1 row + 1 column',muted,21)
    +branch(240,72)+right(154,95,'R1, C1',red,21)
    +arrow(161,87,249,87,red,2.5);
  for(const i of [0,1]) {
    const cx=i?416:144, color=i?orange:blue;
    z+=arrow(i?318:244,199,cx,239,color,3)
      +bold(cx,266,i?'Replace C1':'Replace R1',color)
      +branch(cx-42,316,i?'C1':'R1')
      +bold(cx,467,i?'Need R1 and R2':'Need C1 and C5',ink,21)
      +bold(cx,499,i?'Only 1 row left':'Only 1 column left',red,21);
  }
  z+=line(280,251,280,501,grid,1.6);
  save(11,521,'Two ways to bypass R1 C1, neither within the spare budget',z);
}

// Bit positions are numbered left to right. Never treat the test word with D2
// forced high as a valid SECDED codeword.
const encoded='01100110';
function setBit(word,pos,value) {
  return word.slice(0,pos-1)+value+word.slice(pos);
}
const stuck=word=>setBit(word,5,1);
const flip=(word,pos)=>setBit(word,pos,1-Number(word[pos-1]));
const parityGroup=(mask,pos)=>mask===8||(pos<8&&(mask&pos)!==0);
const parity=(word,mask)=>bitPositions.reduce((v,j)=>parityGroup(mask,j)?v^Number(word[j-1]):v,0);
const syndrome=word=>[1,2,4].reduce((s,mask)=>s+mask*parity(word,mask),0);
assert.equal(syndrome(encoded),0);
assert.equal(parity(encoded,8),0);
assert.equal(stuck(encoded),'01101110');
assert.equal(syndrome(stuck(encoded)),5);
assert.equal(parity(stuck(encoded),8),1);
function strip(y,label,word,{x=122,d=53,h=42,highlight=[],bad=[],fixed=[]}={}) {
  let z=left(18,y+7,label,muted,20);
  for(const j of bitPositions) {
    const cx=x+d*(j-.5),fault=bad.includes(j),fix=fixed.includes(j),marked=highlight.includes(j);
    const bg=fault?blush:marked?sand:wash,c=fault?red:fix?teal:marked?orange:ink;
    z+=rect(cx-d/2+1.7,y-h/2,d-3.4,h,bg,fault||marked?c:grid,2,fault||marked?2.6:1.4);
    if(fix)z+=circle(cx,y,h*.42,white,teal,2.5);
    z+=bold(cx,y+8,word[j-1],c,23);
  }
  return z;
}
function positions(y,x=122,d=53) {
  return bitPositions.map(j=>txt(x+d*(j-.5),y,j,muted,20)).join('');
}
{
  let z=left(18,29,'R2, C5 stuck at 1')+right(540,29,'Raw writes',muted,20);
  for(const [i,w] of [stuck(encoded),encoded].entries()) {
    const y=99+198*i, value=stuck(w), hit=w!==value;
    z+=positions(y-34)+strip(y,'Write',w,{highlight:[5]})
      +arrow(360.5,y+23,360.5,y+51,orange,2.5)
      +strip(y+75,'Read',value,{highlight:[5],bad:hit?[5]:[]})
      +bold(332,y+127,hit?'Bit 5 differs':'All eight bits match',hit?red:teal,22);
  }
  z+=line(18,238,542,238,grid,1.5);
  save(12,446,'Both raw test patterns read back as 01101110',z);
}
{
  const x=103,d=45,read=stuck(encoded);
  let z=left(18,31,'Checks on the read word')+positions(69,x,d)
    +strip(100,'Write',encoded,{x,d,h:38,highlight:[5]})
    +strip(146,'Read',read,{x,d,h:38,bad:[5]})
    +bold(510,194,'XOR',muted,19);
  for(const [i,mask] of [1,2,4,8].entries()) {
    const cy=218+i*44,v=parity(read,mask);
    z+=left(18,cy+7,i===3?'Overall':'P'+mask,muted,20);
    for(const j of bitPositions) {
      const cx=x+(j-.5)*d, included=parityGroup(mask,j);
      z+=rect(cx-d/2,cy-22,d,44,j===5?blush:white,grid,0,1.5);
      if(included)z+=circle(cx,cy,10,j===5?red:blue);
    }
    z+=bold(510,cy+8,v,v?red:muted,24);
  }
  z+=rect(x+4*d,196,d,176,'none',red,0,2.8)
    +left(18,416,'Syndrome = 1 + 4 = 5',red,22)+right(539,416,'Odd parity',red,22);
  save(13,440,'Filled dots select the bit positions checked in each row. The wrong bit toggles P1, P4 and overall parity.',z);
}
{
  let z=left(18,31,'Write 01100110, then flip bit 3')
    +left(18,65,'R1 and C1 already use spares in both cases',muted,21);
  for(const i of [0,1]) {
    const y=111+203*i,read=flip(i?encoded:stuck(encoded),3);
    const s=syndrome(read),p=parity(read,8);
    assert.equal(s,i?3:6);
    assert.equal(p,i);
    if(p)assert.equal(flip(read,s),encoded);
    z+=left(18,y,i?'Rewrite R2 on a second spare row':'Original R2, C5 stuck at 1',i?blue:orange,22)
      +positions(y+36)+strip(y+69,'Read',read,{bad:i?[3]:[3,5]})
      +left(18,y+128,'Syndrome '+s,muted,20)
      +left(187,y+128,p?'Odd parity':'Even parity',muted,20)
      +arrow(312,y+121,344,y+121,muted,2.5)
      +right(538,y+128,p?'Correct bit 3':'Detect only',p?teal:red,22);
    if(i)z+=strip(y+174,'Output',encoded,{fixed:[3]});
  }
  z+=line(18,272,542,272,grid,1.5);
  save(14,529,'R1 and C1 are already remapped. With a second spare row for R2 only bit 3 needs correction.',z);
}

// Map B with one line replaced. Count every remaining stuck position as
// a potential error, not as a measured mismatch on a particular read.
{
  const faults=[[1,1],[1,5],[2,1],[2,5]],x=59,d=48;
  let z=left(18,31,'Map B')+right(542,31,'One codeword per row',muted,21);
  for(const col of [false,true]) {
    const y=116+198*Number(col);
    const bypassed=(r,c)=>col?c===1:r===1;
    const leftOver=faults.filter(([r,c])=>!bypassed(r,c));
    assert.deepEqual(leftOver,col?[[1,5],[2,5]]:[[2,1],[2,5]]);
    const counts=[1,2].map(r=>leftOver.filter(([i])=>i===r).length);
    const fits=counts.every(n=>n<=1);
    z+=left(18,y-48,col?'Replace C1 only':'Replace R1 only',col?orange:blue)
      +right(542,y-48,fits?'Correction guaranteed':'Correction not guaranteed',fits?teal:red,21)
      +bold(498,y-11,'Faults left',muted,20);
    for(const r of [1,2]) {
      const cy=y+(r-.5)*d,n=counts[r-1];
      z+=right(x-11,cy+7,'R'+r,r===1&&!col?blue:muted,21)
        +bold(498,cy+9,n,n>1?red:n?teal:muted,26);
      for(const c of bitPositions) {
        const cx=x+(c-.5)*d,skip=bypassed(r,c);
        if(r===1) z+=txt(cx,y-11,'C'+c,c===1&&col?orange:muted,21);
        z+=rect(cx-d/2,cy-d/2,d,d,skip?(col?sand:ice):white,grid,0,1.5);
        if(!faults.some(([i,j])=>i===r&&j===c)) continue;
        if(!skip) z+=circle(cx,cy,18,red);
        z+=times(cx,cy,skip?10:8,skip?ink:white,4);
      }
    }
    z+=rect(x,y,col?d:8*d,col?2*d:d,'none',col?orange:blue,0,3);
  }
  z+=line(18,234,542,234,grid,1.5);
  save('map-ecc',430,'Two stuck cells left on map B: both in R2 after replacing R1, one per word after replacing C1.',z);
}
{
  const x=[151,282,460], radius=22;
  let z=left(18,31,'Stored bit')+right(541,31,'Expected: 0',muted,21)
    +arrow(108,52,515,52,muted,2.5);
  for(const [i,label] of ['Write 0','Read','Rewrite 0'].entries())
    z+=bold(x[i],85,label,ink,20);
  // A read sends the current value to the decoder. Only a write can change
  // the state in this model. An upset is injected into the good cell only.
  for(const i of [0,1]) {
    const y=154+166*i,stages=i?[0,1,0]:[1,1,1];
    z+=left(15,y-4,i?'Healthy':'Stuck',ink,20)+left(15,y+21,i?'cell':'at 1',ink,20);
    for(const [j,v] of stages.entries()) {
      const cx=x[j];
      if(j)z+=arrow(x[j-1]+radius+3,y,cx-radius-2,y,muted,2.6);
      z+=circle(cx,y,radius,v?blush:ice,v?red:blue,2.6)+bold(cx,y+8,v,v?red:blue,24);
    }
    z+=arrow(282,y+24,282,y+55,muted,2.7)
      +rect(232,y+56,100,40,wash,ink,3,2)
      +bold(282,y+83,'ECC',ink,20)
      +arrow(332,y+76,397,y+76,teal,2.6)
      +left(406,y+83,'Output 0',teal,20);
  }
  z+=line(16,272,544,272,grid,1.5);
  z+=bold(216,299,'Upset',red,19)+arrow(216,303,216,320,red,2.4);
  save(15,440,'SECDED corrects both readouts. A fresh write restores only the healthy cell.',z);
}
{
  const x=84,d=57;
  let z=left(18,31,'Same upset: R1, C3 and C4',ink,22);
  for(const i of [0,1]) {
    const y=119+258*i, hits=[[],[]];
    z+=left(18,y-43,i?'Alternate A and B':'One word per row',muted,21);
    for(const row of [0,1]) {
      const cy=y+row*48+24;
      z+=left(20,cy+7,'R'+(row+1),muted,20);
      for(const j of bitPositions) {
        const cx=x+(j-.5)*d,b=i?(j-1)%2:row,index=i?4*row+Math.ceil(j/2):j;
        const label=(b?'B':'A')+index,hit=row===0&&(j===3||j===4);
        if(hit)hits[b].push(label);
        if(!row)z+=txt(cx,y-10,'C'+j,hit?red:muted,20);
        z+=rect(cx-d/2,cy-24,d,48,b?sand:ice,grid,0,1.5)
          +bold(cx,cy+8,label,b?orange:blue,22);
      }
    }
    z+=rect(x+2*d,y,2*d,48,'none',red,0,4);
    assert.deepEqual(hits,i?[['A2'],['B2']]:[['A3','A4'],[]]);
    for(const b of [0,1]) {
      const cx=154+257*b,n=hits[b].length;
      z+=bold(cx,y+134,n?hits[b].join(' + '):'B unchanged',b?orange:blue,21)
        +bold(cx,y+165,['No error','Correctable','Detect only'][n],n===2?red:n?teal:muted,21);
    }
  }
  z+=line(19,307,541,307,grid,1.5);
  save(16,563,'The horizontal event changes A3 and A4 before interleaving, then A2 and B2 after interleaving.',z);
}

// Read path only. Each mux chooses one of two adjacent columns, not one
// side of a differential bitline pair. Repeated S labels denote one net.
{
  const cols=bitPositions.flatMap(j=>['A'+j,'B'+j]);
  let z=left(18,31,'One 16-cell row')+right(542,31,'Eight 2:1 column muxes',muted,21);
  for(const s of [0,1]) {
    const y=119+308*s, color=s?orange:blue, shade=s?sand:ice;
    const selected=bitPositions.map(j=>cols[2*(j-1)+s]);
    assert.deepEqual(selected,bitPositions.map(j=>(s?'B':'A')+j));
    z+=left(18,y-48,'S = '+s+': read '+(s?'B':'A'),color)
      +right(542,y-48,(s?'Even':'Odd')+' columns',color,21);
    // Show the first two adjacent selectors, and the last. The select
    // arrow meets each trapezoid halfway down its sloped left edge.
    for(const [j,cx] of [[1,115],[2,245],[8,473]]) {
      z+=path('M'+(cx-49)+' '+(y+81)+'h98l-22 56h-54Z',ink,2.5,wash)
        +bold(cx-76,y+116,'S',ink,21)+arrow(cx-62,y+109,cx-38,y+109,ink,2.3);
      for(const side of [0,1]) {
        const k=2*(j-1)+side,u=cx+(side-.5)*65;
        z+=txt(u,y-11,'C'+(k+1),muted,20)
          +rect(u-32.5,y,65,46,side?sand:ice,grid,0,1.6)
          +bold(u,y+31,cols[k],side?orange:blue,23)
          +line(u,y+46,u,y+81,side===s?color:fine,side===s?4.5:2);
        if(side===s) z+=line(u,y+81,cx,y+137,color,4.5);
      }
      z+=arrow(cx,y+137,cx,y+168,color,4)
        +rect(cx-40,y+168,80,40,shade,color,3,2)
        +bold(cx,y+196,selected[j-1],color,23);
    }
    for(const h of [23,188]) for(const dx of [-15,0,15]) z+=circle(351+dx,y+h,3.8,muted);
  }
  z+=line(18,346,542,346,grid,1.6);
  save('column-mux',653,'With the same row active, the shared select S routes either A1 through A8 or B1 through B8 to the decoder.',z);
}
