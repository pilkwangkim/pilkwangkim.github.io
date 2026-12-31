'use strict';
// node tools/cache-memory/figures.cjs (interior figures 01 through 15a)
const fs = require('node:fs');
const {resolve} = require('node:path');
const assert = require('node:assert/strict');
const {svg, line, rect, path, poly, text, circle, arrow} = require('../dtco/graphics.cjs')();
const dir = resolve(__dirname, '../../assets/img/posts/cache-memory');
fs.mkdirSync(dir, {recursive:true});
const ink='#142f49', mid='#4a6175', edge='#90a6b6', faint='#cedbe5', light='#f0f5f8', white='#fff';
const a='#15588d', b='#a54814', green='#006b5b', bad='#ac2647';
const sky='#dfedf9', sand='#ffead6', mint='#d7f3ea', pink='#ffe2ea';
const seq=n=>Array.from({length:n},(_,i)=>i);
const t=(x,y,str,c=ink,s=21,w=500,align='middle')=>text(x,y,str,s,c,align,w);
const h=(x,y,str,c=ink,s=23,align='middle')=>t(x,y,str,c,s,700,align);
const l=(x,y,str,c=ink,s=23)=>h(x,y,str,c,s,'start');
const r=(x,y,str,c=ink,s=23)=>h(x,y,str,c,s,'end');
const note=(x,y,str,c=mid,s=20)=>t(x,y,str,c,s,500,'start');
const bar=(x,y,w,d,bg,fg)=>rect(x,y,w,d,bg,fg,0,1.7);
const box=(x,y,w,d,str,bg=light,fg=ink,s=21)=>bar(x,y,w,d,bg,fg)+h(x+w/2,y+d/2+.34*s,str,fg,s);
const dot=(x,y,c=ink)=>circle(x,y,4.4,c);
const divider=y=>line(16,y,544,y,faint,1.8);
const join=(points,c=ink,w=3)=>poly(points.slice(0,-1),c,w)+arrow(...points.at(-2),...points.at(-1),c,w);
const cross=(x,y,k,c=bad,w=3)=>path('M'+(x-k)+' '+(y-k)+'l'+(2*k)+' '+(2*k)+'m0 '+(-2*k)+'l'+(-2*k)+' '+(2*k),c,w);
const hatch='<defs><pattern id="pad" width="8" height="8" patternUnits="userSpaceOnUse">'+
  rect(0,0,8,8,light,'none')+path('M-2 2L2 -2 M0 8L8 0 M6 10L10 6',edge,2)+'</pattern></defs>';
function save(id,height,title,body) {
  const name=String(id).padStart(2,'0')+'.svg';
  const source=svg(height,'<title>'+title+'</title>'+(body.includes('#pad')?hatch:'')+body);
  fs.writeFileSync(resolve(dir,name),source.replaceAll('><','>\n<')+'\n');
}
// Cache snapshots after alternating one-byte loads.
function camera(stride) {
  const slots=Array(8).fill(null), events=[];
  for(const x of seq(128)) for(const row of [0,1]) {
    const address=stride*row+x, block=Math.floor(address/16), slot=block%8;
    const old=slots[slot];
    slots[slot]=block;
    events.push({x,row,address,block,slot,old,hit:old===block,slots:[...slots]});
  }
  return events;
}
// 01. The marker is exactly one byte wide in each of the two layouts.
{
  const x=33, d=29, p=32;
  let z=l(20,29,'Two rows of 128 pixels')+r(540,29,'1 byte per pixel',mid,20);
  for(const y of [0,1]){
    const Y=55+36*y;
    z+=l(15,Y+26,y?'B':'A',y?b:a)+'<g shape-rendering="crispEdges">';
    for(const i of seq(128)){
      const value=(i<27+y*3?190:i<49-y*4?80+y*97:i<78?130:i<88?65:i<112?200:128)
        +Math.round(18*Math.sin(i/8));
      z+=rect(55+i*3.8,Y,3.84,36,'rgb('+[value,value,value].join(',')+')','none');
    }
    z+='</g>'+rect(55,Y,486.4,36,'none',y?b:a,0,3);
  }
  const px=55+(p+.5)*3.8;
  z+=rect(px-1.9,55,3.8,72,'none',white,0,2.5)+arrow(px,153,px,129,ink,2.8)
    +l(px+11,156,'Column '+p,ink,20);
  for(const k of [0,1]){
    const y=221+k*123, stride=128+16*k;
    z+=l(18,y-18,'Stride '+stride+' B',ink,22)+r(540,y-18,k?'16 B padding':'No gap',mid,20);
    if(k)z+=bar(x+8*d,y,d,41,'url(#pad)',edge);
    for(const [start,end,c,label] of [[0,8,a,'A'],[8+k,16+k,b,'B']]){
      const mark=x+(start+p/16)*d;
      z+=rect(x+start*d,y,d*(end-start),41,start?sand:sky,c,0,2.6)
        +bar(mark,y,d/16,41,c,'none')
        +l(mark+12,y+28,label+'['+p+']',c,21)
        +h(mark+d/32,y+65,start*16+p,c,20)
        +note(x+start*d+1,y+65,start*16,c)+t(x+end*d-11,y+65,end*16-1,c,20,500,'end');
    }
  }
  save(1,425,'Pixel pairs in a column and the byte addresses occupied by their two rows',z);
}
// 02. Logical operands, not a timing diagram or simultaneous bus transfers.
{
  let z=l(17,30,'Memory')+h(280,30,'Registers')+r(542,30,'ALU');
  for(const [i,name] of ['A','B','C'].entries()){
    const y=[74,175,309][i], color=[a,b,green][i],bg=[sky,sand,mint][i];
    z+=box(20,y-25,83,50,'['+name+']',bg,color,23)
      +box(235,y-25,90,50,'R'+(i+1),bg,color,23);
    z+=i<2?arrow(103,y,235,y,color,3.3):arrow(235,y,103,y,color,3.3);
    z+=h(169,y-11,i<2?'LOAD':'STORE',color,20);
  }
  z+=join([[325,74],[375,74],[375,107],[435,107]],a)
    +join([[325,175],[375,175],[375,146],[445,146]],b)
    +path('M429 83H525L502 169H451Z',ink,2.7,light)+h(477,134,'+',ink,36)
    +join([[477,169],[477,309],[325,309]],green)
    +r(464,211,'ADD',green,21)
    +note(20,253,'R3 = R1 + R2',ink,23);
  save(2,354,'Two loads supply the adder. A store copies the result in R3 to address C.',z);
}
// 03. Bitline contacts land on distinct transistor terminals. The wordline
// terminates at the two insulated gates, never at the source or drain.
{
  let z=l(19,30,'6T SRAM',ink,24)+r(541,30,'Two CMOS inverters',mid,21);
  z+=line(31,70,529,70,mid,3)+h(280,59,'WL = 0',mid,20);
  for(const j of [0,1]){
    const bl=j?518:42, gate=j?437:123, q=j?365:195, c=j?b:a;
    z+=line(gate,70,gate,178,mid,3)+dot(gate,70,mid)
      +line(gate-23,178,gate+23,178,ink,3.6)+line(gate-23,187,gate+23,187,ink,4)
      +line(bl,127,bl,286,mid,3.4)+dot(bl,213,mid)+h(bl,113,j?'BLB':'BL',mid)
      +poly([[bl,213],[gate+(j?21:-21),213],[gate+(j?21:-21),187]],mid,3.2)
      +poly([[q,213],[gate+(j?-21:21),213],[gate+(j?-21:21),187]],ink,3.2)
      +line(q,137,q,286,ink,3.1)+dot(q,213)+h(q,122,j?'QB = 0':'Q = 1',c,21)
      +h(gate,247,'Off',mid,20);
  }
  z+=line(195,137,246,137,ink,3)+path('M246 105L299 137L246 169Z',ink,3,white)
    +circle(308,137,9,white,ink,3)+line(317,137,365,137,ink,3)
    +line(365,286,314,286,ink,3)+path('M314 254L261 286L314 318Z',ink,3,white)
    +circle(252,286,9,white,ink,3)+line(243,286,195,286,ink,3)
    +divider(344)+l(19,384,'1T1C DRAM',ink,24)+r(541,384,'One storage capacitor',mid,21)
    +h(129,422,'WL = 0',mid,20)+line(40,434,245,434,mid,3)+dot(229,434,mid)
    +line(229,434,229,473,mid,3)+line(206,473,252,473,ink,3.5)+line(206,482,252,482,ink,4)
    +h(53,476,'BL',mid)+line(53,489,53,570,mid,3.4)+dot(53,511,mid)+poly([[53,511],[208,511],[208,482]],mid,3.1)
    +poly([[250,482],[250,511],[380,511],[380,534]],ink,3.1)+dot(380,511)
    +h(390,493,'Storage node',ink,20)+h(229,547,'Off',mid,20)
    +line(346,534,414,534,ink,3.5)+line(346,547,414,547,ink,3.5)
    +line(380,547,380,575,ink,3)+line(315,575,445,575,ink,3)+l(455,582,'Plate',ink,20);
  save(3,602,'Hold with low wordlines. The isolated SRAM inverters sustain Q = 1 and QB = 0. The isolated DRAM node stores charge.',z);
}
// 04. A read miss follows each arrow to the next level in this example.
{
  let z=l(18,31,'Read requests')+r(542,31,'Example: two cores',mid,20);
  for(const [i,x] of [32,292].entries()){
    z+=rect(x-9,55,254,252,'none',edge,4,1.6)+h(x+118,86,'Core '+i,ink,22)
      +box(x+16,102,204,43,'Load unit',light,ink)
      +arrow(x+118,145,x+118,177,a,3)
      +box(x+16,177,204,43,'L1 data cache',sky,a)
      +arrow(x+118,220,x+118,251,a,3)
      +box(x+16,251,204,43,'Private L2',sky,a)
      +arrow(x+118,294,x+118,342,a,3);
  }
  z+=box(48,342,464,51,'Shared L3',mint,green,23)
    +arrow(280,393,280,431,green,3)+box(123,431,314,46,'Memory controller',light,ink)
    +arrow(280,477,280,512,ink,3)
    +box(123,512,314,46,'DRAM',sand,b,22);
  save(4,577,'A miss can send the request past private caches to a shared cache and then DRAM',z);
}

// 05. Magnify block 2. Addresses are byte addresses, not contents.
{
  const first=32, focus=37, index=focus-first;
  const X=k=>24+32*k;
  let z=l(19,31,'Memory blocks')+r(541,31,'16 B each',mid,20);
  for(const k of [1,2,3]){
    const x=40+(k-1)*160;
    z+=box(x,58,160,44,(k*16)+' to '+(k*16+15),k===2?sky:light,k===2?a:mid,21);
  }
  z+=path('M200 103L24 145V188H536V145L360 103Z',faint,1.4,'#f3f8fd')
    +h(280,141,'Block 2: byte addresses',a,21);
  for(const i of seq(16)){
    const chosen=i===index;
    z+=bar(X(i),188,32,43,chosen?b:sky,chosen?b:a)
      +t(X(i)+16,180,first+i,chosen?b:ink,20,chosen?700:500)
      +h(X(i)+16,216,i,chosen?white:a,19);
  }
  z+=note(23,263,'Offset',a)+arrow(X(index)+16,275,X(index)+16,232,b,3)
    +l(X(index)+32,267,'Request: byte 37',b,21)
    +divider(296);
  for(const [i,addr] of [37,38,39,40].entries()){
    const x=91+126*i, color=i?green:bad;
    z+=h(x,336,addr,ink,22)+h(x,371,i?'Hit':'Miss',color,22);
    if(i<3)z+=arrow(x+30,329,x+96,329,mid,2.5);
  }
  save(5,391,'Filling one 16-byte line on the first read also brings in bytes 38, 39 and 40',z);
}
// 06. Direct mapping example: 9 tag bits, 3 index bits, 4 offset bits.
{
  const address=37, off=address%16, index=(address>>4)%8, tag=address>>7;
  const bits=address.toString(2).padStart(16,'0');
  let z=l(19,31,'Cache after reading '+address)+r(541,31,'16-bit byte address',mid,20);
  for(const [start,n,name,value,c] of [[0,9,'Tag',tag,a],[9,3,'Index',index,green],[12,4,'Offset',off,b]]){
    const x=24+32*start;
    for(const i of seq(n)){
      z+=bar(x+32*i,52,32,43,c,white)+h(x+32*i+16,81,bits[start+i],white,23);
    }
    z+=h(x+16*n,126,name+' '+value,c,21);
  }
  z+=divider(151)+r(101,186,'Index',green,20)+h(146,186,'V',ink,21)
    +h(203,186,'Tag',a,21)+h(387,186,'Line (16 bytes)',ink,21);
  const top=197;
  for(const i of seq(8)){
    const y=top+i*34, active=i===index;
    z+=t(86,y+24,i,active?green:mid,21,active?700:500)
      +bar(125,y,42,34,active?mint:light,edge)+bar(167,y,72,34,active?sky:light,edge)
      +h(146,y+24,active?1:0,active?green:mid,20);
    for(const k of seq(16))z+=bar(239+k*18.5,y,18.5,34,active?(k===off?b:sky):white,active?a:faint);
    if(active)z+=arrow(22,y+17,63,y+17,green,3.5)+h(203,y+24,tag,a,21)
       +rect(125,y,410,34,'none',green,0,3);
  }
  z+=l(23,524,'Read '+address+' again',ink,20)+arrow(166,517,205,517,mid,2.8)
    +box(205,497,76,40,'Hit',mint,green,22)+note(299,524,'Return byte at offset '+off,b,20);
  save(6,553,'After the initial miss and fill, another read of address 37 hits the valid line at index 2. Tag 0, offset 5.',z);
}
// 07. Each column is the state *after* serving the request above it.
{
  let z=l(18,31,'After each read')+r(542,31,'Initially empty',mid,20);
  const x=i=>131+i*105;
  for(const [k,stride] of [128,144].entries()){
    const events=camera(stride),rows=events.slice(0,4),y=77+k*307;
    assert.equal(events.filter(e=>!e.hit).length,k?16:256);
    z+=l(18,y,'Stride '+stride+' B',ink,22)+r(542,y,k?'Two lines in use':'One line in use',mid,21);
    for(const [j,label] of ['Read','Byte','Line 0','Line 1','Evicted'].entries())z+=note(18,y+[45,77,121,166,211][j],label);
    for(const [i,e] of rows.entries()){
      const cx=x(i)+45, c=e.row?b:a;
      z+=h(cx,y+45,(e.row?'B':'A')+'['+e.x+']',c,21)+t(cx,y+77,e.address,mid);
      if(i<3)z+=arrow(cx+30,y+37,cx+75,y+37,edge,2.5);
      for(const j of [0,1]){
        const block=e.slots[j], top=y+93+j*45, color=block?b:a;
        z+=block===null?bar(x(i),top,90,40,white,faint):box(x(i),top,90,40,'Block '+block,block?sand:sky,color,20);
        if(j===e.slot)z+=rect(x(i),top,90,40,'none',color,0,3.2);
      }
      const evict=e.old!==null&&!e.hit;
      z+=t(cx,y+211,evict?'Block '+e.old:'None',evict?ink:mid,19)
        +h(cx,y+250,e.hit?'Hit':'Miss',e.hit?green:bad,21);
    }
    if(!k)z+=divider(y+274);
  }
  save(7,654,'Resident and evicted blocks after each load. Only lines 0 and 1 are in use; the other six stay empty.',z);
}
// 08. Each rectangular slot represents a line of the same size. Highlight
// alternatives, not eight copies of one block.
{
  let z=l(17,31,'Where can block 9 go?')+r(543,31,'8 lines',mid,22);
  const target=9;
  for(const [i,ways] of [1,2,8].entries()){
    const y=86+134*i, sets=8/ways, set=target%sets;
    z+=l(17,y,['Direct-mapped','2-way','Fully associative'][i],ink,22)
      +r(543,y,'Set: '+target+' mod '+sets+' = '+set,green,21);
    for(const j of seq(sets)){
      const x=24+64*j*ways, w=64*ways;
      for(const k of seq(ways)){
        const match=j===set;
        z+=bar(x+k*64+3,y+19,58,38,match?mint:light,match?green:edge);
        if(match)z+=h(x+k*64+32,y+45,'W'+k,green,20);
      }
      z+=path('M'+(x+4)+' '+(y+64)+'v6h'+(w-8)+'v-6',j===set?green:mid,2)
        +t(x+w/2,y+93,'Set '+j,j===set?green:mid,19);
    }
  }
  z+=h(280,488,'W0 = way 0 in the selected set',mid,20);
  save(8,506,'The eligible ways of set 1 in direct and two-way caches, or set 0 in a fully associative cache',z);
}

// 09. Track physical slots, not list positions in an LRU stack.
function schedule(policy) {
  const refs=Array.from('ABCADBACD');
  const slots=[],last=[];
  return refs.map((item,i)=>{
    const hit=slots.includes(item);
    let j=slots.indexOf(item),victim=null;
    if(!hit){
      if(slots.length<3)j=slots.length;
      else {
        if(policy==='MIN'){
          const future=slots.map(v=>refs.indexOf(v,i+1)).map(k=>k===-1?Infinity:k);
          j=future.indexOf(Math.max(...future));
        }else j=last.indexOf(Math.min(...last));
        victim=slots[j];
      }
      slots[j]=item;
    }
    if(!hit||policy==='LRU')last[j]=i;
    return {item,hit,j,victim,slots:[...slots]};
  });
}
{
  let z='';
  for(const [k,policy] of ['FIFO','LRU','MIN'].entries()){
    const steps=schedule(policy), count=steps.filter(ref=>!ref.hit).length;
    assert.equal(count,[5,7,5][k]);assert.equal(steps[4].victim,'ABC'[k]);
    const y=30+229*k;
    z+=l(22,y,policy,ink,23)+h(280,y,'D replaces '+steps[4].victim,b,20)+r(537,y,count+' misses',bad,21);
    for(const [i,{item,j,hit,slots}] of steps.entries()){
      const x=24+i*57;
      z+=h(x+28,y+38,item,i===4?b:mid,21);
      for(const row of seq(3)){
        const top=y+50+35*row, active=j===row;
        z+=slots[row]?box(x+4,top,48,32,slots[row],active?(hit?mint:pink):light,active?(hit?green:bad):mid,20)
          :bar(x+4,top,48,32,white,faint);
      }
      if(i===4)z+=rect(x,y+11,56,170,'none',b,0,2.4);
      z+=h(x+28,y+174,hit?'H':'M',hit?green:bad,19);
    }
    if(k<2)z+=divider(y+197);
  }
  save(9,685,'Three slots after every request. At the first D, FIFO, LRU and MIN choose three different victims.',z);
}
// 10. Classify misses by running an equal-capacity fully associative LRU
// reference from the same cold start, before touching the seen-block set.
{
  const seq=[0,2,0,1,2], seen=new Set(), dm=[null,null], fa=[];
  const steps=seq.map(v=>{
    const directHit=dm[v%2]===v, refHit=fa.includes(v);
    const kind=directHit?'Hit':!seen.has(v)?'Compulsory':refHit?'Conflict':'Capacity';
    seen.add(v);dm[v%2]=v;
    if(refHit)fa.splice(fa.indexOf(v),1);
    fa.unshift(v);
    if(fa.length>2)fa.pop();
    return {v,kind,directHit,refHit,dm:[...dm],fa:[...fa]};
  });
  assert.deepEqual(steps.map(d=>d.kind),['Compulsory','Compulsory','Conflict','Compulsory','Capacity']);
  let z=l(17,32,'Block')+l(17,514,'Miss type',mid,20);
  for(const [i,y] of [0,1].entries()){
    const top=87+198*y;
    z+=l(17,top,i?'Fully associative LRU':'Direct-mapped',ink,22)+r(542,top,'After each read',mid,20);
    for(const j of [0,1])z+=note(21,top+46+j*43,i?(j?'Older':'Newest'):'Line '+j);
  }
  for(const [i,s] of steps.entries()){
    const x=123+i*85;
    z+=h(x+35,33,s.v);
    if(i<4)z+=arrow(x+62,25,x+93,25,edge,2);
    for(const [j,items] of [s.dm,s.fa].entries()){
      const y=87+j*198, hit=j?s.refHit:s.directHit;
      for(const k of [0,1]){
        const val=items[k],select=val===s.v;
        z+=val==null?bar(x,y+19+k*43,70,38,white,faint)
          :box(x,y+19+k*43,70,38,val,select?(hit?mint:pink):light,select?(hit?green:bad):mid);
      }
      z+=h(x+35,y+130,hit?'Hit':'Miss',hit?green:bad,20);
    }
    // Classify the direct-mapped miss, not the reference result below it.
    if(i===2||i===4)z+=circle(x+35,25,20,'none',i===2?a:b,2.5)
        +h(x+35,514,s.kind,i===2?a:b,21);
    else z+=h(x+35,514,'First',mid,20);
  }
  z+=divider(245)+divider(440)+l(17,474,'Why the direct-mapped cache missed',ink,22)
    +note(18,552,'First = first access to the block (compulsory)');
  save(10,570,'Cold references to 0, 2 and 1. The second 0 conflicts; the final 2 misses even under full associativity.',z);
}
// 11. In a 128 B, 2-way cache with 16 B lines, the byte address 37 has
// tag 0, set index 2 and offset 5. The one-hot way mux uses the two
// AND outputs; OR separately tells the consumer whether data is valid.
{
  const addr=37,sets=4,B=16,block=Math.floor(addr/B);
  const set=block%sets,tag=Math.floor(block/sets),offset=addr%B;
  const tags=[3,0],valid=[1,1],hit=tags.map((v,i)=>Number(valid[i]&&tag===v));
  assert.deepEqual(hit,[0,1]);
  let z=l(18,28,'Read byte '+addr,a,22)+r(542,28,sets+' sets, 2 ways',mid,20)
    +h(280,28,'Set '+set,ink,23)+line(280,37,280,57,ink,2.8)+dot(280,57);
  for(const index of [0,1]){
    const X=x=>index?560-x:x, c=hit[index]?green:mid, bg=hit[index]?mint:light;
    z+=join([[280,57],[X(158),57],[X(158),98]],ink,2.8)
      +h(X(71),78,'Way '+index,c,21);
    const start=(tags[index]*sets+set)*B;
    assert.equal(start+offset,index?37:229);
    for(const [x,w,label,str] of [[18,90,'Bytes',start+'-'+(start+B-1)],[108,57,'V',valid[index]],[165,90,'Tag',tags[index]]]){
      z+=bar(index?560-x-w:x,98,w,70,bg,c)+h(X(x+w/2),124,label,c,19)+h(X(x+w/2),155,str,c,x===18?19:22);
    }
    z+=arrow(X(210),168,X(210),207,c,2.8)
      +box(X(210)-29,207,58,40,'=',bg,c,26)
      +arrow(280,227,X(239),227,b,2.8)
      +arrow(X(210),247,X(210),279,c,2.8)+arrow(X(136.5),168,X(136.5),279,c,2.8)
      +box(X(172)-57,279,114,45,'AND',bg,c)
      +line(X(172),324,X(172),367,c,2.8)+dot(X(172),367,c)
      +h(X(114),355,'h'+index+' = '+hit[index],c,20)
      +arrow(X(172),367,X(240),367,c,2.8)
      +arrow(X(172),367,X(172),457,c,2.8)
      +join([[X(63),168],[X(63),427],[X(115),427],[X(115),457]],c,hit[index]?4:2.7);
  }
  z+=h(280,193,'Tag '+tag,b,19)+line(280,199,280,227,b,2.8)+dot(280,227,b)
    +box(240,346,80,42,'OR',mint,green)+arrow(280,388,280,413,green,2.8)
    +h(280,438,'Hit = 1',green)
    +path('M90 457H470L437 510H123Z',green,2.6,mint)+h(280,491,'Way mux',green,22)
    +arrow(280,510,280,552,green,3)+h(317,539,'Way 1',green,19,'start')
    +box(183,552,194,43,'Byte mux',sky,a)
    +r(113,581,'Offset '+offset,b,20)+arrow(124,574,183,574,b,2.8)
    +arrow(280,595,280,626,a,3)+h(280,651,'Byte at address '+addr,a,22);
  save(11,666,'The same set in two ways: compare tags, gate with valid bits, select way 1 and extract byte 5',z);
}

// 12. One byte at address A changes three times. Show state after each
// operation has drained to the next level; the last arrow is a line write.
{
  const ops=['Start','10','20','30','Evict'];
  let z=l(18,33,'Store')+divider(53);
  const x=i=>119+i*87;
  for(const [i,op] of ops.entries())z+=h(x(i)+36,33,op,i&&i<4?a:ink,22);
  for(const wb of [0,1]){
    const y=94+233*wb;
    z+=l(18,y,wb?'Write-back':'Write-through',ink,24)
      +r(540,y,wb?'1 line write':'3 store updates',green,21)
      +note(18,y+50,'Cache A',ink,20)+note(18,y+151,'Lower A',ink,20);
    let low=0;
    for(const i of seq(5)){
      const dirty=wb&&i>0&&i<4, tx=wb?i===4:i>0&&i<4;
      if(tx)low=wb?30:10*i;
      if(i===4)z+=bar(x(i),y+22,72,42,white,edge)
        +cross(x(i)+36,y+43,9,mid,2.5);
      else z+=box(x(i),y+22,72,42,10*i+(dirty?'*':''),dirty?sand:sky,dirty?b:a,23);
      if(tx)z+=arrow(x(wb?3:i)+36,y+65,x(i)+36,y+123,green,3.2);
      z+=box(x(i),y+123,72,42,low,tx?mint:light,tx?green:mid,22);
    }
  }
  z+=divider(280)+l(18,538,'* Dirty',b,21)+cross(244,531,8,mid,2.5)+note(264,538,'A no longer cached',mid,21);
  save(12,555,'Byte at address A after each operation. The lower level receives three store updates or one dirty line on eviction.',z);
}
// 13. Zoom the L1 misses rather than mixing two different denominators.
{
  const w=500,x=30,requests=1000,l1=900,l2=80,miss=requests-l1,dram=miss-l2;
  const a1=w*l1/requests,a2=w*l2/miss;
  let z=l(23,35,'L1',ink,25)+r(537,35,requests.toLocaleString('en-US')+' requests',ink,23)
    +bar(x,61,a1,58,sky,a)+bar(x+a1,61,w-a1,58,sand,b)
    +h(x+a1/2,98,l1+' hits',a,23)
    +path('M'+(x+a1)+' 122H530V236H30Z','none',0,light)
    +line(x+a1,122,x,236,edge,2)+line(530,122,530,236,edge,2)
    +l(27,165,'Hit rate: '+(100*l1/requests)+'%',a,21)
    +r(506,218,miss+' misses to L2',b,22)
    +arrow(507,131,507,180,b,2.8)
    +bar(x,240,a2,58,mint,green)+bar(x+a2,240,w-a2,58,sand,b)
    +h(x+a2/2,277,l2+' hits',green,23)+h(x+(w+a2)/2,277,dram,b,23)
    +l(25,338,'L2',ink,24)+note(72,338,'Local hit rate: '+(100*l2/miss)+'%',green,21)
    +arrow(480,299,480,367,b,3)
    +box(325,368,214,48,dram+' to memory',sand,b,23)
    +l(25,398,dram+' / '+requests.toLocaleString('en-US')+' = '+(100*dram/requests)+'%',b,23);
  save(13,434,'Only L1 misses reach L2. Of the 100 that do, 80 hit and 20 continue to memory.',z);
}

// 14. Entries are byte addresses, never visit numbers. The same elements
// are marked again in the physical layout in each of the last two strips.
{
  const elem=4,n=4,lineBytes=16;
  let z=l(18,31,'First four reads')+r(542,31,'Byte addresses',mid,21);
  for(const byCol of [0,1]){
    const c=byCol?b:a, X=36+280*byCol, hit=j=>byCol?j%n===0:j<n;
    const title=byCol?'Column walk':'Row walk';
    z+=h(X+104,81,title,c,23);
    for(const j of seq(16)){
      const row=Math.floor(j/n),col=j%n;
      z+=box(X+52*col,117+50*row,52,50,elem*j,hit(j)?c:row%2?light:white,hit(j)?white:mid,22);
    }
    z+=byCol?arrow(X-12,119,X-12,316,c,3):arrow(X+1,104,X+207,104,c,3);
    z+=h(X+104,354,'Step: '+(byCol?elem*n:elem)+' B',c,22);
    const y=446+byCol*82;
    z+=l(24,y,title,c,20)+r(536,y,byCol?'4 blocks':'1 block',c,20);
    const blocks=new Set();
    for(const j of seq(16)){
      const block=Math.floor(j*elem/lineBytes);
      if(hit(j))blocks.add(block);
      z+=bar(24+130*block+(j%n)*30.5,y+10,30.5,30,hit(j)?c:light,hit(j)?white:edge);
    }
    assert.equal(blocks.size,byCol?4:1);
  }
  z+=divider(376)+h(280,406,'Row-major layout: 16 B per block',ink,21);
  save(14,587,'Row and column walks over one aligned array, with the first four reads marked in the physical layout',z);
}

// 15a. Fix i and j throughout. The same k picks a column of A and
// a row of B. Blank cells are unused, not implicit zeroes.
{
  const row=[2,3],col=[5,7],i=0,j=1,d=54;
  const products=row.map((v,k)=>v*col[k]);
  const sum=products.reduce((x,y)=>x+y,0);
  assert.equal(sum,31);
  let z=h(88,31,'A: row i = '+i,a,22)+h(270,31,'B: column j = '+j,b,22)
       +h(470,31,'Product',ink,22);
  for(const k of [0,1]){
    const y=98+214*k, yc=y+d;
    const xA=34,xB=216;
    for(const r of [0,1])for(const c of [0,1]){
      const A=r===i, B=c===j;
      const cell=(x,used,active,value,fill,tint)=>{
        const u=x+c*d,v=y+r*d;
        if(!used)return bar(u,v,d,d,light,faint);
        return bar(u,v,d,d,active?fill:tint,fill)+h(u+d/2,v+36,value,active?white:fill,26);
      };
      z+=cell(xA,A,k===c,row[c],a,sky)+cell(xB,B,k===r,col[r],b,sand);
    }
    const x=xA+(k+.5)*d,yb=y+(k+.5)*d;
    z+=h(x,y-30,'k = '+k,a,20)+arrow(x,y-23,x,y,a,2.6)
      +l(339,yb-6,'k = '+k,b,20)+arrow(385,yb+5,325,yb+5,b,2.6)
      +h(179,yc+9,'×',ink,31)
      +h(443,yc-5,row[k],a,26)+h(470,yc-5,'×',ink,25)+h(497,yc-5,col[k],b,26)
      +h(470,yc+32,'= '+products[k],ink,25)
      +h(xA+d,y+135,'A['+i+','+k+']',a,21)+h(xB+d,y+135,'B['+k+','+j+']',b,21);
  }
  z+=divider(249)+divider(466)+l(23,571,'C['+i+','+j+'] = '+products.join(' + ')+' = '+sum,green,25)
    +join([[294,563],[365,563],[365,494],[507,494],[507,522]],green,3.2);
  for(const r of [0,1])for(const c of [0,1]){
    const x=426+c*d,y=522+r*d;
    z+=r===i&&c===j?box(x,y,d,d,sum,green,white,26):bar(x,y,d,d,light,faint);
  }
  save('15a',650,'A row 0 times B column 1. Index k pairs 2 with 5, then 3 with 7. The products add to 31 in C[0,1].',z);
}
// 15. Each highlighted square is a full 2-by-2 tile of scalar elements.
// I and J stay fixed. Only the shared tile coordinate K changes.
{
  const I=1,J=2,d=22,step=2*d;
  let z=l(20,30,'One tile of C',ink,25)+r(540,30,'2 × 2 entries per tile',mid,21);
  for(const [m,c,label] of [[0,a,'A'],[1,b,'B'],[2,green,'C']]){
    const x=[21,214,407][m];
    z+=h(x+66,77,label,c,25);
    for(const k of seq(3)){
      const y=98+184*k;
      const i=m===1?k:I,j=m===0?k:J;
      for(const row of seq(6))for(const col of seq(6)){
        const ir=Math.floor(row/2),jc=Math.floor(col/2);
        const active=i===ir&&j===jc;
        const bg=m===0&&ir===I?sky:m===1&&jc===J?sand:light;
        z+=rect(x+col*d,y+row*d,d,d,active?c:bg,active?white:faint,0,1.1);
      }
      for(const v of seq(4)){
        z+=line(x+v*step,y,x+v*step,y+132,edge,1.8)+line(x,y+v*step,x+132,y+v*step,edge,1.8);
      }
      z+=rect(x+j*step,y+i*step,step,step,'none',c,0,3);
      if(m===0){
        z+=h(183,y+40,'k = '+k,mid,19)+h(183,y+75,'×',ink,31)+arrow(356,y+66,397,y+66,green,3.5)
          +h(376,y+48,'+',green,25);
      }
      const label=m===0?'A['+I+','+k+']':m===1?'B['+k+','+J+']':'C['+I+','+J+']';
      z+=h(x+66,y+159,label,c,21);
    }
  }
  z+=divider(269)+divider(453);
  save(15,641,'Three pairs of two-by-two input tiles update output tile C[1,2], with indices counted from zero.',z);
}
