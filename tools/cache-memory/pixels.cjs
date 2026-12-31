'use strict';
// node tools/cache-memory/pixels.cjs (rsvg-convert, cwebp)
const {resolve} = require('node:path');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {svg, text, line, rect, arrow} = require('../dtco/graphics.cjs')();
const dir = resolve(__dirname, '../../assets/img/posts/cache-memory');
const pixels = [[210,210,200,200],[190,30,20,190],[180,30,20,180],[170,160,160,170]];
const sum = pixels.flat().reduce((s,x)=>s+x,0);
const navy='#132c40', blue='#0b608f', copper='#ae4407', muted='#456174', gray='#cad9e2';
const title=(x,y,s,size=24,color=navy)=>text(x,y,s,size,color,'middle',700);
const square=(x,y,d,v)=>rect(x,y,d,d,'rgb('+[v,v,v].join(',')+')','#fff',0,2)
  +title(x+d/2,y+.63*d,v,.36*d,v>=135?'#0c1d29':'#fff');
function walk(x,y,d,down){
  const ink=down?copper:blue;
  let g=title(x+2*d,y-.66*d,down?'By column':'By row',.55*d,ink);
  pixels.forEach((row,i)=>row.forEach((v,j)=>{g+=square(x+d*j,y+d*i,d,v);}));
  g+=rect(x,y,d*(down?1:4),d*(down?4:1),'none',ink,0,.065*d);
  g+=down?arrow(x-.26*d,y,x-.26*d,y+4*d,ink,d*.065):arrow(x,y-.26*d,x+4*d,y-.26*d,ink,d*.065);
  const first=down?pixels.map(row=>row[0]):pixels[0];
  return g+title(x+2*d,y+4.56*d,first.join('   ')+'   …',.36*d,ink);
}
function cover(mobile){
  const [w,h,d]=mobile?[560,896,69]:[960,540,69];
  const msg='Same 16 pixels. Same sum: '+sum+'.';
  assert.equal(sum,2320);
  let g=rect(0,0,w,h,'#f9fcfe','none');
  if(mobile){
    g+=title(280,41,msg,30)+walk(142,143,d,false)+line(48,479,512,479,gray,2)
      +walk(142,558,d,true);
  }else{
    g+=title(480,61,msg,43)+walk(106,180,d,false)+walk(578,180,d,true)+line(480,108,480,508,gray,2);
  }
  const source='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+
    '" viewBox="0 0 '+w+' '+h+'" font-family="Arial, Helvetica, sans-serif">'+g+'</svg>';
  const png=execFileSync('rsvg-convert',['-w',mobile?'1120':'2160'],{input:source,maxBuffer:8e6});
  execFileSync('cwebp',['-quiet','-lossless','-o',resolve(dir,mobile?'cover-mobile.webp':'cover.webp'),'--','-'],{input:png});
}
cover(false);
cover(true);

// Same input, new calculation: two reads produce one difference.
{
  let g=title(280,31,'Brightness difference by column',26);
  const [A,B]=pixels,delta=A.map((v,i)=>Math.abs(v-B[i]));
  assert.deepEqual(delta,[20,180,180,10]);
  const d=72, X=i=>174+i*91;
  g+=title(86,119,'Row A',24,blue)+title(86,191,'Row B',24,copper)
    +title(86,317,'|A − B|',23);
  for(let i=0;i<4;i++){
    const x=X(i);
    g+=title(x+36,66,'x = '+i,20,muted)+square(x,74,d,A[i])+square(x,146,d,B[i])
      +arrow(x+36,226,x+36,266,muted,3)+square(x,272,d,delta[i]);
  }
  g+=line(12,363,548,363,gray,2)+title(280,398,'Read order for four output pixels',23);
  for(let i=0;i<8;i++){
    const j=Math.floor(i/2),x=44+j*134+(i%2)*58,c=i%2?copper:blue;
    g+=title(x,443,(i%2?'B':'A')+'['+j+']',21,c)
      +title(x,475,pixels[i%2][j],23);
    if(i%2===1&&i<7)g+=arrow(x+25,437,x+51,437,muted,2.4);
    if(i%2===0)g+=line(x-22,453,x+80,453,gray,2);
  }
  fs.writeFileSync(resolve(dir,'00.svg'),svg(495,'<title>Four pairs of pixels give four absolute differences</title>'+g).replaceAll('><','>\n<')+'\n');
}
