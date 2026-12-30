// Local proof sheet, not a blog page. Run from the repository root.
'use strict';
const fs=require('node:fs');
const path=require('node:path');
const [baseline,dest]=process.argv.slice(2);
if(!baseline||!dest||!dest.endsWith('.html'))throw Error('Usage: node compare.cjs <old-svg-folder> <new-file.html>');
const db=JSON.parse(fs.readFileSync('_data/dtco.json','utf8')).articles;
const posts='_posts/2026-4Q';
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');
const svgImage=(raw,label)=>'<img alt="'+esc(label)+'" src="data:image/svg+xml;base64,'+raw.toString('base64')+'">';
const list=[];
for(const f of fs.readdirSync(posts).filter(f=>/-DTCO-\d\d-.*-KR\.md$/.test(f)).sort()){
  const doc=fs.readFileSync(path.join(posts,f),'utf8');
  const slug=f.slice(11,-3),num=slug.slice(5,7), rows=[];
  for(const full of JSON.parse(doc.match(/^dtco_units: (.+)$/m)[1])){
    const u=full.slice(0,2),unit=db[u];
    for(const [idx,img] of unit.diagrams.entries()){
      const current=fs.readFileSync('.'+img.src);
      const old=fs.readFileSync(path.join(baseline,path.basename(img.src)));
      if(old.equals(current))continue;
      const id='plate-'+u+'-'+(idx+1);
      const title=num+'편 · 그림 '+img.number;
      rows.push([img.number,'<section id="'+id+'"><h2>'+title+'<small>'+esc(unit.chapter.ko)+'</small></h2>'
        +'<div class="pair"><figure><figcaption>이전</figcaption>'+svgImage(old,'이전 '+title)+'</figure>'
        +'<figure><figcaption>수정 후</figcaption>'+svgImage(current,img.alt.ko)+'</figure></div>'
        +'<p>'+esc(img.caption.ko)+'</p><footer><a href="/posts/'+slug+'/#'+id+'">한글 본문 ↗</a>'
        +'<a href="/posts/'+slug.slice(0,-3)+'/#'+id+'">English ↗</a></footer></section>']);
    }
  }
  if(rows.length)list.push({num,rows:rows.sort((a,b)=>a[0]-b[0])});
}
const count=list.reduce((n,a)=>n+a.rows.length,0);
if(!count)throw Error('No changed diagrams');
const header=`<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DTCO · 그림 수정 전후</title>
<style>
*{box-sizing:border-box}body{max-width:1216px;margin:auto;padding:0 24px 80px;color:#172f45;background:#f2f5f7;font:16px/1.6 system-ui,sans-serif}
h1{margin:36px 0 15px;font-size:26px}nav,footer{display:flex;gap:16px;flex-wrap:wrap}nav{position:sticky;top:0;background:#f2f5f7;padding:12px 0;border-bottom:1px solid #b9c7d0}
a{text-decoration:none;color:#155583;font-weight:600}a:hover{text-decoration:underline}section{scroll-margin-top:70px;padding:14px 0 28px;border-bottom:1px solid #b9c7d0}
h2{font-size:20px;line-height:1.5}small{margin-left:20px;font-weight:500;color:#4b6275}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}figure{margin:0;background:white}figcaption{padding:8px 12px;font-weight:700;background:#e3e9ed;color:#445767}
figure+figure figcaption{background:#174c75;color:white}img{display:block;width:100%;max-width:560px;height:auto;margin:12px auto}p{max-width:55em;word-break:keep-all}
@media(max-width:760px){body{padding:0 14px 24px}small{display:block;margin:0}nav{gap:14px;font-size:14px}.pair{grid-template-columns:1fr}section{scroll-margin-top:94px}}
</style><h1>DTCO · 그림 수정 전후 (${count})</h1>`;
const nav=list.map(v=>'<a href="#vol-'+v.num+'">'+v.num+'편</a>').join('');
const body=list.map(v=>'<div id="vol-'+v.num+'" style="scroll-margin-top:80px">'+v.rows.map(x=>x[1]).join('')+'</div>').join('');
fs.writeFileSync(dest,header+'<nav>'+nav+'</nav>'+body+'</html>',{flag:'wx'});
console.log('Compared',count,'figures in',list.length,'volumes.');
