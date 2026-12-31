// Run with node tools/cache-memory/test-labs.cjs. No DOM or dependencies.
// Pass a local preview URL to also test live controls in Chrome via Playwright.
'use strict';
const assert = require('node:assert/strict');
const {Cache, camera, replace, runWrites, matrix} = require('../../assets/js/cache-memory.js');

// Independent LRU oracle: keep only an ordered queue of block IDs in each set.
function queueMissCount(padding, rows, ways) {
  const sets = Array.from({length:8/ways}, () => []);
  let misses = 0;
  for (let x = 0; x < 128; x++) {
    for (let y = 0; y < rows; y++) {
      const block = (x + (128 + padding) * y) >> 4;
      const set = sets[block % sets.length], hit = set.indexOf(block);
      if (hit === -1) misses++;
      else set.splice(hit, 1);
      set.unshift(block);
      if (set.length > ways) set.pop();
    }
  }
  return misses;
}
for (const rows of [2,3]) for (const ways of [1,2,4,8]) for (let pad=0; pad<=128; pad++) {
  const c = camera(pad,rows,ways).cache;
  assert.equal(c.count, rows*128);
  assert.equal(c.misses, queueMissCount(pad,rows,ways));
  assert.equal(c.readBytes, c.misses*16);
  assert.equal(c.writtenBytes, 0);
}
assert.deepEqual([0,1,4,8,12,16,17,128].map(p=>camera(p).cache.misses),[256,256,208,144,80,16,17,256]);
assert.equal(camera(0,2,1,false,256).cache.misses,16);
assert.equal(camera(0,3,2).cache.misses,384);
assert.equal(camera(0,3,4).cache.misses,24);
assert.equal(camera(0,2,2).cache.misses,16);
const {trace}=camera(0,2,1,true);
assert.deepEqual(trace.slice(0,6).map(e=>e.a),[0,128,1,129,2,130]);
assert.equal(trace[1].blocks[0][0],8);
assert.equal(trace[2].evicted.block,8);
assert.equal(trace[2].blocks[0][0],0);

// With no padding, each switch of rows forces a new fill. Under the
// register assumption, saved A values are consumed once and never reloaded.
for (const n of [1,2,4,8,16]) {
  const run = camera(0,2,1,true,128,n);
  assert.equal(run.cache.misses,256/n);
  assert.equal(run.cache.readBytes,4096/n);
  const held = new Set();
  let peak=0;
  for (const [i,e] of run.trace.entries()) {
    assert.equal(e.hit,i%n!==0);
    assert.equal(e.index,Math.floor(i/32));
    if (e.y===0) held.add(e.x);
    else assert.ok(held.delete(e.x));
    peak=Math.max(peak,held.size);
  }
  assert.equal(peak,n);
  assert.equal(held.size,0);
  assert.equal(new Set(run.trace.map(e=>e.a)).size,256);
}
assert.throws(()=>camera(0,2,1,true,128,3),RangeError);

const bytes = new Cache({initial:a=>a%256});
for(let a=0; a<65536; a++){
  const {index,offset,tag}=bytes.decode(a);
  assert.equal(index,(a>>4)&7);
  assert.equal(offset,a&15);
  assert.equal(tag,a>>7);
}
assert.deepEqual([37,38,165,37,65535].map(a=>{
  const e=bytes.access(a);
  return [e.hit,e.result,e.evicted?.block];
}),[[false,37,undefined],[true,38,undefined],[false,165,2],[false,37,10],[false,255,undefined]]);
assert.throws(()=>bytes.access(15,undefined,undefined,2),RangeError);

function bestScore(picks) {
  const {history,misses} = replace('You',picks);
  return history.length===9 ? misses : Math.min(...[0,1,2].map(i=>bestScore([...picks,i])));
}
assert.equal(replace('You').history.length,4);
assert.equal(replace('You',[2,0]).history.length,9);
assert.equal(bestScore([]),replace('OPT').misses);
assert.deepEqual(['FIFO','LRU','Random','OPT'].map(p=>replace(p).misses),[5,7,6,5]);

for(const back of [false,true]) for(const allocate of [false,true]){
  const {history:h,cache:c} = runWrites(back,allocate);
  assert.equal(h[2].lower[0],back && allocate?0:30);
  assert.equal(h[3].lower[0],30);
  assert.equal(h[5].result,30);
  assert.equal(c.readBytes,allocate?64:48);
  assert.equal(c.writtenBytes,back && allocate?16:3);
  // No-write-allocate applies only on a write MISS; a hit still modifies the slot.
  const {history} = runWrites(back,allocate,[[0],[0,20],[16,10],[0],[16]]);
  assert.equal(history[1].hit,true);
  assert.equal(history[1].dirty,back);
  assert.equal(history[2].bypass,!allocate);
  assert.equal(history[3].result,20);
  assert.equal(history[4].result,10);
}
for (const [order,miss,written] of [
  ['row',64,0],['col',256,0],['ijk',5400,9024],['ikj',2568,9408],['bt',2568,9072],['tile',2724,11712]
]) {
  const {cache,panels,first}=matrix({order});
  assert.equal(cache.count,panels.length===1?256:16384);
  assert.equal(cache.misses,miss);
  assert.equal(cache.readBytes,miss*16);
  assert.equal(cache.writtenBytes,written);
  assert.equal(panels.reduce((s,p)=>s+p.miss.reduce((a,b)=>a+b,0),0),miss);
  assert.ok(first.every(e=>!e.store||e.hit));
}
assert.equal(matrix({order:'col',layout:'col'}).cache.misses,64);
assert.equal(matrix({order:'col',ways:16}).cache.misses,64);
const col = matrix({order:'col'}).first.slice(0,16);
assert.deepEqual(col.map(e=>e.index),Array.from({length:16},(_,i)=>4*(i%2)));
assert.equal(new Set(col.filter(e=>e.index===0).map(e=>e.block)).size,8);
assert.equal(matrix({order:'row',layout:'col'}).cache.misses,256);
assert.equal(matrix({order:'tile',tile:1}).cache.misses,matrix({order:'ikj'}).cache.misses);
console.log('OK: 1,032 camera traces, 65,536 address splits, replacement, write and matrix cases.');

// A correct trace is insufficient if a UI action changes the wrong state.
// In particular, the Back button and write-back selector both use "back".
async function checkPlayer(url) {
  const {chromium}=require('playwright');
  const browser=await chromium.launch({channel:'chrome'});
  try {
    for(const lang of ['','-KR']) for(const width of [390,1366]) {
      const page=await browser.newPage({viewport:{width,height:900},isMobile:width<500,hasTouch:width<500});
      page.setDefaultTimeout(5000);
      await page.goto(new URL('/posts/Cache-Memory'+lang+'/',url).href,{waitUntil:'domcontentloaded'});
      const lab=page.locator('[data-cm="6"]');
      const click=k=>lab.locator('[data-do="'+k+'"]').click();
      const choose=(k,v)=>lab.locator('[data-field="'+k+'"]').selectOption(String(v));
      const bars=()=>lab.locator('.cm-gauge i').evaluateAll(els=>els.map(e=>parseFloat(e.style.width)));
      const active=()=>lab.locator('.cm-focus b').innerText();
      const step=()=>lab.locator('.cm-ops .cm-active').innerText();
      assert.equal(await step(),'W A=30');
      assert.equal(await active(),'16');
      await choose('back',0);
      assert.equal(await step(),'W A=30');
      assert.equal(await active(),'19');
      assert.match(await lab.locator('svg').textContent(),/Dirty = 0.*A = 30/);
      await click('back');
      assert.equal(await step(),'W A=20');
      await choose('back',1);
      const before=await bars();
      await click('step');
      assert.equal((await bars())[0],before[0]); // no write-back traffic on the hit
      await click('step');
      assert.equal(await active(),'48');
      // A becomes dirty, then a read of B writes A back and fills B.
      const endpoints=await lab.locator('svg').evaluate(svg=>{
        const cells=[...svg.querySelectorAll('rect')].slice(-3).map(x=>x.getBBox());
        return [...svg.querySelectorAll('path')].map(line=>{
          const {x,y}=line.getPointAtLength(0);
          return [y>cells[0].y/2?'up':'down',cells.findIndex(r=>x>=r.x&&x<=r.x+r.width)];
        });
      });
      assert.deepEqual(endpoints,[['down',0],['up',1]]);
      await click('end');
      assert.equal(await active(),'80');
      await choose('back',0);
      assert.equal(await active(),'67');
      await choose('allocate',0);
      assert.equal(await active(),'51');
      for(const [k,v] of [['rw','W'],['addr','2'],['val','40']])
        await lab.locator('[data-add="'+k+'"]').selectOption(v);
      await click('back');
      await click('append');
      assert.equal(await step(),'W C=40');
      assert.match(await lab.locator('svg').textContent(),/C = 40/);
      await page.close();
    }
    console.log('OK: Write policy, playback, branch edits and transfer endpoints in both languages and widths.');
  } finally { await browser.close(); }
}
if(process.argv[2]) checkPlayer(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1;});
