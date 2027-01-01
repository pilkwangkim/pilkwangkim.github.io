'use strict';
const assert = require('node:assert/strict');
const { reconstruct, network, frames, valid } = require('../assets/js/article-labs-fftmore');
const close = (a,b) => assert(Math.abs(a-b) < 1e-9, a + ' != ' + b);
const tau = 2*Math.PI;
const direct = (x,k) => [Math.cos, Math.sin].map(f =>
  x.reduce((sum,v,n) => sum + v*f(-tau*n*k/x.length), 0));

for (const slow of [true,false]) for (const fast of [true,false]) {
  for (let phase = -180; phase <= 180; phase += 15) {
    const { signal,spectrum,restored } = reconstruct({slow,fast,phase});
    signal.forEach((v,n) => {
      const a = Math.cos(tau*3*n/32), b = .5*Math.cos(tau*7*n/32+Math.PI*phase/180);
      close(v,a+b);
      close(restored[n],(slow ? a : 0)+(fast ? b : 0));
      direct(signal,n).forEach((value,i) => close(spectrum[n][i],value));
    });
  }
}

const expected = {one:[4,2,1],five:[4,2,2],two:[8,4,2],all:[8,8,8]};
for (const [mode,counts] of Object.entries(expected)) for (let stage = 1; stage <= 3; stage++) {
  const {order,stages,base,added} = network({mode,stage});
  assert.deepEqual(order,[0,4,2,6,1,5,3,7]);
  assert.deepEqual(base,[4,2,1].slice(0,stage));
  assert.deepEqual(base.map((n,i) => n+added[i]),counts.slice(0,stage));
  for (let j=1;j<=3;j++) {
    stages[j].forEach((node,r) => {
      // Every row must actually depend on the two inputs drawn one stage to its left.
      const h = 2**(j-1);
      assert.deepEqual(node.pair, [r & ~h,r | h]);
      if (node.kind) assert(node.pair.every(i=>stages[j-1][i].kind));
    });
  }
  stages[3].forEach((node,k) => direct([1,2,3,0,0,0,0,0],k).forEach((v,i)=>close(node.value[i],v)));
}

for (const size of [16,32,64]) for (const record of ['A','B']) {
  for (let start=0;start<=128-size;start+=4) {
    const {signal,columns,selected,peak} = frames({size,record,start});
    assert.equal(columns.length,(128-size)/4+1);
    assert.equal(selected,columns[start/4]);
    signal.forEach((sample,n) => {
      const m = record === 'A' ? n : 127-n;
      close(sample,Math.cos(tau*m*(m<64 ? 3 : 7)/32));
    });
    const w = Array.from({length:size},(_,i) => Math.sin(Math.PI*i/size)**2);
    const input = w.map((v,n) => v*signal[start+n]);
    selected.forEach((v,k) => {
      const gain = k===0 || k===size/2 ? 1 : 2;
      close(v,gain*Math.hypot(...direct(input,k))/w.reduce((a,b)=>a+b,0));
      assert(v>=0 && v<=1+1e-9);
    });
    if (size>16 && (start+size<=64 || start>=64)) {
      assert.equal(peak,(record==='A')===(start<64) ? 3 : 7);
      close(Math.max(...selected),1);
    }
  }
}
for (const key of ['reconstruct','network','window']) {
  for (const state of [null,undefined,'',[],{},NaN]) assert(!valid(key,state));
}
assert.throws(() => reconstruct({slow:true,fast:false,phase:2}));
assert.throws(() => reconstruct({slow:1,fast:true,phase:30}));
assert.throws(() => network({mode:'five',stage:4}));
assert.throws(() => network({mode:'one',stage:1,extra:2}));
assert.throws(() => frames({record:'A',size:64,start:68}));
assert.throws(() => frames({record:'B',size:16,start:3}));
console.log('FFT: 100 reconstructions, 12 network traces and 142 windowed spectra passed.');
