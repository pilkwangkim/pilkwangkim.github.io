'use strict';
// Run from the repository root: node tools/fft_diagrams.js
const fs = require('node:fs');
const navy = '#152f47', muted = '#435f75', blue = '#155886', rust = '#b34516';
const rule = '#b6c8d4';
const range = n => Array.from({ length: n }, (_, i) => i);
let svg = [];
const put = line => svg.push(line);
function save(name, title, height) {
  fs.writeFileSync('assets/img/posts/2026-12-29-fft/' + name + '.svg', [
    '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="' + height + '" viewBox="0 0 680 ' + height + '" role="img">',
    '<title>' + title + '</title>', '<rect width="100%" height="100%" fill="#f7f9fa"/>',
    '<g font-family="Arial, Helvetica, sans-serif">', ...svg, '</g></svg>', ''
  ].join('\n'));
  svg = [];
}
function label(x, y, msg, size = 24, color = navy, anchor = 'start', weight = 500) {
  put(`<text x="${x}" y="${y}" font-size="${size}" fill="${color}" text-anchor="${anchor}" font-weight="${weight}">${msg}</text>`);
}
function path(d, stroke = rule, width = 2, dash = '') {
  put(`<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${width}"${dash ? ' stroke-dasharray="' + dash + '"' : ''}/>`);
}
// Two illustrative wave packets, not digitized recordings.
for (const [x, wave, color] of [[116, 'P', blue], [367, 'S', rust]]) {
  label(x, 38, wave + ' arrival', 26, color, 'start', 700);
  path('M' + x + ' 52V342', color, 2, '5 6');
}
for (const [row, y] of [125, 270].entries()) {
  label(22, y + 9, 'AB'[row], 28, navy, 'start', 700);
  path(`M60 ${y}H648`);
  for (const [j, x] of [116, 367].entries()) {
    const amplitude = j === row ? 19 : 68;
    const points = range(481).map(i => {
      const t = i / 480, u = 9 * t;
      const envelope = u * Math.exp(1-u) * (1-t);
      const wave = Math.sin(78*t) + 0.22*Math.sin(137*t);
      return (x + i/2) + ' ' + (y - amplitude * envelope * wave).toFixed(1);
    });
    path('M'+points.join(' L'), j ? rust : blue, 2.6);
  }
}
label(60, 377, 'Schematic', 23, muted);
path('M255 369H645M633 361L645 369L633 377', muted);
label(450, 357, 'Time', 24, muted, 'middle');
save('arrivals-p-s', 'Earlier P and later S arrivals. Compare the relative amplitudes within each trace.', 401);

// Mark the same index in three different relationships on a single DFT grid.
const xBin = k => 55 + 18 * k;

for (const [i, [title, k]] of [['Motor frequencies', 7], ['Conjugate pair', 29], ['Final butterfly', 19]].entries()) {
  const y = 87 + 140 * i;
  label(25, y - 45, title, 26, navy, 'start', 700);
  label(647, y - 45, ['3 Hz + 7 Hz', '32 − 3 = 29', '3 + 16 = 19'][i], 25, muted, 'end');
  path(`M55 ${y}H613`);
  for (const n of range(32)) {
    const x = xBin(n);
    if (n === 3) put(`<circle cx="${x}" cy="${y}" r="9" fill="${blue}"/>`);
    else if (n === k) put(`<path d="M${x} ${y-11}l11 11-11 11-11-11Z" fill="${rust}"/>`);
    else path(`M${x} ${y-6}v12`, rule);
    if ([0,3,k,31].includes(n)) label(x,y+35,n,23,n===3 ? blue : n===k ? rust : muted,'middle',n===3||n===k?700:400);
  }
}
save('bin-pairs', 'One bin, three relationships on the same grid of 32 bins.', 423);

// One isolated motor. Normalize by the measured duration in samples, not FFT length.
const xFreq = f => 72 + (f-4) * 71;
for (const [j, [m, n, title]] of [[32,32,'1 s measured'],[32,64,'1 s measured + zeros'],[64,64,'2 s measured']].entries()) {
  const base = 176 + j * 225;
  label(24,base-137,title,26,navy,'start',700);
  label(652,base-137,'Δf = '+(32/n)+' Hz',24,muted,'end');
  for (const a of [0, 0.5]) {
    path('M72 '+(base-210*a)+'H640');
    label(58, base - 210*a + 7, a, 22, muted, 'end');
  }
  for (const f of [4,6,7.5,9,12]) label(xFreq(f),base+30,f,23,muted,'middle');
  for (const k of range(n/2)) {
    const f = 32*k/n;
    if (f < 4 || f > 12) continue;
    const [re,im] = [Math.cos,Math.sin].map(fn => range(m).reduce((sum,t)=>
      sum + 0.5*Math.cos(2*Math.PI*7.5*t/32)*fn(-2*Math.PI*k*t/n), 0));
    const a = Math.hypot(re,im)*2/m;
    const x = xFreq(f), y = +(base-210*a).toFixed(2), color = f === 7.5 ? rust : blue;
    path(`M${x} ${base}V${y}`, color, 4);
    put(`<circle cx="${x}" cy="${y}" r="5" fill="${color}"/>`);
  }
}
label(356,697,'Frequency (Hz)',24,navy,'middle');
save('padding', 'One-sided amplitude near 7.5 Hz. Zero padding interpolates; collecting more samples changes the spectrum.', 716);
