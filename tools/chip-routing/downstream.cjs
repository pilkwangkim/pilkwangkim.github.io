'use strict';
// node tools/chip-routing/downstream.cjs
const assert = require('node:assert/strict');
const {writeFileSync} = require('node:fs');
const {resolve} = require('node:path');
const {circle, line, poly, svg, text} = require('../dtco/graphics.cjs')();
const ink = '#162e43', wire = '#155997', extra = '#b34e13';
const label = (x, y, s, c = ink, a = 'middle') => text(x, y, s, 22, c, a, 700);
const rDriver = 100, rWire = 200, cap = 20; // Ω and fF
const source = 44, near = 196, far = 352, load = 484;

function ground(x, y) {
  return [15, 10, 5].map((r,i) => line(x-r, y+6*i, x+r, y+6*i, ink, 2.7)).join('');
}

function resistor(x0, x1, y, title, color) {
  const mid = (x0+x1)/2;
  const pts = [[x0, y], [mid-28, y]];
  for (let i=0; i<6; ++i) pts.push([mid-22.5+9*i, y+(i%2 ? 10 : -10)]);
  pts.push([mid+28, y], [x1, y]);
  return poly(pts, color, 3.1) + label(mid, y-23, title, color);
}

function capacitor(x, y, title, color) {
  return circle(x, y, 5, color) + line(x, y, x, y+37, color, 3)
    + [37,47].map(dy => line(x-18, y+dy, x+18, y+dy, color, 3.6)).join('')
    + line(x, y+47, x, y+80, color, 3) + ground(x, y+80)
    + label(x, y+121, title+' '+cap+' fF', color);
}

// Both grounded loads charge through the driver. Only those to the right of
// the blue resistor charge through that resistor. The output probe is fixed.
function panel(y, tap) {
  const caps = [tap, load];
  const driverPs = rDriver * cap * caps.length / 1000;
  const wirePs = rWire * cap * caps.filter(x => x >= far).length / 1000;
  const totalPs = driverPs + wirePs;
  assert.deepEqual([driverPs, wirePs, totalPs], tap===near ? [4,4,8] : [4,8,12]);
  let s = label(20, y-67, tap===near ? '(a) Near tap' : '(b) Far tap', ink, 'start');
  s += label(325, y-67, 'Elmore: '+driverPs+' ps', ink, 'end')
    + label(348, y-67, '+') + label(393, y-67, wirePs+' ps', wire)
    + label(430, y-67, '= '+totalPs+' ps', ink, 'start');
  s += line(source, y, source, y+21, ink, 3) + circle(source, y+42, 21, '#fff', ink, 3)
    + poly([[source-13,y+51],[source,y+51],[source,y+33],[source+13,y+33]], ink, 3)
    + line(source, y+63, source, y+80, ink, 3) + ground(source, y+80)
    + label(source, y+121, 'Step');
  s += resistor(source, near, y, 'Driver '+rDriver+' Ω', ink)
    + resistor(near, far, y, 'Wire '+rWire+' Ω', wire)
    + line(far, y, load, y, ink, 3)
    + line(load, y, load, y-16, ink, 3) + circle(load, y-21, 5, '#fff', ink, 2.7)
    + label(load, y-36, 'Out');
  return s + capacitor(tap, y, 'Extra', extra) + capacitor(load, y, 'Load', ink);
}

const body = '<title>Moving a second 20 fF load across the wire resistor changes its delay contribution.</title>'
  + panel(97, near) + line(18, 240, 542, 240, '#d2dde6', 1.6) + panel(337, far);
writeFileSync(resolve(__dirname, '../../assets/img/posts/chip-routing/downstream.svg'),
  svg(480, body).replaceAll('><', '>\n<')+'\n');
