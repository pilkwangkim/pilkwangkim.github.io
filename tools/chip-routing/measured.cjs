'use strict';
// Usage: node tools/chip-routing/measured.cjs PATH_TO_RUNS
// PATH_TO_RUNS/{large,medium,small}.{log,json} and matching DEF subfolders,
// from the three CASE settings in assets/code/chip-routing/gcd.tcl.
// This parser checks the subset emitted by this particular GCD flow. Reject
// unsupported segments, since silently dropping them would distort the maps.
const fs = require('node:fs');
const {resolve} = require('node:path');
const assert = require('node:assert/strict');
const {svg, text, rect, line} = require('../dtco/graphics.cjs')();

assert(process.argv[2], 'Pass the directory containing the GCD runs.');
const root = resolve(process.argv[2]);
const output = resolve(__dirname, '../../assets');
const load = name => fs.readFileSync(resolve(root, name), 'utf8');
const SCALE = 2; // same two viewBox units per micrometre across all three dies

function parseDef(source) {
  const dbu = +source.match(/^UNITS DISTANCE MICRONS (\d+) ;/m)[1];
  const [, width, height] = source.match(/^DIEAREA \( 0 0 \) \( (\d+) (\d+) \) ;/m);
  const rows = [...source.matchAll(/^ROW ROW_\d+ \S+ (\d+) (\d+) \S+ DO (\d+) BY 1 STEP (\d+) 0 ;/gm)];
  const pitch = rows[1][2] - rows[0][2];
  for (let i = 0; i < rows.length; i++) {
    const [, x, y, n, step] = rows[i];
    assert(x === rows[0][1] && +y === +rows[0][2] + i * pitch);
    assert(n === rows[0][3] && step === rows[0][4]);
  }
  const [, count, nets] = source.match(/^NETS (\d+) ;\n([\s\S]+?)^END NETS/m);
  const paths = {SIGNAL: [], CLOCK: []};
  const length = {SIGNAL: 0, CLOCK: 0};
  let type, viaCount = 0, netCount = 0;
  const segment = /^\s*(?:\+ ROUTED|NEW) metal\d+(?: TAPER)? \( (\d+) (\d+)(?: \d+)? \) (?:\( (\d+|\*) (\d+|\*)(?: \d+)? \)|(via\d+_\d+))(?: ;)?$/;
  for (const row of nets.trimEnd().split('\n')) {
    const use = row.match(/\+ USE (\w+)/);
    if (use) {
      type = use[1];
      assert(Object.hasOwn(paths, type));
      netCount++;
      continue;
    }
    if (!/^\s*(?:\+ ROUTED|NEW)/.test(row)) {
      assert(!/metal|via\d|FIXED|COVER|USE/.test(row), row);
      continue; // a pin list can extend to the following line
    }
    const matched = row.match(segment);
    assert(matched && type, row);
    const [, sx, sy, tx, ty, via] = matched;
    if (via) {
      viaCount++;
      continue;
    }
    // Ignore optional end extensions: these maps show wire centerlines.
    const [x, y] = [+sx, +sy];
    const [u, v] = [tx === '*' ? x : +tx, ty === '*' ? y : +ty];
    assert(Math.max(x, u) <= +width && Math.max(y, v) <= +height, row);
    assert((x === u) !== (y === v), row);
    paths[type].push('M' + x + ' ' + y + (x === u ? 'V' + v : 'H' + u));
    length[type] += Math.abs(x - u) + Math.abs(y - v);
  }
  assert.equal(netCount, +count);
  return {
    paths, dbu, netCount, viaCount,
    die_width_um: width / dbu, die_height_um: height / dbu,
    core_width_um: rows[0][3] * rows[0][4] / dbu,
    core_height_um: rows.length * pitch / dbu,
    def_signal_um: length.SIGNAL / dbu, def_clock_um: length.CLOCK / dbu
  };
}

function measured(name) {
  const log = load(name + '.log');
  const raw = load(name + '.json');
  const data = JSON.parse(raw);
  const {paths, dbu, netCount, viaCount, ...geometry} =
    parseDef(load(name + '/gcd_nangate45_route-tcl.def'));
  const last = pattern => +[...log.matchAll(pattern)].at(-1)[1];
  const total = log.match(/^Total\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+\d+ *\/ *\d+ *\/ *(\d+)\s*$/m);
  // OpenROAD writes the same metric key after each legalization. Explicitly
  // select the final entry and cross-check it against the log at log precision.
  const hpwl = [...raw.matchAll(/"dpl__route__wirelength__estimated":\s*([\d.]+)/g)];
  const lastHpwl = +hpwl.at(-1)[1];
  assert.equal(hpwl.length, [...log.matchAll(/^legalized HPWL/gm)].length);
  assert(Math.abs(lastHpwl - last(/^legalized HPWL\s+([\d.]+) u/gm)) <= .055);
  const util = +data['DPL::utilization'];
  assert.equal(util, last(/\[INFO DPL-0009\] Utilization:\s+([\d.]+)%/g));
  assert.equal(netCount, data.route__net);
  assert.equal(viaCount, data.route__vias);
  assert.equal(Math.trunc(geometry.def_signal_um + geometry.def_clock_um), data.route__wirelength);
  assert.equal(+data['DRT::drv'], last(/^Final DRT violations: (\d+)/gm));
  assert.equal(+data['DRT::drv'], data.route__drc_errors);
  assert.equal(data.flow__errors__count, 0);
  assert(Math.abs(100 * total[2] / total[1] - total[3]) < .005);
  const slack = +data['DRT::worst_slack_max'], tns = +data['DRT::tns_max'];
  assert(Math.abs(slack - last(/^worst slack max ([-\d.]+)/gm)) <= .000005);
  assert(Math.abs(tns - last(/^tns max ([-\d.]+)/gm)) <= .000005);
  const metrics = {
    case: name, ...geometry, dpl_utilization_pct: util, last_legalized_hpwl_um: lastHpwl,
    drt_wirelength_um: data.route__wirelength, drt_vias: viaCount,
    grt_resource: +total[1], grt_demand: +total[2], grt_usage_pct: +total[3],
    grt_total_congestion: +total[4], final_drt_violations: +data['DRT::drv'],
    worst_max_slack_ps: (slack * 1000).toFixed(2), tns_max_ps: (tns * 1000).toFixed(2),
    flow_ms: last(/^Flow ms: (\d+)/gm)
  };
  return {metrics, dbu, paths};
}

const runs = ['large', 'medium', 'small'].map(measured);
const ink = '#162e43', muted = '#465e71', signal = '#155997', clock = '#b34e13';
const margin = 16;
const gap = (560 - 2 * margin - SCALE * runs.reduce((s, d) => s+d.metrics.die_width_um, 0)) / 2;
let x = margin;
let body = '<title>GCD routed wire centerlines on three dies at the same scale</title>';
for (const {metrics: m, dbu, paths} of runs) {
  const w = m.die_width_um * SCALE, h = m.die_height_um * SCALE;
  const cx = x + w / 2, base = 265;
  const name = m.case[0].toUpperCase() + m.case.slice(1);
  body += text(cx, base-h-35, name, 23, ink, 'middle', 700);
  body += text(cx, base-h-10, m.dpl_utilization_pct + '% util.', 21, muted);
  body += rect(x, base-h, w, h, '#f8fbfd', '#879aaa', 0, 1.3);
  // Y is positive up in DEF. Preserve physical coordinates instead of scaling
  // by each die separately. Separate subpaths avoid inventing connectivity.
  const scale = SCALE / dbu;
  body += '<g transform="translate(' + x + ' ' + base + ') scale(' + scale + ' ' + -scale + ')" fill="none">';
  for (const [use, col, width] of [['SIGNAL', signal, .78], ['CLOCK', clock, 1.65]]) {
    body += '<path stroke="' + col + '" stroke-width="' + width/scale + '" d="' +
        paths[use].join('\n') + '"/>';
  }
  body += '</g>';
  body += text(cx, base+29, m.drt_wirelength_um.toLocaleString('en-US')+' µm', 22, ink, 'middle', 600);
  x += w + gap;
}
body += line(21,335,21+25*SCALE,335,ink,3) + line(21,329,21,341,ink,2)
      + line(71,329,71,341,ink,2) + text(84,342,'25 µm',21,ink,'start')
      + line(207,335,238,335,signal,2) + text(249,342,'Signal',21,ink,'start')
      + line(385,335,416,335,clock,5) + text(427,342,'Clock',21,ink,'start');
const csv = [Object.keys(runs[0].metrics), ...runs.map(d => Object.values(d.metrics))]
  .map(row => row.join(',')).join('\n') + '\n';
fs.writeFileSync(resolve(output, 'img/posts/chip-routing/15.svg'), svg(358,body).replaceAll('><','>\n<')+'\n');
fs.writeFileSync(resolve(output, 'code/chip-routing/measured.csv'), csv);
console.log(csv);
