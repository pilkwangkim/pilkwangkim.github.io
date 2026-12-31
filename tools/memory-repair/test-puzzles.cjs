// Run with: node tools/memory-repair/test-puzzles.cjs
const assert = require('node:assert/strict');
const { boards, assess, goals, hints, en, ko } = require('../../assets/js/memory-repair-puzzle.js');

// Independent reference: try every set of buttons. Each pair of digits
// denotes one bad cell, first in bank A, then (only on board five) in B.
const cases = [
  { sizes:[4], width:5, limits:[1,2], faults:[[11,13,15,22,32,34,44]], win:'C2 C4 R1' },
  { sizes:[4], width:4, limits:[3,1], faults:[[12,13,22,24,32,34,43]], win:'C3 R1 R2 R3' },
  { sizes:[3], width:4, limits:[3,4], faults:[[11,12,22,23,33,34]], win:'C1 C2 C3 C4' },
  { sizes:[5], width:8, limits:[0,1], faults:[[11,21,31,42,45,53,55]], win:'C5' },
  { sizes:[3,3], width:5, limits:[1,1], faults:[[12,24],[14,35]], win:'A1 B3 C4' }
];

let checked = 0;
assert.equal(boards.length, cases.length);
cases.forEach(({ sizes, width, limits, faults, win }, level) => {
  const board = boards[level];
  const { plans } = goals(board);
  const keys = (n, prefix) => Array.from({length:n}, (_,i)=>prefix+(i+1));
  const rows = sizes.map((n,i)=>keys(n, sizes.length===1 ? 'R' : 'AB'[i]));
  const cols = keys(width,'C');
  const buttons = [...rows.flat(), ...cols];
  const valid = [];
  for (let mask=0; mask < 2**buttons.length; mask++) {
    const picks = buttons.filter((_,i)=>mask & (1<<i));
    const chosen = key=>picks.includes(key);
    const nc = cols.filter(chosen).length;
    const legal = rows.every(bank=>bank.filter(chosen).length<=limits[0]) && nc<=limits[1];
    const actual = assess(board,picks);
    assert.equal(actual.legal,legal);
    if (!legal) continue;
    checked++;
    const counts = Object.fromEntries(rows.flat().map(k=>[k,0]));
    faults.forEach((bank,i)=>bank.forEach(rc=>{
      const r = rows[i][Math.floor(rc/10)-1];
      if (!chosen(r) && !chosen('C'+rc%10)) counts[r]++;
    }));
    const cost = level===2 ? 3*(picks.length-nc)+2*nc : 0;
    const left = Object.values(counts).reduce((n,k)=>n+k,0);
    const full = Object.values(counts).every(n=>n<=(level===3 ? 1 : 0));
    assert.deepEqual(actual,{ counts, left, cost, legal, full });
    if (full) valid.push({picks,cost});
    const wrong = picks.filter(k=>!win.split(' ').includes(k));
    if (full && !wrong.length) continue;
    for (const lang of [en,ko]) {
      const [ask, why] = hints(lang,level,{picks,plans});
      for (const hint of [ask,why]) {
        assert.ok(hint && !/undefined|NaN|null/.test(hint), [level, picks, hint]);
      }
      if (wrong.length) assert.ok(wrong.some(k=>why.includes(k)), why);
      if (level===1 && picks.join()==='R3') {
        assert.ok(ask.includes('R1') && ask.includes('R2') && !ask.includes('R3'));
        assert.ok(why.includes('R1') && !why.includes('R3'));
      }
      if (level===2 && full) {
        assert.ok(ask.includes(String(cost)));
        assert.ok(why.includes('4 × 2 = 8'));
      }
      if (level===4 && picks.join()==='C2') assert.ok(ask.includes('B1, B3'));
    }
  }
  const best = Math.min(...valid.map(v=>v.cost));
  const winners = valid.filter(v=>v.cost===best).map(v=>v.picks.sort().join(' '));
  assert.deepEqual(winners,[win]);
  assert.deepEqual(goals(board).plans.map(p=>p.sort().join(' ')), winners);
  if (level===2) {
    assert.equal(valid.length,34);
    const minima = [0,1,2,3].map(n=>Math.min(...valid.filter(v=>
      v.picks.filter(key=>key.startsWith('R')).length===n).map(v=>v.cost)));
    assert.deepEqual(minima,[8,9,10,9]);
  }
});
assert.equal(checked,388);
console.log('5 puzzles, 388 legal selections, all outcomes verified.');
