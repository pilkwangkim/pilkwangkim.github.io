// Repair puzzles. All coordinates and labels use one-based indices.
(() => {
  'use strict';

  // Each list of strings is one bank; X is a stuck cell. A common column
  // index in the last puzzle programs TWO spare columns, one in each bank.
  const boards = [
    { rows: 1, cols: 2, maps: [['X.X.X', '.X...', '.X.X.', '...X.']] },
    { rows: 3, cols: 1, maps: [['.XX.', '.X.X', '.X.X', '..X.']] },
    { rows: 3, cols: 4, price: [3, 2], maps: [['XX..', '.XX.', '..XX']] },
    { rows: 0, cols: 1, ecc: true, maps: [['X.......', 'X.......', 'X.......', '.X..X...', '..X.X...']] },
    { rows: 1, cols: 1, maps: [['.X...', '...X.', '.....'], ['...X.', '.....', '....X']] }
  ];

  const seq = n => Array.from({length:n}, (_, i) => i + 1);
  const columns = b => seq(b.maps[0][0].length).map(i => 'C' + i);
  const bankName = i => 'AB'[i];
  const rowKey = (b, i, j) => (b.maps.length > 1 ? bankName(i) : 'R') + j;
  const rows = (b, i) => seq(b.maps[i].length).map(j => rowKey(b, i, j));
  const used = (lines, picks) => lines.filter(key => picks.includes(key)).length;

  function assess(b, picks) {
    const counts = {};
    let left = 0;
    b.maps.forEach((bank, i) => bank.forEach((line, j) => {
      const r = rowKey(b, i, j + 1);
      const n = picks.includes(r) ? 0 : [...line].filter((v, k) =>
        v === 'X' && !picks.includes('C' + (k + 1))).length;
      counts[r] = n;
      left += n;
    }));
    const nc = used(columns(b), picks);
    const cost = b.price ? (picks.length - nc) * b.price[0] + nc * b.price[1] : 0;
    const legal = nc <= b.cols && b.maps.every((_, i) => used(rows(b, i), picks) <= b.rows);
    const full = legal && Math.max(...Object.values(counts)) <= (b.ecc ? 1 : 0);
    return { counts, left, cost, legal, full };
  }

  // Enumerate the small boards once. A hint can then distinguish a dead
  // end from a partial solution without treating click order as a rule.
  function goals(b) {
    const lines = [...columns(b), ...b.maps.flatMap((_, i) => rows(b, i))];
    const plans = [];
    let min = Infinity;
    function visit(start, picks) {
      const result = assess(b, picks);
      if (!result.legal || result.cost > min) return;
      if (result.full) {
        if (result.cost < min) plans.length = 0;
        min = result.cost;
        plans.push(picks);
        if (b.price) return;
      }
      for (let k = start; k < lines.length; k++) visit(k + 1, [...picks, lines[k]]);
    }
    visit(0, []);
    return { plans, min };
  }

  const en = {
    nav: 'Select a puzzle', done: 'Solved', step: 'Puzzle', next: 'Next', undo: 'Undo', reset: 'Reset',
    hint: 'Hint', more: 'Next hint', again: 'Hide hint', finish: 'All five solved',
    row: 'Rows', col: 'Columns', pair: 'Column pair', left: 'Left', bank: 'Bank',
    replace: 'Replace', common: 'in both banks',
    covered: 'Bypassed', residual: 'Faults left',
    over: 'Words with 2+ faults', passed: 'Repaired, but not at minimum cost.',
    release: key => 'Try releasing ' + key + '.',
    needCols: (keys,n) => 'No rows left to spare here. Columns still needed: ' + keys + '. Column spares left: ' + n + '. Enough?',
    needRows: (keys,n) => 'No column spare left. Rows with crosses: ' + keys + '. Available row spares: ' + n + '. Enough?',
    forceRows: (keys,n) => 'Look at ' + keys + '. How many different columns would each row need if kept? Compare with the remaining column budget of ' + n + '.',
    forceWhy: (key,n,k) => key+' still has '+n+' faults. With only '+k+' column '+(k===1?'spare':'spares')+', you must replace that row.',
    byRow: keys => 'Every row with a cross needs its own spare now. Replace ' + keys + '.',
    byCol: keys => 'Without another row spare, you must replace ' + keys + '.',
    tooFew: (n,k) => 'You would need ' + n + ' replacements but have only ' + k + ' left.',
    local: bank => 'Bank ' + bank + ': ',
    needWords: keys => 'Words still containing two faults: ' + keys + '. Which single column could help both R4 and R5?',
    current: 'Current', best: 'Best so far', noBest: 'The best cost counts only complete repairs.',
    record: 'Reset clears your choices but keeps your best cost.',
    costHint: (cost,full) => (full ? 'Your repair costs ' + cost + ' points.' : 'You have spent ' + cost + ' points and still have crosses left.') + ' What would all four columns cost?',
    costWhy: (cost,full) => 'All four columns cost 4 × 2 = 8 points.' + (full ? ' That saves ' + (cost-8) + (cost===9?' point.':' points.') : ' Can you do without the row spares?'),
    follow: 'What if one more bit can flip? Keep the same repair and change only the requirement. The original puzzle is still solved.',
    schematic: key => 'One register drives two local selectors. ' + (key ? 'Each bank replaces ' + key + ' with its own spare.' : 'Neither bank uses a spare column yet.'),
    questions: [
      {
        title: 'A row you cannot keep',
        rule: 'Bypass every fault. You have one row spare and two column spares.',
        retry: 'The original R1 needs a row spare. Save both column spares for the other rows.',
        proof: 'R1 needs all three columns if kept. Replacing it leaves only C2 and C4. Each of those columns bypasses two faults.'
      },
      {
        title: 'The greedy trap',
        rule: 'Bypass every fault with three rows and one column. Would you spend the only column spare on the busiest column?',
        retry: 'On the original board only R4 can be covered by one column alone. Keep its column available.',
        proof: 'C2 covers three cells but leaves four rows to replace. Only C3 clears a whole row, R4, leaving exactly three rows.'
      },
      {
        title: 'The cheapest repair',
        rule: 'Bypass every fault for the fewest points. A row costs 3, a column 2. These are puzzle prices, not measured areas.',
        ask: 'Price all three rows, then all four columns. Is the plan with fewer lines cheaper?',
        clue: 'Try keeping one row: you still need two columns. Keeping two rows needs at least three columns. Compare those mixed plans with using columns alone.',
        proof: 'Four columns cost 8 points. Three rows cost 9. One replacement row still leaves at least three columns to replace (3 + 6 = 9). Two replacement rows leave two columns (6 + 4 = 10).'
      },
      {
        title: 'When a fault can stay',
        rule: 'Each row is one SECDED word, including its check bits. Replace one column to leave at most one fault per word. A dashed box marks a single fault that ECC can handle. Assume no additional errors.',
        ask: 'Which words could already be recovered without a spare? Which two actually need help?',
        clue: 'R1, R2 and R3 need no spare. Look for a column with a fault in both R4 and R5.',
        proof: 'C5 bypasses just two faults. The five remaining faults are in five different words. Each is correctable, but there is no guarantee against another error in that word.'
      },
      {
        title: 'Two banks, one setting',
        rule: 'Each bank has one spare row and one spare column. A shared register sets the same column number in both banks. Pick rows separately: A1 is the first row of bank A. No ECC.',
        ask: 'One row spare per bank. Which column numbers could help A? Which could help B?',
        clue: 'A needs C2 or C4. B needs C4 or C5. Which number occurs in both lists?',
        retry: 'On the original board, A needs C2 or C4 and B needs C4 or C5. Choose their common column before picking the rows.',
        proof: 'C4 is the only common choice. It bypasses one fault in each bank. A still needs its first row and B its third. Two physical columns use one setting.'
      }
    ]
  };

  const ko = {
    nav: '문제 선택', done: '해결', step: '문제', next: '다음 문제', undo: '한 수 취소', reset: '다시 풀기',
    hint: '힌트', more: '다음 힌트', again: '힌트 닫기', finish: '다섯 문제를 모두 풀었습니다',
    row: 'Row', col: 'Column', pair: 'Column 쌍', left: '잔여', bank: 'Bank',
    replace: '교체할 줄', common: '(두 bank 공통)',
    covered: '교체 완료', residual: '남은 불량',
    over: '불량이 2곳 이상인 word', passed: '불량을 모두 피했습니다. 비용을 더 줄여 보세요.',
    release: key => key+' 선택을 취소해 보세요.',
    needCols: (keys,n) => 'Spare row를 다 썼습니다. '+keys+'에 ×가 남았는데, spare column '+n+'개로 충분할까요?',
    needRows: (keys,n) => 'Spare column을 다 썼습니다. '+keys+'에 ×가 남았는데, spare row '+n+'개로 충분할까요?',
    forceRows: (keys,n) => keys+'에서 ×를 세어 보세요. 각 row를 그대로 쓰려면 column을 몇 개씩 바꿔야 할까요? 남은 spare column은 '+n+'개입니다.',
    forceWhy: (key,n,k) => key+'에 불량이 '+n+'곳 남았습니다. Spare column이 '+k+'개뿐이라 이 row는 꼭 교체해야 합니다.',
    byRow: keys => 'Spare column이 없으니 ×가 남은 row를 전부 바꿔야 합니다. 교체할 row는 '+keys+'입니다.',
    byCol: keys => 'Spare row가 없으니 ×가 남은 column을 전부 바꿔야 합니다. 교체할 column은 '+keys+'입니다.',
    tooFew: (n,k) => n+'개가 필요한데 '+k+'개밖에 남지 않았습니다.',
    local: bank => 'Bank '+bank+': ',
    needWords: keys => keys+'에는 아직 불량이 두 곳씩 있습니다. 처음부터 다시 고른다면 어느 column을 바꿔야 R4와 R5에서 한 곳씩 피할 수 있을까요?',
    current: '현재 비용', best: '최저 비용', noBest: '불량을 모두 피한 경우에만 최저 비용을 기록합니다.',
    record: '다시 풀어도 최저 비용은 남습니다.',
    costHint: (cost,full) => (full ? '이번에 쓴 비용은 '+cost+'점입니다.' : '지금까지 '+cost+'점을 썼는데 아직 ×가 남았습니다.')+' Column 네 개만 바꾸는 데는 몇 점이 필요할까요?',
    costWhy: (cost,full) => 'Column 네 개를 모두 바꾸면 4 × 2 = 8점입니다.' + (full ? ' 지금보다 '+(cost-8)+'점을 아낄 수 있습니다.' : ' Row는 하나도 바꾸지 않고 수리할 수 있을까요?'),
    follow: '원래 문제는 풀었습니다. 교체한 줄은 그대로 두고 추가 오류 조건만 바꿔 보세요.',
    schematic: key => '두 bank의 column selector가 같은 register에서 교체할 column 번호를 읽습니다. ' + (key ? '두 bank 모두 '+key+' 대신 각 bank의 spare column을 씁니다.' : '아직 어느 쪽도 spare column을 쓰지 않습니다.'),
    questions: [
      {
        title: '꼭 바꿔야 하는 줄',
        rule: 'Spare row 하나와 spare column 두 개로 불량을 모두 피하세요.',
        retry: 'R1을 그대로 쓰면 spare column이 모자랍니다. R1을 교체한 다음 남은 ×가 어느 column에 있는지 보세요.',
        proof: 'R1을 그대로 쓰려면 column 세 개를 바꿔야 합니다. R1을 교체하면 C2와 C4에만 불량이 두 곳씩 남으니 spare column 두 개면 충분합니다.'
      },
      {
        title: '불량이 가장 많은 줄부터 바꾸면?',
        rule: 'Spare row 세 개와 spare column 하나로 불량을 모두 피하세요. 불량이 가장 많은 column부터 바꾸면 될까요?',
        retry: '처음부터 불량이 한 곳뿐인 row는 R4입니다. R4를 그대로 쓰려면 어느 column을 교체해야 할까요?',
        proof: 'C2를 바꾸면 불량 세 곳을 피하지만 네 row에 모두 불량이 남습니다. C3를 바꾸면 R4를 그대로 쓸 수 있어 spare row 세 개면 충분합니다.'
      },
      {
        title: '가장 저렴한 수리 방법',
        rule: 'Row 하나에 3점, column 하나에 2점입니다. 가장 적은 비용으로 불량을 모두 피하세요. 이 점수는 실제 면적과 무관합니다.',
        ask: 'Row 세 개를 바꿀 때와 column 네 개를 바꿀 때의 비용을 비교해 보세요. 적게 바꾸는 쪽이 더 쌀까요?',
        clue: 'Row 하나를 그대로 쓰려면 column 두 개를, 두 row를 그대로 쓰려면 적어도 세 개를 바꿔야 합니다. Column만 바꿀 때와 비용을 비교해 보세요.',
        proof: 'Column 네 개를 바꾸면 8점, row 세 개를 바꾸면 9점입니다. Row 하나를 교체해도 column이 최소 세 개 더 필요하니 비용은 3 + 6 = 9점 이상입니다. Row 두 개와 column 두 개를 쓰면 6 + 4 = 10점입니다.'
      },
      {
        title: '불량을 남겨도 되는 경우',
        rule: '한 row에 check bit를 포함한 SECDED codeword 하나를 저장합니다. 추가 오류는 없습니다. Column 하나만 바꿔서 어느 row에도 불량이 두 곳 이상 남지 않게 해 보세요. 점선은 값을 잘못 읽어도 ECC로 고칠 수 있는 자리입니다.',
        ask: 'Spare를 쓰지 않아도 ECC로 복구할 수 있는 row는 어디인가요? 반대로 ECC만으로는 부족한 두 row를 찾아보세요.',
        clue: 'R1, R2, R3은 그대로 써도 됩니다. R4와 R5에서 모두 ×가 보이는 column을 찾아보세요.',
        proof: 'C5를 교체하면 불량 두 곳을 피합니다. 나머지 다섯 곳은 서로 다른 word에 하나씩 있어서 값을 잘못 읽어도 ECC로 고칠 수 있습니다. 같은 word에서 다른 bit까지 틀리면 복구를 보장할 수 없습니다.'
      },
      {
        title: '두 bank에서 같은 번호의 column을 바꾼다면?',
        rule: 'Bank마다 spare row와 spare column이 하나씩 있습니다. 두 bank가 register 하나를 공유하므로 같은 번호의 column을 바꿔야 합니다. Row는 따로 고릅니다. A1은 bank A의 첫 번째 row입니다. ECC는 쓰지 않습니다.',
        ask: 'Bank마다 row를 하나씩만 바꿀 수 있습니다. A에서는 어느 column을 골라야 할까요? B에서는요?',
        clue: 'A에서는 C2나 C4를, B에서는 C4나 C5를 바꿔야 합니다. 어느 번호가 양쪽에 다 있나요?',
        retry: '처음 배치로 돌아가면 A에서는 C2나 C4를, B에서는 C4나 C5를 바꿔야 합니다. 두 bank에 공통인 번호부터 찾고 row를 골라 보세요.',
        proof: '두 bank에 공통인 번호는 C4뿐입니다. C4를 바꾼 뒤에는 A의 첫 번째 row와 B의 세 번째 row만 교체하면 됩니다. 번호는 하나만 지정했지만 spare column은 두 개를 썼습니다.'
      }
    ]
  };

  // Derive both hints from the current residual map, not the starting board.
  // The first question asks for a count. The next explains its consequence.
  function hints(l, index, game) {
    const task = l.questions[index], b = boards[index], { picks, plans } = game;
    const { counts, cost, full } = assess(b,picks);
    const wrong = picks.find(k=>plans.every(plan=>!plan.includes(k)));
    const nc = b.cols - used(columns(b),picks);
    const banks = b.maps.map((bank,i) => {
      const keys = rows(b,i);
      return {
        prefix: b.maps.length>1 ? l.local(bankName(i)) : '',
        nr: b.rows-used(keys,picks),
        pending: keys.filter(k=>counts[k]),
        forced: keys.filter(k=>counts[k]>nc),
        columns: columns(b).filter((c,k)=>!picks.includes(c) &&
          bank.some((line,j)=>line[k]==='X' && !picks.includes(keys[j])))
      };
    });
    let ask = task.ask, clue = task.clue;
    if (b.price && picks.length) {
      ask = l.costHint(cost,full);
      if (wrong) clue = l.costWhy(cost,full);
    } else if (b.ecc && picks.length) {
      ask = l.needWords(Object.keys(counts).filter(k=>counts[k]>1).join(', '));
    } else if (!b.ecc && !b.price) {
      // A row spare never crosses the bank boundary. A column number does.
      const bank = banks.find(a=>a.forced.length>a.nr) ||
        banks.find(a=>!a.nr && a.pending.length) || banks.find(a=>a.pending.length);
      const { prefix, nr, pending, forced, columns: cols } = bank;
      if (!nc) {
        ask = prefix + l.needRows(pending.join(', '),nr);
        clue = prefix + (pending.length>nr ? l.tooFew(pending.length,nr) : l.byRow(pending.join(', ')));
      } else if (!nr) {
        ask = prefix + l.needCols(cols.join(', '),nc);
        clue = prefix + (cols.length>nc ? l.tooFew(cols.length,nc) : l.byCol(cols.join(', ')));
      } else if (forced.length) {
        ask = l.forceRows(forced.join(', '),nc);
        clue = forced.length>nr ? l.tooFew(forced.length,nr) : l.forceWhy(forced[0],counts[forced[0]],nc);
      }
    }
    if (wrong) {
      const reason = task.retry || clue;
      clue = l.release(wrong) + ' ' + reason;
    }
    return [ask,clue];
  }

  function costBars(l,b,game,current) {
    const max = b.price[0]*b.rows + b.price[1]*b.cols;
    const line = (label,entry) => {
      const tags = entry ? '<span class="pz-units">'+entry.nr+'R + '+entry.nc+'C</span>' : '';
      const bars = entry ? [entry.nr,entry.nc].map((n,i)=>
        '<i style="width:'+100*n*b.price[i]/max+'%"></i>').join('') : '';
      return '<div><span>'+label+'</span><span>'+tags+'</span><span class="pz-track">'+bars+
        '</span><b>'+(entry ? entry.cost : '-')+'</b></div>';
    };
    return '<div class="pz-prices">'+line(l.current,current)+line(l.best,game.best)+
      '<small>'+(game.best == null ? l.noBest : l.record)+'</small></div>';
  }

  // This is the control plane only. Each selector steers a local spare
  // to one of five logical lanes; no read/write data crosses the banks.
  function wiring(l,cols,selected) {
    const active = selected ? 'var(--mr-orange)' : 'var(--mr-muted)';
    const branches = ['A','B'].map((name,i)=>{
      const taps = cols.map((key,j)=>{
        const x = 17+30*j;
        return '<g transform="translate('+x+' 0)"'+(key===selected?' class="pz-on"':'')+'>'+
          '<path d="M0 97v10"/><rect x="-14" y="107" width="28" height="23" rx="2"/>'+
          '<text y="123">'+key+'</text></g>';
      }).join('');
      return '<g transform="translate('+(2+i*162)+' 0)">'+
        '<rect x="2" y="55" width="150" height="42" rx="4"/>'+
        '<text x="77" y="71">Bank '+name+' selector</text>'+
        '<text x="77" y="88" fill="'+active+'">Spare '+name+': '+(selected || 'off')+'</text>'+
        taps+'</g>';
    }).join('');
    return '<svg class="pz-schematic" role="img" aria-label="'+l.schematic(selected)+'" viewBox="0 0 320 134">'+
      '<rect x="75" y="2" width="170" height="26" rx="4"/>'+
      '<text x="160" y="20">Column register: '+(selected || 'off')+'</text>'+
      '<path d="M160 28v12M79 55V40H241V55" style="stroke:'+active+'"/>'+
      '<circle cx="160" cy="40" r="3" fill="'+active+'"/>'+branches+'</svg>';
  }

  function mount(root) {
    const l = root.lang === 'ko' ? ko : en;
    const games = boards.map(b => ({ ...goals(b), picks: [], history: [], hint: 0, best: null, extra: false }));
    let current = 0;
    const won = g => g.plans.some(plan =>
      g.picks.length === plan.length && g.picks.every(key => plan.includes(key)));
    const button = (action, text, attrs = '') =>
      '<button type="button" data-pick="' + action + '" ' + attrs + '>' + text + '</button>';
    const disabled = value => value ? 'disabled' : '';

    function draw(focus) {
      const b = boards[current], game = games[current], task = l.questions[current];
      const { picks, history, hint } = game;
      const { counts, left, cost, full } = assess(b, picks);
      const complete = won(game), solved = games.filter(won).length;
      const multi = b.maps.length > 1;
      const cols = columns(b);
      const nc = used(cols, picks);
      const nr = b.maps.map((_, i) => used(rows(b, i), picks));
      const price = { cost, nr:nr[0], nc };
      if (b.price && full && (!game.best || cost<game.best.cost)) game.best = price;
      const active = k => picks.includes(k);
      const nav = games.map((g,i) => {
        const ok = won(g);
        return button('level' + i, (i + 1) + (ok ? ' ✓' : ''),
          'aria-label="' + l.step + ' ' + (i + 1) + (ok ? ', ' + l.done : '') + '"' +
          (i === current ? ' aria-current="step"' : '') + (ok ? ' class="pz-won"' : ''));
      }).join('');
      const axis = (key, isRow, limited) => {
        const caption = l.replace + ' ' + key + (!isRow && multi ? ' ' + l.common : '');
        return button(key, key, 'class="pz-axis ' + (isRow ? 'pz-r' : 'pz-c') +
          '" aria-label="' + caption + '" aria-pressed="' + active(key) + '" ' + disabled(!active(key) && limited));
      };
      const head = '<span></span>' + cols.map(c=>axis(c,false,nc===b.cols)).join('') +
        '<span class="pz-left">'+l.left+'</span>';
      const body = b.maps.map((bank, i) => {
        const band = multi ? '<div class="pz-bank">' + l.bank + ' ' + bankName(i) +
          '<span>' + l.row + ' ' + nr[i] + ' / ' + b.rows + '</span></div>' : '';
        return band + bank.map((line,j) => {
          const r = rowKey(b, i, j+1), n = counts[r];
          const cells = cols.map((c,k) => {
            const fault = line[k] === 'X', bypass = active(c) || active(r);
            const tag = fault ? (bypass ? '✓' : '×') : '';
            const style = (active(r) ? ' pz-row' : '') + (active(c) ? ' pz-col' : '') +
              (fault ? bypass ? ' pz-safe' : b.ecc && n===1 ? ' pz-single' : ' pz-fault' : '');
            const alt = r + ' ' + c + (fault ? (bypass ? ': ' + l.covered : ': ' + l.residual) : '');
            return '<span class="pz-cell' + style + '" role="img" aria-label="' + alt + '">' + tag + '</span>';
          }).join('');
          const state = n===0 ? 'pz-clear' : b.ecc && n===1 ? 'pz-single' : 'pz-fault';
          const rowHead = b.rows ? axis(r,true,nr[i]===b.rows) : '<span class="pz-left">'+r+'</span>';
          return rowHead + cells + '<span class="pz-number ' + state + '">' + n + '</span>';
        }).join('');
      }).join('');
      const meter = (key, value) => '<span>' + key + '<b>' + value + '</b></span>';
      const meters = (!multi && b.rows ? meter(l.row,nr[0]+' / '+b.rows) : '') +
        meter(multi ? l.pair : l.col,nc+' / '+b.cols) + meter(l.residual,left) +
        (b.ecc ? meter(l.over,Object.values(counts).filter(n=>n>1).length) : '');
      const controls = button('undo',l.undo,disabled(!history.length)) +
        button('reset',l.reset,disabled(!history.length && !hint)) +
        button('hint', [l.hint,l.more,l.again][hint],disabled(complete));
      const next = games.findIndex((g,i)=>i>current && !won(g));
      const nextIndex = next<0 ? games.findIndex(g=>!won(g)) : next;
      let feedback = '';
      if (complete) {
        feedback = '<b>' + (solved === games.length ? l.finish : l.done) + '.</b> ' + task.proof;
      } else {
        if (full && b.price) feedback = '<b>' + l.passed + '</b> ';
        if (hint) feedback += hints(l,current,game)[hint-1];
      }
      const guard = b.ecc && complete ?
        '<div class="pz-follow">'+l.follow+'</div>' + window.MRGuard.html(root.lang,Object.values(counts),game.extra) : '';
      const advance = complete && nextIndex>=0 ? button('go'+nextIndex,l.next+' →','class="pz-next"') : '';
      root.innerHTML =
        '<div class="mr-head"><span><b>Lab 10</b>'+task.title+'</span>' +
        '<small>'+l.done+' '+solved+' / '+games.length+'</small></div>' +
        '<div class="pz-nav" role="group" aria-label="'+l.nav+'">'+nav+'</div>' +
        '<div class="pz-rule">'+ task.rule+'</div>' +
        '<div class="pz-stats">'+meters+'</div>' +
        (multi ? wiring(l,cols,cols.find(active)) : '') +
        '<div class="pz-board" style="--cols:'+cols.length+'">'+head+body+'</div>' +
        (b.price ? costBars(l,b,game,price) : '') +
        '<div class="pz-buttons">'+controls+'</div>' +
        '<div class="pz-note'+(complete?' pz-success':'')+'" role="status">'+feedback+'</div>' + guard + advance;
      root.dataset.state = complete ? 'won' : full ? 'covered' : 'open';
      root.dataset.level = current+1;
      if (focus) {
        const target = root.querySelector('[data-pick="'+focus+'"]:enabled') ||
          root.querySelector('[aria-current="step"]');
        target.focus({preventScroll:true});
      }
    }

    root.addEventListener('click', event => {
      const guard = event.target.closest('button[data-guard]');
      if (guard) {
        games[current].extra = guard.dataset.guard === '1';
        draw();
        root.querySelector('[data-guard="'+guard.dataset.guard+'"]').focus({preventScroll:true});
        return;
      }
      const btn = event.target.closest('button[data-pick]');
      if (!btn || btn.disabled) return;
      const key = btn.dataset.pick, g = games[current];
      let focus = document.activeElement === btn ? key : null;
      if (key.startsWith('level') || key.startsWith('go')) {
        current = Number(key.slice(-1));
        if (focus) focus = 'level'+current;
      } else if (key === 'hint') {
        g.hint = (g.hint + 1) % 3;
      } else {
        g.hint = 0;
        g.extra = false;
        if (key === 'undo') g.picks = g.history.pop();
        else if (key === 'reset') { g.picks = []; g.history = []; }
        else {
          g.history.push(g.picks);
          g.picks = g.picks.includes(key) ? g.picks.filter(k=>k!==key) : [...g.picks,key];
        }
      }
      draw(focus);
      if (key.startsWith('go')) root.scrollIntoView({block:'start',behavior:'instant'});
    });
    draw();
  }
  if (typeof document !== 'undefined') document.querySelectorAll('[data-repair-puzzle]').forEach(mount);
  else if (typeof module !== 'undefined') module.exports = { boards, assess, goals, hints, en, ko };
})();
