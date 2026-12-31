/* Memory repair, labs 05-09. All bit positions in the diagrams start at one. */
(() => {
  'use strict';

  const seq = n => Array.from({ length: n }, (_, i) => i);
  const en = {
    reset: 'Reset',
    t5: 'Can the decoder return the original message?',
    t6: 'Which codewords did the event hit?',
    t7: 'How much yield does a spare buy?',
    t8: 'Can both banks use the same spares?',
    t9: 'How much does sharing two row spares help?',
    data: 'Message', bit: 'Toggle message bit', write: 'Write', read: 'Read', output: 'Output',
    row: 'Row selection', rows: ['R2', 'Second spare row'],
    upset: 'Extra upset', upsets: ['None', 'Flip bit 3'],
    decoding: 'Read path', paths: ['Bypass decoder', 'SECDED'],
    note: 'R1 and C1 stay replaced. Bypassing R2 requires a second spare row. Each change rewrites all eight bits.',
    rawLabel: 'Raw', checkedLabel: 'ECC',
    stuck: 'R2C5 stuck at 1', bypassed: 'R2 bypassed', shift: 'Bit 3 flipped',
    raw: 'The reader takes the four data bits directly. It checks no parity bits.',
    same: 'No bit differs from what was written.',
    hidden: 'Bit 5 was already 1. The faulty cell produces no error on this read.',
    corrected: pos => 'The decoder flips bit ' + pos + ' in the output only. It does not write back.',
    double: 'SECDED detects two errors. This lab withholds the message.',
    syndrome: 'Syndrome', overall: 'Overall parity', even: 'Even', odd: 'Odd',
    all: 'All', count: 'Count the 1s: ✓ even, × odd. Add only the P numbers marked ×.',
    total: n => 'Total 1s: ' + n,
    group: (name, positions, count, parity) =>
      name + ', positions ' + positions + ', ' + count + ' bits set to 1, ' + parity,
    pass: 'Matches input', wrong: 'Wrong message', withheld: 'No output',
    mapping: 'Physical order', layouts: ['One word per row', 'Alternate A and B'],
    shape: 'Cells flipped', shapes: ['Horizontal pair', 'Vertical pair', '2 × 2 block', 'Horizontal triple'],
    start: 'Start column', physical: 'Physical cells', logical: 'Bits in each codeword',
    hit: 'Flipped', clean: 'No errors', single: '1 error, corrected',
    pair: '2 errors, detected only', outside: '3 errors, no guarantee',
    split: 'One error in each word. Both decoders can correct their bit.',
    together: 'Both errors land in one word. Its decoder can detect the pair but cannot correct it.',
    square: 'In both layouts this block flips two bits in each codeword.',
    many: 'Three bits in one word can fool the decoder into making a wrong correction.',
    mixed: 'Only the word with one error can be corrected. The other has two errors.',
    density: 'Bit failure probability p', budget: 'Highlight',
    budgets: ['No spares', '1 row', '2 rows', '1 row + 1 column'],
    yield: 'Array yield (%)', extra: 'Extra cells', gain: '1R + 1C minus 2R (percentage points)',
    difference: '1R + 1C − 2R', cost: 'Cell increase', axis: 'p (ppm)', pp: 'pp',
    plotNote: 'The 2R and 1R + 1C curves nearly coincide. The lower plot shows their difference on its own scale.',
    pattern: 'Four failing cells', patterns: ['Two rows in A', 'One row per bank', 'One row in A', 'One column in A', 'Four separate rows'],
    pool: 'Two spare rows', pools: ['One per bank', 'Shared pool'],
    after: 'Still failing', bank: 'Bank', idle: 'Unused',
    cells: n => n === 1 ? '1 cell' : n + ' cells',
    fit: 'Every faulty row has a replacement.',
    local: 'Bank B has a free spare, but it can replace only a row in B.',
    short: 'Four different rows need replacements. Even a shared pair can cover only two.',
    share: 'Both spares serve A. That requires hardware that can route either spare to A.',
    bankSizes: 'Two banks of 512 × 1,024 cells each',
    sharedGain: 'Gain from sharing (pp)',
    sharing: 'Yield gain',
    pairNote: 'The stripes show the extra yield when both faulty rows fall in the same bank. The curve plots this gain in percentage points (pp). Values are rounded separately.'
  };
  const ko = {
    reset: '초기화',
    t5: '처음 쓴 값을 복구할 수 있을까?',
    t6: '어느 codeword의 bit가 뒤집혔을까?',
    t7: 'Spare를 추가하면 array yield가 얼마나 오를까?',
    t8: '다른 bank의 spare도 쓸 수 있을까?',
    t9: 'Spare row 두 개를 공유하면 array yield가 얼마나 오를까?',
    data: 'Message', bit: '바꿀 data bit', write: '쓰기', read: '읽기', output: '출력',
    row: '어느 row에 쓸까요?', rows: ['R2', '두 번째 spare row'],
    upset: '추가 오류', upsets: ['없음', '3번 bit 반전'],
    decoding: '읽는 방식', paths: ['Decoder 끄기', 'SECDED'],
    note: 'R1과 C1은 이미 교체했습니다. R2까지 교체하려면 spare row가 하나 더 필요합니다. 설정을 바꿀 때마다 여덟 bit를 새로 씁니다.',
    rawLabel: 'Raw', checkedLabel: 'ECC',
    stuck: 'R2C5는 항상 1', bypassed: 'R2 대신 spare 사용', shift: '3번 bit 반전',
    raw: 'Parity를 검사하지 않고 읽은 data bit 네 개를 그대로 출력합니다.',
    same: '여덟 bit 모두 쓴 대로 읽혔습니다.',
    hidden: '5번 bit에 쓴 값이 마침 1이라서 이번에는 불량이 드러나지 않았습니다.',
    corrected: pos => 'Decoder가 ' + pos + '번 bit를 고쳐서 출력합니다. 고친 값을 cell에 다시 쓰지는 않습니다.',
    double: 'SECDED가 두 bit 오류를 검출했습니다. 이 실습에서는 이때 데이터를 출력하지 않습니다.',
    syndrome: 'Syndrome', overall: '전체 parity', even: '짝수', odd: '홀수',
    all: '전체', count: '각 줄에서 1의 개수가 짝수면 ✓, 홀수면 ×입니다. ×로 표시된 P의 번호만 더하세요.',
    total: n => '전체: 1이 ' + n + '개',
    group: (name, positions, count, parity) =>
      name + ' 검사: ' + positions + '번 중 1이 ' + count + '개, ' + parity,
    pass: '원래 값과 같습니다', wrong: '원래 값과 다릅니다', withheld: '출력 없음',
    mapping: 'Bit 배치', layouts: ['Row별로 A, B 분리', 'A와 B를 번갈아 배치'],
    shape: 'Bit가 뒤집힌 위치', shapes: ['가로로 두 개', '세로로 두 개', '2 × 2 영역', '가로로 세 개'],
    start: '시작 column', physical: '실제 cell 배치', logical: 'Codeword별 bit 순서',
    hit: '뒤집힌 bit', clean: '오류 없음', single: '1개, 복구 가능',
    pair: '2개, 검출만 가능', outside: '3개, 보장 불가',
    split: 'A와 B에서 한 bit씩 뒤집혔습니다. 둘 다 고칠 수 있습니다.',
    together: '같은 codeword에서 두 bit가 뒤집혔습니다. 오류를 검출할 수는 있지만 고칠 수는 없습니다.',
    square: '어느 쪽으로 배치해도 A와 B에서 두 bit씩 뒤집힙니다. 둘 다 복구할 수 없습니다.',
    many: '같은 codeword에서 세 bit가 뒤집히면 decoder가 한 bit만 틀린 줄 알고 엉뚱한 bit를 뒤집을 수 있습니다.',
    mixed: '한 bit만 뒤집힌 쪽은 복구할 수 있지만 두 bit가 뒤집힌 쪽은 오류 검출만 가능합니다.',
    density: 'Bit당 불량 확률 p', budget: '비교할 설계',
    budgets: ['Spare 없음', 'Row 1개', 'Row 2개', 'Row 1개 + column 1개'],
    yield: 'Array yield (%)', extra: '추가 cell 수', gain: '1R + 1C와 2R의 yield 차이 (%p)',
    difference: '1R + 1C − 2R', cost: 'Cell 증가율', axis: 'p (ppm)', pp: '%p',
    plotNote: '위 그래프에서 2R과 1R + 1C의 곡선은 거의 겹칩니다. 아래 그래프는 1R + 1C의 yield에서 2R의 yield를 뺀 값만 확대해 보여 줍니다.',
    pattern: '불량 cell 네 개의 위치', patterns: ['A의 두 row', 'Bank당 한 row씩', 'A의 한 row', 'A의 한 column', '서로 다른 네 row'],
    pool: 'Spare row 두 개', pools: ['Bank마다 한 개씩', '두 bank가 공유'],
    after: '남은 불량', bank: 'Bank', idle: '사용 안 함',
    cells: n => n + '개',
    fit: '불량 cell이 있는 row를 모두 교체했습니다.',
    local: 'Bank B에 spare가 하나 남아도 그걸로는 A의 row를 교체할 수 없습니다.',
    short: '교체할 row는 네 개인데 두 bank의 spare를 다 합쳐도 두 개뿐입니다.',
    share: 'Bank A에서 spare 두 개를 모두 썼습니다. 이렇게 쓰려면 두 spare를 모두 A에 연결할 수 있는 회로가 필요합니다.',
    bankSizes: 'Bank 두 개, 각각 512 × 1,024 cell',
    sharedGain: 'Spare 공유에 따른 yield 차이 (%p)',
    sharing: 'Yield 차이',
    pairNote: '교체할 row 두 개가 같은 bank에 있으면 spare를 공유해야 수리할 수 있습니다. 빗금은 이 경우가 차지하는 비율을, 곡선은 불량 확률에 따른 yield 차이를 보여 줍니다. 각 값은 따로 반올림했습니다.'
  };

  const dataPositions = [3, 5, 6, 7];
  // Use a one-based word so syndrome labels agree with physical column numbers.
  function check(w) {
    let syndrome = 0, parity = 0;
    for (let i = 1; i <= 8; i++) {
      if (w[i]) {
        parity ^= 1;
        if (i < 8) syndrome ^= i;
      }
    }
    return { syndrome, parity };
  }
  function encode(bits) {
    const word = Array(9).fill(0);
    dataPositions.forEach((pos, i) => { word[pos] = bits[i]; });
    const { syndrome } = check(word);
    for (const mask of [1, 2, 4]) word[mask] = Number(Boolean(syndrome & mask));
    word[8] = check(word).parity;
    return word;
  }
  function readWord(bits, repaired, upset, decode) {
    const write = encode(bits);
    const raw = write.slice();
    if (!repaired) raw[5] = 1;
    if (upset) raw[3] ^= 1;
    const { parity, syndrome } = check(raw);
    const out = raw.slice();
    if (decode && parity) out[syndrome || 8] ^= 1;
    const reject = decode && !parity && syndrome !== 0;
    return { write, raw, parity, syndrome, out: reject ? null : out };
  }
  function mapping(layout, shape, first) {
    const width = [2, 1, 2, 3][shape];
    const height = [1, 2, 2, 1][shape];
    const cells = seq(16).map(i => {
      const r = i >> 3, c = i % 8;
      const word = layout ? c % 2 : r;
      const pos = (layout ? 4 * r + (c >> 1) : c) + 1;
      const hit = r < height && c >= first && c < first + width;
      return { word, pos, hit };
    });
    const words = [0, 1].map(w => cells.filter(d => d.word === w));
    return { cells, words, counts: words.map(word => word.filter(d => d.hit).length) };
  }
  // Count fail maps relative to the probability of the empty map.
  function yields(ppm, n = 1024) {
    const p = ppm / 1e6, a = -Math.log1p(-p), t = p / (1 - p);
    const empty = Math.exp(-a * n * n), row = Math.expm1(a * n);
    const choose2 = n * (n - 1) / 2;
    const one = empty * (1 + n * row);
    const two = one + empty * choose2 * row * row;
    const line = 2 * n * (row - n * t);
    const cross = n * n * (1 + t) * Math.expm1(a * (n - 1)) ** 2;
    const duplicates = 2 * (choose2 * t) ** 2;
    return [empty, one, two, empty * (1 + n * n * t + line + cross - duplicates)];
  }
  // P(k faulty rows) in one bank. Count both (2, 0) and (0, 2) exactly once.
  function bankYields(ppm) {
    const rows = 512, logQ = 1024 * Math.log1p(-ppm / 1e6);
    const odds = Math.expm1(-logQ);
    const p0 = Math.exp(rows * logQ);
    const p1 = p0 * rows * odds;
    const p2 = p1 * (rows - 1) * odds / 2;
    const local = (p0 + p1) ** 2, gain = 2 * p2 * p0;
    return { none: p0 ** 2, local, gain, shared: local + gain };
  }
  // R1..R4 in A, then R1..R4 in B. Each pair identifies one failing cell.
  const patterns = [
    [[1, 2], [1, 6], [3, 3], [3, 7]],
    [[1, 2], [1, 6], [7, 3], [7, 7]],
    [[1, 2], [1, 6], [1, 3], [1, 7]],
    [[1, 2], [2, 2], [3, 2], [4, 2]],
    [[1, 2], [3, 6], [6, 3], [8, 7]]
  ];
  function allocate(pattern, share) {
    const faults = patterns[pattern];
    const rows = [...new Set(faults.map(d => d[0]))];
    const used = share ? [rows[0], rows[1]] : [rows.find(r => r <= 4), rows.find(r => r > 4)];
    return { faults, used, misses: faults.filter(([r]) => !used.includes(r)).length };
  }

  function mount(root) {
    const L = root.lang === 'ko' ? ko : en;
    const id = Number(root.dataset.mr);
    root.classList.add('mrp');
    const button = (action, text) => '<button type="button" data-do="' + action + '">' + text + '</button>';
    const select = (key, label, options, initial = 0) => '<label>' + label + '<select data-field="' + key + '">' +
      options.map((text, i) => '<option value="' + i + '"' + (i === initial ? ' selected' : '') + '>' + text + '</option>').join('') + '</select></label>';
    const range = (key, label, min, max, step, value) => '<label>' + label + '<output></output><input type="range" data-field="' + key +
      '" min="' + min + '" max="' + max + '" step="' + step + '" value="' + value + '"></label>';
    const controls = {
      5: '<div class="mrp-message"><span>' + L.data + '</span>' + seq(4).map(i => button(i, '0')).join('') + '</div>' +
         select('repair', L.row, L.rows) + select('upset', L.upset, L.upsets) + select('decoder', L.decoding, L.paths, 1),
      6: select('layout', L.mapping, L.layouts) + select('shape', L.shape, L.shapes) + range('first', L.start, 1, 7, 1, 3),
      7: range('ppm', L.density, 0, 5, 0.05, 1) + select('budget', L.budget, L.budgets, 3),
      8: select('pattern', L.pattern, L.patterns) + select('pool', L.pool, L.pools),
      9: range('ppm', L.density, 0, 5, 0.05, 1)
    };
    root.innerHTML = '<div class="mr-head"><span><b>Lab 0' + id + '</b>' + L['t' + id] + '</span>' + button('reset', L.reset) +
      '</div><div class="mr-controls">' + controls[id] + '</div><div class="mrp-results"></div><div class="mr-info" role="status"></div>';
    const fields = [...root.querySelectorAll('[data-field]')];
    const field = name => fields.find(el => el.dataset.field === name);
    const get = name => Number(field(name).value);
    const result = root.querySelector('.mrp-results');
    const info = root.querySelector('.mr-info');
    const initial = [1, 0, 1, 1];
    let bits = initial.slice();
    const reset = () => {
      fields.forEach(el => {
        if (el.tagName === 'SELECT') el.selectedIndex = [...el.options].findIndex(o => o.defaultSelected);
        else el.value = el.defaultValue;
      });
      bits = initial.slice();
    };
    const stats = entries => '<div class="mr-stats">' + entries.map(([title, value]) => '<span>' + title + '<b>' + value + '</b></span>').join('') + '</div>';
    const strip = (label, items, style = '') => '<div class="mrp-strip ' + style + '"><b>' + label + '</b>' + items.join('') + '</div>';
    const tile = (content, style = '') => '<span class="' + style + '">' + content + '</span>';
    const indices = seq(8).map(i => tile(i + 1));
    const dataColumns = seq(8).map(i => i + 1);
    // The decoder sees the read word alone. Show each check's input in the
    // same columns as the read row. Overall parity is NOT a syndrome weight.
    function parityTrace(raw) {
      const failed = [];
      const groups = [1, 2, 4, 0].map(mask => {
        const columns = dataColumns.filter(j => !mask || (j & mask));
        const count = columns.reduce((n, j) => n + raw[j], 0);
        const odd = count % 2;
        if (odd && mask) failed.push(mask);
        const label = mask ? 'P' + mask : L.all;
        const values = dataColumns.map(j => columns.includes(j) ?
          tile(raw[j], raw[j] ? 'mrp-one' : 'mrp-zero') : tile('', 'mrp-skip'));
        const description = L.group(label, columns.join(', '), count, odd ? L.odd : L.even);
        return '<div role="img" aria-label="' + description + '">' +
          strip(label + (odd ? ' ×' : ' ✓'), values, 'mrp-parity' + (odd ? ' mrp-odd' : '')) + '</div>';
      });
      const sum = failed.reduce((s, mask) => s + mask, 0);
      const total = raw.reduce((s, bit) => s + bit, 0);
      return '<div class="mrp-checks"><div class="mrp-count">' + L.count + '</div>' +
        groups.join('') + '<div class="mrp-sum"><strong>' + L.syndrome + ' = ' +
        (failed.length > 1 ? failed.join(' + ') + ' = ' : '') + sum + '</strong>' +
        '<span>' + L.total(total) + ' (' + (total % 2 ? L.odd : L.even) + ')</span></div></div>';
    }
    function showRead() {
      const repair = get('repair'), upset = get('upset'), decode = get('decoder');
      bits.forEach((bit, i) => {
        const b = root.querySelector('[data-do="' + i + '"]');
        b.textContent = bit;
        b.setAttribute('aria-pressed', String(Boolean(bit)));
        b.setAttribute('aria-label', L.bit + ' ' + (i + 1) + ': ' + bit);
      });
      const { write, raw, parity, syndrome, out } = readWord(bits, repair, upset, decode);
      const row = (label, w, stage) => strip(label, dataColumns.map(j => {
        if (!w) return tile('×', 'mrp-block');
        const diff = w[j] !== write[j];
        const fixed = stage === 'out' && w[j] !== raw[j];
        const marker = stage === 'raw' && j === 5 && !repair ? ' mrp-stuck' : '';
        return tile(w[j], (diff ? 'mrp-bad' : fixed ? 'mrp-fixed' : dataPositions.includes(j) ? 'mrp-data' : '') + marker);
      }));
      const output = out ? dataPositions.map(i => out[i]).join('') : L.withheld;
      const message = out ? (output === bits.join('') ? L.pass : L.wrong) : L.withheld;
      result.innerHTML = '<div class="mrp-note">' + L.note + '</div>' +
        strip('', indices, 'mrp-axis') +
        strip('', ['P1', 'P2', 'D1', 'P4', 'D2', 'D3', 'D4', 'P8'].map((s, i) => tile(s, dataPositions.includes(i + 1) ? 'mrp-data' : '')), 'mrp-role') +
        row(L.write, write, 'write') + row(L.read, raw, 'raw') +
        '<div class="mrp-path ' + (decode ? 'mrp-check' : '') + '">' + (decode ? L.checkedLabel : L.rawLabel) + '</div>' +
        (decode ? parityTrace(raw) : '') +
        row(L.output, out, 'out') +
        '<div class="mrp-key"><span class="' + (repair ? 'mrp-spare' : 'mrp-fault') + '">' + (repair ? L.bypassed : L.stuck) +
        '</span>' + (upset ? '<span class="mrp-flip">' + L.shift + '</span>' : '') + '</div>' +
        stats([[L.syndrome, decode ? syndrome : 'N/A'], [L.overall, decode ? (parity ? L.odd : L.even) : 'N/A'], [L.data, output]]);
      const detail = !decode ? L.raw : !out ? L.double : parity ? L.corrected(syndrome || 8) : !repair ? L.hidden : L.same;
      info.textContent = out ? message + '. ' + detail : detail;
    }
    function showEvent() {
      const shape = get('shape');
      field('first').max = [7, 8, 7, 6][shape];
      field('first').previousElementSibling.textContent = 'C' + get('first');
      const { cells, words, counts } = mapping(get('layout'), shape, get('first') - 1);
      const bit = d => tile((d.word ? 'B' : 'A') + d.pos, (d.word ? 'mrp-b' : 'mrp-data') + (d.hit ? ' mrp-hit' : ''));
      const status = [L.clean, L.single, L.pair, L.outside];
      result.innerHTML = '<div class="mrp-key"><b>' + L.physical + '</b><span class="mrp-flip">' + L.hit + '</span></div>' +
        strip('C', indices, 'mrp-axis') + strip('R1', cells.slice(0, 8).map(bit)) + strip('R2', cells.slice(8).map(bit)) +
        '<div class="mrp-key"><b>' + L.logical + '</b></div>' +
        words.map((word, i) => strip(i ? 'B' : 'A', word.map(bit))).join('') +
        stats([['A', status[counts[0]]], ['B', status[counts[1]]]]);
      info.textContent = shape === 2 ? L.square : shape === 3 ? (counts.includes(3) ? L.many : L.mixed) :
        counts.includes(2) ? L.together : L.split;
    }
    function showYield() {
      const ppm = get('ppm'), which = get('budget');
      field('ppm').previousElementSibling.textContent = ppm.toFixed(2) + ' ppm';
      const values = yields(ppm), extra = [0, 1024, 2048, 2049][which];
      const diff = (values[3] - values[2]) * 100;
      const legend = values.map((v, i) => '<span class="mrp-y' + i + (i === which ? ' mrp-active' : '') +
        '"><i></i>' + ['0', '1R', '2R', '1R + 1C'][i] + '<b>' + (100 * v).toFixed(3) + '%</b></span>').join('');
      result.innerHTML = '<div class="mrp-legend">' + legend + '</div>' + plot(L, ppm, which, result.clientWidth) +
        stats([[L.extra, extra.toLocaleString('en-US')], [L.cost, (100 * extra / 1024 ** 2).toFixed(4) + '%'], [L.difference, diff.toFixed(4) + ' ' + L.pp]]);
      info.textContent = L.plotNote;
    }
    function showBanks() {
      const pool = get('pool'), { faults, used, misses } = allocate(get('pattern'), pool);
      const bank = i => L.bank + ' ' + (i ? 'B' : 'A');
      const group = i => '<div><div class="mrp-key"><b>' + bank(i) + '</b></div>' + strip('C', indices, 'mrp-axis') +
        seq(4).map(k => {
          const r = i * 4 + k + 1, who = used.indexOf(r), spare = who >= 0;
          return strip('R' + (k + 1) + (spare ? ' / S' + (who + 1) : ''), dataColumns.map(c => {
            const fail = faults.some(([row, col]) => row === r && col === c);
            return tile(fail ? (spare ? '✓' : '×') : '', fail ? spare ? 'mrp-covered' : 'mrp-bad' : '');
          }), spare ? 'mrp-used' : '');
        }).join('') + '</div>';
      const assignment = r => r ? bank(r > 4) + ' / R' + ((r - 1) % 4 + 1) : L.idle;
      result.innerHTML = '<div class="mrp-banks">' + group(0) + group(1) + '</div>' +
        '<div class="mrp-pool">' + (pool ? '<span>S1, S2 → A / B</span>' : '<span>S1 → A</span><span>S2 → B</span>') + '</div>' +
        stats([['S1', assignment(used[0])], ['S2', assignment(used[1])], [L.after, L.cells(misses)]]);
      info.textContent = misses ? (get('pattern') === 0 ? L.local : L.short) :
        pool && used[1] <= 4 ? L.share : L.fit;
    }
    function showSharing() {
      const ppm = get('ppm');
      field('ppm').previousElementSibling.textContent = ppm.toFixed(2) + ' ppm';
      const { none, local, gain, shared } = bankYields(ppm);
      const pct = x => (x * 100).toFixed(2) + '%';
      const segment = (cls, x) => '<i class="mrp-' + cls + '" style="width:' + (100 * x) + '%"></i>';
      const bar = (name, yieldValue, segments) =>
        '<div class="mrp-bar-label">' + name + '<b>' + pct(yieldValue) + '</b></div>' +
        '<div class="mrp-bar" aria-hidden="true">' + segments + '</div>';
      const common = segment('common', local);
      result.innerHTML = '<div class="mrp-note">' + L.bankSizes + '</div><div class="mrp-title">' + L.yield + '</div>' +
        bar(L.budgets[0], none, segment('base', none)) +
        bar(L.pools[0], local, common) +
        bar(L.pools[1], shared, common + segment('gain', gain)) +
        '<div class="mrp-scale" aria-hidden="true"><span>0%</span><span>50%</span><span>100%</span></div>' +
        stats([['(2, 0)', pct(gain / 2)], ['(0, 2)', pct(gain / 2)], [L.sharing, (100 * gain).toFixed(2) + (L === ko ? '' : ' ') + L.pp]]) +
        plotGain(L, ppm, gain, result.clientWidth);
      info.textContent = L.pairNote;
    }
    const draw = { 5: showRead, 6: showEvent, 7: showYield, 8: showBanks, 9: showSharing }[id];
    root.addEventListener('input', draw);
    root.addEventListener('click', e => {
      const b = e.target.closest('button[data-do]');
      if (!b) return;
      const act = b.dataset.do;
      if (act === 'reset') reset();
      else bits[Number(act)] ^= 1;
      draw();
    });
    draw();
    if ((id === 7 || id === 9) && window.ResizeObserver) {
      let lastWidth = result.clientWidth;
      new ResizeObserver(() => {
        if (lastWidth === result.clientWidth) return;
        lastWidth = result.clientWidth;
        draw();
      }).observe(result);
    }
  }

  function plotGain(L, ppm, gain, width) {
    const w = Math.max(245, width);
    const x = p => 32 + (w - 45) * p / 5;
    const y = pp => 144 - 7.2 * pp;
    const label = (a, b, text, anchor = 'middle') => '<text x="' + a + '" y="' + b + '" text-anchor="' + anchor + '">' + text + '</text>';
    const curve = seq(101).map(i => (i ? 'L' : 'M') + x(i / 20).toFixed(2) + ',' +
      y(100 * bankYields(i / 20).gain).toFixed(2)).join('');
    return '<svg class="mrp-plot" viewBox="0 0 ' + w + ' 190" role="img" aria-label="' + L.sharedGain + '">' +
      label(0, 17, L.sharedGain, 'start') +
      [0, 5, 10, 15].map(pp => label(21, y(pp) + 4, pp, 'end') +
        '<path class="mrp-guide" d="M' + x(0) + ',' + y(pp) + 'H' + x(5) + '"/>').join('') +
      seq(6).map(i => label(x(i), 164, i)).join('') + label(x(2.5), 185, L.axis) +
      '<path class="mrp-cursor" d="M' + x(ppm) + ',' + y(15) + 'V' + y(0) + '"/>' +
      '<g class="mrp-y3"><path class="mrp-line mrp-active" d="' + curve + '"/>' +
      '<circle cx="' + x(ppm) + '" cy="' + y(100 * gain) + '" r="5"/></g></svg>';
  }

  function plot(L, ppm, which, width) {
    const w = Math.max(245, Math.min(640, width));
    const x = p => 46 + (w - 62) * p / 5;
    const y = v => 194 - 160 * v;
    const zoom = v => 334 - 76 * v / 0.08;
    const label = (a, b, text, anchor = 'start') => '<text x="' + a + '" y="' + b + '" text-anchor="' + anchor + '">' + text + '</text>';
    const line = (a, b, c, d, cls = '') => '<path class="mrp-guide ' + cls + '" d="M' + a + ',' + b + ' L' + c + ',' + d + '"/>';
    const grid = (v, text) => line(x(0), v, x(5), v) + label(40, v + 4, text, 'end');
    const sample = seq(101).map(i => yields(i / 20));
    const current = yields(ppm);
    const track = i => {
      const pos = v => i === 4 ? zoom(100 * (v[3] - v[2])) : y(v[i]);
      const path = sample.map((v, j) => (j ? 'L' : 'M') + x(j / 20).toFixed(2) + ',' + pos(v).toFixed(2)).join('');
      const active = i === which || i === 4;
      return '<g class="mrp-y' + i + '"><path class="mrp-line' + (active ? ' mrp-active' : '') + '" d="' + path + '"/>' +
        (active ? '<circle cx="' + x(ppm) + '" cy="' + pos(current) + '" r="5"/>' : '') + '</g>';
    };
    return '<svg class="mrp-plot" viewBox="0 0 ' + w + ' 378" role="img" aria-label="' + L.yield + ', ' + L.gain + '">' +
      label(0, 17, L.yield) + label(0, 243, L.gain) +
      [0, 25, 50, 75, 100].map(v => grid(y(v / 100), v)).join('') +
      [0, 0.04, 0.08].map(v => grid(zoom(v), v.toFixed(2))).join('') +
      seq(6).map(i => label(x(i), 213, i, 'middle') + label(x(i), 353, i, 'middle')).join('') +
      label(w / 2 + 14, 374, L.axis, 'middle') +
      line(x(ppm), 34, x(ppm), 194, 'mrp-cursor') + line(x(ppm), 258, x(ppm), 334, 'mrp-cursor') +
      [...seq(4).filter(i => i !== which), which, 4].map(track).join('') + '</svg>';
  }
  document.querySelectorAll('.mr-lab[data-mr]').forEach(root => {
    if (/^[5-9]$/.test(root.dataset.mr)) mount(root);
  });
})();
