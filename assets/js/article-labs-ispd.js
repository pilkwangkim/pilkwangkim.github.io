(function (global) {
  'use strict';

  // Two paths share the edited segment. Both times are relative to launch, in ps.
  function timing(period, skew, delay) {
    const latest = 770 + delay;
    const earliest = 65 + delay;
    const setupLimit = period + skew - 40;
    const holdLimit = skew + 35;
    const setup = setupLimit - latest;
    const hold = earliest - holdLimit;
    const lower = Math.max(0, holdLimit - 65);
    const upper = setupLimit - 770;
    return { latest, earliest, setupLimit, holdLimit, setup, hold, lower, upper,
      feasible: lower <= upper, passes: setup >= 0 && hold >= 0 };
  }

  if (typeof module === 'object' && module.exports) module.exports = { timing };
  if (!global.ArticleLabs) return;

  // Keep one source of truth for translated column labels. Without JS the
  // original table remains scrollable. Never copy links or IDs into the label.
  function prepareTables() {
    const tables = global.document?.querySelectorAll?.('table.ispd-rows, table.ispd-matrix');
    for (const table of tables || []) {
      if (table.classList.contains('ispd-labelled')) continue;
      const headings = Array.from(table.tHead.rows[0].cells, th => th.textContent.trim());
      for (const row of table.tBodies[0].rows) {
        for (const cell of Array.from(row.cells).slice(1)) {
          const label = global.document.createElement('span');
          label.className = 'ispd-col';
          label.setAttribute('aria-hidden', 'true');
          label.textContent = headings[cell.cellIndex];
          const value = global.document.createElement('span');
          value.append(...cell.childNodes);
          cell.append(label, value);
        }
      }
      table.classList.add('ispd-labelled');
    }
  }
  if (global.document?.readyState === 'loading') {
    global.document.addEventListener('DOMContentLoaded', prepareTables, { once: true });
  } else {
    prepareTables();
  }

  global.ArticleLabs.register('ispd-timing-window', ctx => {
    const { text, el, svg } = ctx;
    const ps = value => value + ' ps';
    const signed = value => ps(value > 0 ? '+' + value : value).replace('-', '−');
    function slider(name, en, ko, min, max, value) {
      const input = ctx.control(en, ko, { min, max, value, step: 1 });
      input.setAttribute('data-ispd-control', name);
      return input;
    }
    const period = slider('period', 'Period T (ps)', 'Clock 주기 T (ps)', 750, 850, 800);
    const skew = slider('skew', 'Skew s (ps)', 'Skew s (ps)', -20, 80, 40);
    const delay = slider('delay', 'Added delay b (ps)', '추가 지연 b (ps)', 0, 120, 0);

    function preset(name, en, ko, t, s, b) {
      ctx.button(en, ko, () => {
        period.value = t;
        skew.value = s;
        delay.value = b;
        render();
      }).setAttribute('data-ispd-preset', name);
    }
    preset('balanced', 'Equal slack', '여유가 같을 때', 800, 40, 20);
    preset('single', 'One solution', '한 값만 가능', 780, 40, 10);
    preset('impossible', 'No overlap', '해가 없을 때', 770, 40, 10);

    // Use the same ps per pixel for both arrival plots. Labels stay in HTML
    // so that they never collide when the arrival and the limit coincide.
    function scale(start, end, point, lo, hi, limits) {
      const width = v => v / (end - start) * 100 + '%';
      const x = v => width(v - start);
      const chart = svg('svg', { width: '100%', height: 26, 'aria-hidden': 'true' });
      chart.append(svg('rect', { x: 0, y: 8, width: '100%', height: 10, rx: 2, class: 'iw-track' }));
      if (lo === hi) {
        chart.append(svg('circle', { cx: x(lo), cy: 13, r: 9, fill: 'none', class: 'iw-only' }));
      } else if (lo < hi) {
        chart.append(svg('rect', { x: x(lo), y: 8, width: width(hi - lo), height: 10, class: 'iw-band' }));
      }
      const ticks = el('div', { class: 'iw-ticks', 'aria-hidden': 'true' });
      for (let i = 0; i <= 4; i++) {
        const tick = start + i * (end - start) / 4;
        chart.append(svg('line', { x1: x(tick), x2: x(tick), y1: 18, y2: 23, class: 'iw-tick' }));
        ticks.append(el('span', {}, tick));
      }
      for (const limit of new Set(limits)) {
        chart.append(svg('line', { x1: x(limit), x2: x(limit), y1: 1, y2: 25, class: 'iw-limit' }));
      }
      chart.append(svg('circle', { cx: x(point), cy: 13, r: 5, class: 'iw-point' }));
      return el('div', { class: 'iw-scale' }, [chart, ticks]);
    }

    function check(name, label, arrivalLabel, limitLabel, start, arrival, limit, slack) {
      const end = start + 240;
      const [lo, hi] = name === 'setup' ? [start, limit] : [limit, end];
      return el('div', { class: 'iw-row', 'data-pass': String(slack >= 0) }, [
        el('div', { class: 'iw-heading' }, [
          label, el('strong', { 'data-ispd-slack': name }, signed(slack))
        ]),
        el('div', { class: 'iw-key' }, [
          el('span', { class: 'iw-arrival' }, arrivalLabel + ' ' + ps(arrival)),
          el('span', { class: 'iw-bound' }, limitLabel + ' ' + ps(limit))
        ]),
        scale(start, end, arrival, lo, hi, [limit])
      ]);
    }

    function feedback(r) {
      if (!r.feasible) {
        if (r.upper < 0) return text(
          `Even at b = 0, the latest arrival misses setup by ${ps(-r.upper)}. Adding delay makes it later.`,
          `지연을 더하지 않아도 데이터가 setup 기한보다 ${ps(-r.upper)} 늦게 도착합니다. b를 늘리면 위반이 더 커집니다.`);
        return text(
          `Hold needs at least ${ps(r.lower)} of added delay. Setup allows at most ${ps(r.upper)}.`,
          `Hold를 맞추려면 최소 ${ps(r.lower)}를 더해야 합니다. Setup이 허용하는 추가 지연은 최대 ${ps(r.upper)}입니다.`);
      }
      if (r.lower === r.upper && r.passes) return text(
        `Only b = ${ps(r.lower)} works. Any increase breaks setup. ` +
          (r.lower ? 'Any decrease breaks hold.' : 'This model cannot remove delay.'),
        `b = ${ps(r.lower)}일 때만 두 조건을 만족합니다. 더 늘리면 setup을 위반합니다. ` +
          (r.lower ? '더 줄이면 hold를 위반합니다.' : '이 모형에서는 지연을 0보다 작게 설정할 수 없습니다.'));
      if (r.hold < 0) return text(
        `The earliest arrival is ${ps(-r.hold)} too early. At b = ${ps(r.lower)}, hold just passes and setup has ${ps(r.upper - r.lower)} left.`,
        `데이터가 ${ps(-r.hold)} 일찍 도착합니다. b를 ${ps(r.lower)}로 늘리면 hold slack은 0 ps가 되고 setup 여유는 ${ps(r.upper - r.lower)} 남습니다.`);
      if (r.setup < 0) return text(
        `The latest arrival is ${ps(-r.setup)} too late. Reduce b to ${ps(r.upper)} to meet setup.`,
        `데이터가 setup 기한보다 ${ps(-r.setup)} 늦게 도착합니다. 추가 지연 b를 ${ps(r.upper)}로 줄이면 setup을 만족합니다.`);
      return text(
        `Both checks pass. Setup slack is ${ps(r.setup)} and hold slack is ${ps(r.hold)}.`,
        `두 조건을 모두 만족합니다. Setup slack은 ${ps(r.setup)}, hold slack은 ${ps(r.hold)}입니다.`);
    }

    function render() {
      const b = Number(delay.value);
      const r = timing(Number(period.value), Number(skew.value), b);
      const range = !r.feasible ? text('None', '없음') :
        r.lower === r.upper ? ps(r.lower) : r.lower + '-' + ps(r.upper);
      ctx.view.replaceChildren(
        check('setup', 'Setup slack', text('Latest', '가장 늦은 도착'), text('By', '상한'),
          660, r.latest, r.setupLimit, r.setup),
        check('hold', 'Hold slack', text('Earliest', '가장 이른 도착'), text('No earlier than', '하한'),
          0, r.earliest, r.holdLimit, r.hold),
        el('div', { class: 'iw-row', 'data-pass': String(r.passes) }, [
          el('div', { class: 'iw-heading' }, [
            text('Allowed delay b', 'b의 허용 범위'), el('strong', { 'data-ispd-window': r.feasible ? 'allowed' : 'none' }, range)
          ]),
          el('div', { class: 'iw-key' }, el('span', { class: 'iw-arrival' }, 'b = ' + ps(b))),
          scale(0, 120, b, r.lower, r.upper, r.feasible ? [r.lower, r.upper] : [])
        ])
      );
      ctx.status.textContent = '';
      ctx.view.append(el('p', { class: 'al-status ispd-reading', role: 'status' }, feedback(r)));
    }
    const fields = { period, skew, delay };
    ctx.stateLink(ctx.root.dataset.articleLab, {
      read: () => Object.fromEntries(Object.entries(fields).map(([key, input]) => [key, Number(input.value)])),
      write(state) {
        if (!state || Object.keys(state).length !== 3 || !Object.entries(fields).every(([key, input]) =>
          Number.isInteger(state[key]) && state[key] >= Number(input.min) && state[key] <= Number(input.max))) return false;
        for (const [key, input] of Object.entries(fields)) input.value = state[key];
        render();
        return true;
      }
    });
    ctx.onChange(render);
  });
})(typeof globalThis !== 'undefined' ? globalThis : this);
