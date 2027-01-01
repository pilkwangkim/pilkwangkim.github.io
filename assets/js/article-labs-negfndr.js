/* Example B in the NEGF article. Energies in eV in the solver, meV on the plots. */
(function (global) {
  'use strict';
  const N = 90, ETA = 1e-9, KT = .003, STEP = 5e-5;
  const HBAR = 1.054571817e-34, CHARGE = 1.602176634e-19;
  const T0 = HBAR ** 2 / (2 * .067 * 9.1093837015e-31 * 1e-18) / CHARGE;
  // First peak: index 330 of linspace(.001, .45, 3000), as in the Python sweep.
  const EF = .001 + 330 * (.45 - .001) / 2999 - .015;
  const LAST = Math.round((EF + 15 * KT) / STEP);
  const SCALE = 2 * CHARGE ** 2 / (2 * Math.PI * HBAR) * 1e6; // nA/meV
  const REFERENCE = 85, VALLEY = 149, MAX = 200;

  function potential(mV) {
    return Float64Array.from({ length: N }, (_, j) => {
      const barrier = (j >= 38 && j < 41) || (j >= 49 && j < 52);
      return (barrier ? .45 : 0) - mV * .001 * j / (N - 1);
    });
  }

  // Matched endpoint self-energy, retarded root (negative imaginary part).
  // Both arguments E − Ec are in the lower half of the band throughout this lab.
  function contact(energy) {
    const b = energy - 2 * T0;
    const x = b * b - ETA * ETA - 4 * T0 * T0;
    const y = 2 * b * ETA;
    const imag = Math.sqrt((Math.hypot(x, y) - x) / 2);
    return { shift: (b - y / (2 * imag)) / 2, gamma: imag - ETA };
  }

  // For the tridiagonal A = (E+iη)I − H − ΣL − ΣR, expand det(A/t₀)
  // down the chain. Its endpoint cofactor has unit magnitude in these units.
  function transmission(energy, u, left, right) {
    let ar = 0, ai = 0, br = 1, bi = 0;
    for (let j = 0; j < N; j++) {
      const lead = j === 0 ? left : j === N - 1 ? right : null;
      const re = (energy - 2 * T0 - u[j] - (lead ? lead.shift : 0)) / T0;
      const im = (ETA + (lead ? lead.gamma / 2 : 0)) / T0;
      const cr = re * br - im * bi - ar;
      const ci = re * bi + im * br - ai;
      ar = br; ai = bi; br = cr; bi = ci;
    }
    return left.gamma * right.gamma / (T0 ** 2 * (br * br + bi * bi));
  }

  const fermi = energy => 1 / (1 + Math.exp((energy - EF) / KT));
  function solve(mV) {
    if (!Number.isInteger(mV) || mV < 0 || mV > MAX) throw new RangeError('Bias outside 0-200 mV');
    const u = potential(mV), v = mV * .001;
    const t = new Float64Array(LAST + 1), occupation = new Float64Array(LAST + 1);
    const spectrum = new Float64Array(LAST + 1);
    let area = 0;
    for (let i = 0; i <= LAST; i++) {
      const e = STEP * i;
      // Ec,R = −V and μR = EF − V (numerically in eV). Shift both, not just fR.
      t[i] = transmission(e, u, contact(e), contact(e + v));
      occupation[i] = fermi(e) - fermi(e + v);
      spectrum[i] = SCALE * t[i] * occupation[i];
      area += (i === 0 || i === LAST ? .5 : 1) * spectrum[i];
    }
    return { mV, u, t, occupation, spectrum, current: area * STEP * 1000 };
  }

  function explain(d, peak, text) {
    if (d.mV === 0) return text(
      'At equilibrium the two reservoirs fill incident states equally. Even at the transmission peak, fL − fR and the net current are both zero.',
      '평형에서는 양쪽 reservoir에서 들어오는 state의 occupation이 같습니다. Transmission이 1에 가까운 에너지에서도 fL − fR가 0이므로 순전류는 흐르지 않습니다.');
    if (d.mV <= 100) {
      const index = d.t.indexOf(Math.max(...d.t));
      const e = (index * STEP * 1000).toFixed(2);
      const f = d.occupation[index].toFixed(3);
      if (d.mV < REFERENCE) return text(
        'The first transmission peak is near ' + e + ' meV. Here fL − fR is ' + f + '. Only the part of the peak weighted by this difference contributes to the current.',
        '첫 transmission peak는 약 ' + e + ' meV에 있습니다. 이 에너지에서 fL − fR는 ' + f + '입니다. 전류를 구할 때는 에너지마다 transmission에 이 차이를 곱한 뒤 적분합니다.');
      if (d.mV === REFERENCE) return text(
        'The current reaches its first peak. The transmission peak is still ' + e + ' meV above the emitter band edge. Try 100 mV and compare the shaded area with the dashed outline.',
        '전류가 첫 번째 극댓값에 도달했습니다. Transmission peak는 아직 emitter band edge보다 ' + e + ' meV 위에 있습니다. 100 mV를 눌러 색칠한 면적이 점선 안쪽보다 얼마나 작아지는지 비교해 보세요.');
      return text(
        'The transmission peak is now only ' + e + ' meV above the emitter band edge. Even with fL − fR ≈ ' + f + ' there, the spectral current has lost area relative to 85 mV.',
        'Transmission peak와 emitter band edge의 차이가 ' + e + ' meV로 줄었습니다. 그 지점의 fL − fR는 ' + f + '에 가깝지만 dI/dE 그래프 아래 면적은 85 mV일 때보다 작습니다.');
    }
    const pct = (100 * d.current / peak.current).toFixed(2);
    if (d.mV === VALLEY) return text(
      'At the first valley the large transmission peak is gone from the emitter band. The area is just ' + pct + '% of the 85 mV value. It is small, not zero.',
      '전류가 첫 번째 극솟값에 도달했습니다. 85 mV에서 보이던 큰 transmission peak는 emitter band 안에 더 이상 보이지 않습니다. 전류는 0이 아니라 85 mV일 때의 ' + pct + '%입니다.');
    if (d.mV < VALLEY) return text(
      'Near the emitter band edge, fL − fR is nearly one but transmission is low. The area has fallen to ' + pct + '% of its value at 85 mV.',
      'Emitter band edge 근처에서 fL − fR는 거의 1이지만 transmission이 작습니다. dI/dE 그래프 아래 면적은 85 mV일 때의 ' + pct + '%로 줄었습니다.');
    return text(
      'Past the 149 mV valley the current starts rising again. It is still only ' + pct + '% of the first peak on this fixed scale.',
      '149 mV에서 첫 번째 valley를 지난 뒤 전류가 다시 늘어납니다. 지금 전류는 85 mV에서 흐르던 전류의 ' + pct + '%입니다. 같은 축에서 보면 변화가 작아 보이는 이유입니다.');
  }

  if (typeof module === 'object' && module.exports) module.exports = { solve, EF, STEP, SCALE, explain };
  if (!global.ArticleLabs) return;

  // Yield between short batches on slower phones. A slider movement then only
  // needs one 1,609-point solve, never a second I–V sweep.
  async function sweep() {
    const currents = new Float64Array(MAX + 1);
    for (let i = 0; i <= MAX; i++) {
      currents[i] = solve(i).current;
      if (i % 16 === 15 && global.setTimeout) {
        await new Promise(resolve => global.setTimeout(resolve, 0));
      }
    }
    return currents;
  }

  // Scale only the paths. Labels stay in HTML and the operating point remains
  // circular at both phone and desktop widths. All domains are bias independent.
  function panel(ctx, title, caption, xAxis, yAxis, draw) {
    const { el, svg } = ctx;
    const [lo, hi, ticks] = xAxis, [floor, ceiling, marks] = yAxis;
    const x = v => 480 * (v - lo) / (hi - lo);
    const y = v => 96 * (ceiling - v) / (ceiling - floor);
    const canvas = svg('svg', { width: '100%', height: 96, role: 'img', 'aria-label': title + '. ' + caption });
    const plane = svg('svg', { viewBox: '0 0 480 96', preserveAspectRatio: 'none', width: '100%', height: 96 });
    canvas.append(plane);
    const figure = el('div', { class: 'ndr-plot' }, [canvas]);
    const label = v => String(v).replace('-', '−');
    function line(a, b, c, d, cls) {
      plane.append(svg('line', { x1: x(a), y1: y(b), x2: x(c), y2: y(d), class: cls }));
    }
    for (const v of marks) {
      line(lo, v, hi, v, 'ndr-grid');
      figure.append(el('span', { class: 'ndr-y', style: 'top:' + y(v) + 'px' }, label(v)));
    }
    for (const v of ticks) {
      const pos = x(v) / 4.8;
      const alignment = pos > 95 ? '100' : pos < 3 ? '0' : '50';
      figure.append(el('span', { class: 'ndr-x', style: 'left:' + pos + '%;transform:translateX(-' + alignment + '%)' }, label(v)));
    }
    function band(a, b, cls) {
      plane.append(svg('rect', { x: x(a), width: x(b) - x(a), y: 0, height: 96, class: cls }));
    }
    function dot(a, b, cls) {
      canvas.append(svg('circle', { cx: x(a) / 4.8 + '%', cy: y(b), r: 4, class: cls }));
    }
    function path(values, step, cls, shape) {
      let d = '';
      const point = (v, h) => x(v).toFixed(3) + ',' + y(h).toFixed(3);
      if (shape === 'steps') d = 'M' + point(lo, values[0]);
      for (let j = 0; j < values.length; j++) {
        if (shape === 'steps') {
          d += 'H' + x(j - .5).toFixed(3) + 'V' + y(values[j]).toFixed(3);
        } else {
          d += (j ? 'L' : 'M') + point(j * step, values[j]);
        }
      }
      if (shape === 'steps') d += 'H' + x(hi);
      if (shape === 'area') d += 'L' + point((values.length - 1) * step, 0) + 'L' + point(0, 0) + 'Z';
      plane.append(svg('path', { d, class: cls }));
    }
    draw({ band, line, dot, path });
    return el('div', { class: 'ndr-panel' }, [
      el('div', { class: 'ndr-title' }, [el('strong', {}, title), el('span', {}, caption)]), figure
    ]);
  }

  global.ArticleLabs.register('negf-ndr', async ctx => {
    const { el, text } = ctx;
    ctx.root.classList.add('negf-ndr');
    const bias = ctx.control('Bias (mV)', 'Bias (mV)', { value: REFERENCE, min: 0, max: MAX, step: 1 });
    const options = [0, REFERENCE, 100, VALLEY];
    const buttons = options.map(v => {
      const b = ctx.button(v + ' mV', v + ' mV', () => { bias.value = v; render(); });
      b.setAttribute('data-ndr-bias', v);
      return b;
    });
    const current = ctx.metric('I (nA)', 'I (nA)');
    const mu = ctx.metric('μR (meV)', 'μR (meV)');
    const edge = ctx.metric('Ec,R (meV)', 'Ec,R (meV)');
    const sweepI = await sweep(), peak = solve(REFERENCE);
    const energyStep = STEP * 1000;
    const energyAxis = [-6, 82, [0, 20, 40, 60, 80]];
    const energy = text('Energy (meV)', '에너지 (meV)');
    const potential = d => d.u.map(v => 1000 * v);
    const tag = (cls, label) => el('span', { class: cls }, label);
    function render() {
      const v = Number(bias.value);
      const d = v === REFERENCE ? peak : solve(v);
      const signed = n => String(n).replace('-', '−');
      buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(v === options[i])));
      current.textContent = d.current.toFixed(4);
      mu.textContent = signed((EF * 1000 - v).toFixed(2));
      edge.textContent = signed(-v);
      const compare = (p, key, cls) => {
        p.band(-6, 0, 'ndr-excluded');
        p.line(0, 0, 0, key === 't' ? 1 : 80, 'ndr-edge');
        if (v !== REFERENCE) p.path(peak[key], energyStep, 'ndr-reference');
        p.path(d[key], energyStep, cls);
      };
      ctx.view.replaceChildren(
        el('div', { class: 'ndr-key' }, [
          tag('ndr-key-selected', v + ' mV'),
          ...(v === REFERENCE ? [] : [tag('ndr-key-ref', '85 mV')]),
          tag('ndr-key-edge', text('Emitter edge: 0 meV', 'Emitter band edge: 0 meV'))
        ]),
        panel(ctx, 'U (meV)', text('Site j', 'Site j'), [-5, 94, [0, 30, 60, 89]], [-230, 500, [450, 0, -200]], p => {
          if (v !== REFERENCE) p.path(potential(peak), 1, 'ndr-reference', 'steps');
          p.path(potential(d), 1, 'ndr-curve', 'steps');
          p.dot(0, 0, 'ndr-emitter');
          p.dot(89, -v, 'ndr-point');
        }),
        panel(ctx, 'T(E,V)', energy, energyAxis, [-.04, 1.04, [0, .5, 1]], p => {
          p.path(d.occupation, energyStep, 'ndr-occupation');
          compare(p, 't', 'ndr-curve');
        }),
        el('div', { class: 'ndr-key ndr-filling' }, [
          tag('ndr-key-occupation', text('Occupation difference fL − fR', 'Occupation 차이 fL − fR'))
        ]),
        panel(ctx, 'dI/dE (nA/meV)', energy, energyAxis, [-3, 83, [0, 40, 80]], p => {
          p.path(d.spectrum, energyStep, 'ndr-area', 'area');
          compare(p, 'spectrum', 'ndr-curve');
        }),
        panel(ctx, 'I (nA)', 'Bias (mV)', [0, 200, [0, 50, 100, 150, 200]], [-3, 63, [0, 30, 60]], p => {
          p.band(REFERENCE, VALLEY, 'ndr-excluded');
          p.path(sweepI, 1, 'ndr-iv');
          p.line(v, 0, v, d.current, 'ndr-guide');
          p.dot(v, d.current, 'ndr-point');
        }),
        el('div', { class: 'ndr-key' }, [
          tag('ndr-key-range', 'NDR: 85-149 mV'),
          el('strong', {}, 'I = ' + d.current.toFixed(4) + ' nA')
        ]),
        el('p', { class: 'ndr-reading', role: 'status' }, explain(d, peak, text))
      );
    }
    ctx.onChange(render);
    ctx.stateLink('negf-ndr', {
      read: () => ({ mV: Number(bias.value) }),
      write(s) {
        if (!s || typeof s !== 'object' || Array.isArray(s) || Object.keys(s).length !== 1 ||
            !Number.isInteger(s.mV) || s.mV < 0 || s.mV > MAX) return false;
        bias.value = s.mV;
        render();
      }
    });
  });
})(typeof window === 'object' ? window : globalThis);
