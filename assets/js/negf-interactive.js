/* Article-only controls and SVG rendering. Physics lives in negf-core.js. */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const BOX = { left: 68, right: 620, top: 40, bottom: 180 };
  const WIDTH = BOX.right - BOX.left;
  const HEIGHT = BOX.bottom - BOX.top;

  function element(tag, attributes, text) {
    const node = document.createElementNS(NS, tag);
    Object.entries(attributes || {}).forEach(([name, value]) => node.setAttribute(name, value));
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function axes(group, xTicks, yTicks, xScale, yScale, xLabel, yLabel, alignEdgeLabels = false) {
    yTicks.forEach(([value, label]) => {
      const y = yScale(value);
      group.append(element('line', { x1: BOX.left, x2: BOX.right, y1: y, y2: y, class: 'negf-grid' }));
      group.append(element('text', { x: BOX.left - 12, y: y + 5, 'text-anchor': 'end', class: 'negf-tick' }, label));
    });
    xTicks.forEach(([value, label], index) => {
      const x = xScale(value);
      group.append(element('line', { x1: x, x2: x, y1: BOX.bottom, y2: BOX.bottom + 5, class: 'negf-axis' }));
      const anchor = alignEdgeLabels && index === 0 ? 'start' : alignEdgeLabels && index === xTicks.length - 1 ? 'end' : 'middle';
      group.append(element('text', { x, y: BOX.bottom + 25, 'text-anchor': anchor, class: 'negf-tick' }, label));
    });
    group.append(element('path', { d: `M${BOX.left},${BOX.top}V${BOX.bottom}H${BOX.right}`, class: 'negf-axis' }));
    group.append(element('text', { x: (BOX.left + BOX.right) / 2, y: 248, 'text-anchor': 'middle', class: 'negf-axis-label' }, xLabel));
    group.append(element('text', { x: BOX.left, y: 32, class: 'negf-axis-label' }, yLabel));
  }

  function initialize(root) {
    const core = window.NEGFCore;
    const ko = root.dataset.lang === 'ko';
    const find = (name) => root.querySelector(`[data-negf-${name}]`);
    const status = find('status');
    if (!core) {
      status.textContent = ko ? '계산기를 불러오지 못했습니다. 페이지를 새로고침해 주세요.' : 'The calculator could not load. Please reload the page.';
      root.querySelectorAll('input, button').forEach((control) => { control.disabled = true; });
      return;
    }
    const controls = { height: find('height'), width: find('width'), energy: find('energy') };
    const offsetInput = find('offset');
    const rangeEV = Number(offsetInput.max) * 1e-6;
    const xDetuning = (offsetEV) => BOX.left + WIDTH * (offsetEV + rangeEV) / (2 * rangeEV);
    const choose = (en, korean) => ko ? korean : en;
    Object.values(controls).forEach((control) => { control.disabled = false; });
    find('reset').disabled = false;
    find('scenario-high').disabled = false;
    find('scenario-wide').disabled = false;
    const potentialSVG = find('potential');
    const transmissionSVG = find('transmission');
    const linewidthSVG = find('linewidth');
    const potentialGroup = potentialSVG.querySelector('[data-negf-chart]');
    const transmissionGroup = transmissionSVG.querySelector('[data-negf-chart]');
    const linewidthGroup = linewidthSVG.querySelector('[data-negf-chart]');
    const peakButtons = find('resonances');
    const limits = core.constants;
    let device;
    let spectrum;
    let energy = Number(controls.energy.value);
    let frame = 0;
    let signature = '';
    let potentialProbe;
    let transmissionProbe;
    let transmissionDot;
    let transmissionColumn;
    let zoomProbe;
    let zoomDot;
    let fineOffset = 0;
    let referenceSpectrum;
    const cache = new Map();
    const referenceDevice = core.profile(limits.defaultHeightEV, limits.defaultWellSites);
    const xPotential = (x) => BOX.left + WIDTH * x / (limits.deviceSites * limits.spacingNM);
    const yPotential = (u) => BOX.bottom - HEIGHT * u / 0.7;
    const xTransmission = (e) => BOX.left + WIDTH * (e - limits.energyMinEV) / (limits.energyMaxEV - limits.energyMinEV);
    const yTransmission = (t) => BOX.bottom - HEIGHT * t;
    const energyText = (e) => `${e.toFixed(9).replace(/0+$/, '').replace(/\.$/, '')} eV`;
    const widthText = w => (w >= .001 ? Math.round(w * 1e6) : Number((w * 1e6).toPrecision(3))) + ' µeV';
    const transmissionText = (t) => t < 0.0001 && t > 0 ? t.toExponential(3) : t.toFixed(5);

    function potentialPath(profile) {
      let path = `M${xPotential(0)},${yPotential(0)}`;
      profile.potential.forEach((u, site) => {
        path += `H${xPotential(site)}V${yPotential(u)}H${xPotential(site + 1)}`;
      });
      return path + `V${yPotential(0)}`;
    }

    function transmissionPath(samples) {
      return Array.from(samples.energies, (e, i) =>
        `${i === 0 ? 'M' : 'L'}${xTransmission(e).toFixed(3)},${yTransmission(samples.transmissions[i]).toFixed(3)}`).join('');
    }

    function drawPotential() {
      potentialGroup.replaceChildren();
      axes(potentialGroup, [0, 20, 40, 60, 80, 100].map((x) => [x, String(x)]),
        [0, 0.2, 0.4, 0.6].map((u) => [u, u.toFixed(1)]), xPotential, yPotential,
        ko ? '위치 x (nm)' : 'Position x (nm)', 'U (eV)');
      const path = potentialPath(device);
      potentialGroup.append(element('path', { d: path + 'Z', class: 'negf-potential-fill' }));
      potentialGroup.append(element('path', { d: potentialPath(referenceDevice), class: 'negf-reference-line negf-reference-potential' }));
      potentialGroup.append(element('path', { d: path, class: 'negf-potential-line' }));
      if (device.heightEV > 0) {
        const start = xPotential(device.wellStart);
        const end = xPotential(device.wellEnd);
        // Keep the dimension outside U(x): in a 6 nm well the label would
        // cover the barriers, and a moving energy probe could cross the text.
        const y = BOX.top - 5;
        potentialGroup.append(element('path', { d: `M${start},${y - 4}V${y + 4}M${start},${y}H${end}M${end},${y - 4}V${y + 4}`, class: 'negf-axis' }));
        potentialGroup.append(element('text', { x: (start + end) / 2, y: y - 9, 'text-anchor': 'middle', class: 'negf-barrier-label' }, `${device.wellSites} nm`));
      }
      potentialProbe = element('line', { x1: BOX.left, x2: BOX.right, class: 'negf-probe-line' });
      potentialGroup.append(potentialProbe);
    }

    function drawTransmission() {
      transmissionGroup.replaceChildren();
      axes(transmissionGroup, [0.001, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6].map((e, i) => [e, i === 0 ? '0.001' : e.toFixed(1)]),
        [0, 0.25, 0.5, 0.75, 1].map((t) => [t, String(t)]), xTransmission, yTransmission,
        ko ? '입사 에너지 E (eV)' : 'Incident energy E (eV)', 'T');
      if (!referenceSpectrum) referenceSpectrum = cache.get(`${limits.defaultHeightEV}:${limits.defaultWellSites}`) || core.spectrum(referenceDevice);
      transmissionGroup.append(element('path', { d: transmissionPath(referenceSpectrum), class: 'negf-reference-line negf-reference-transmission' }));
      transmissionGroup.append(element('path', { d: transmissionPath(spectrum), class: 'negf-transmission-line' }));
      spectrum.peaks.forEach((peak) => {
        transmissionGroup.append(element('circle', { cx: xTransmission(peak.energyEV), cy: yTransmission(peak.transmission), r: 2.5, class: 'negf-resonance-dot' }));
      });
      transmissionProbe = element('line', { y1: BOX.top, y2: BOX.bottom, class: 'negf-probe-line' });
      transmissionDot = element('circle', { r: 5, class: 'negf-probe-dot' });
      transmissionColumn = element('rect', { width: 10, class: 'negf-probe-column' });
      transmissionGroup.append(transmissionColumn, transmissionProbe, transmissionDot);
      peakButtons.replaceChildren();
      spectrum.peaks.forEach((peak, index) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'negf-peak-button';
        button.textContent = peak.energyEV.toFixed(9);
        button.setAttribute('aria-label', choose(`Resonance ${index + 1}`, `${index + 1}번째 resonance`) + ': ' + energyText(peak.energyEV));
        button.setAttribute('data-negf-peak-energy', String(peak.energyEV));
        button.title = energyText(peak.energyEV);
        button.addEventListener('click', () => selectEnergy(peak.energyEV));
        peakButtons.append(button);
      });
      peakButtons.hidden = spectrum.peaks.length === 0;
      find('precision-note').hidden = peakButtons.hidden;
      find('first-resonance').textContent = spectrum.peaks.length ? energyText(spectrum.peaks[0].energyEV) : (ko ? '없음' : 'None');
      const firstWidth = spectrum.peaks[0]?.widthEV;
      find('first-width').textContent = firstWidth ? 'FWHM ' + widthText(firstWidth)
        : spectrum.peaks.length ? choose('FWHM unresolved', 'FWHM 계산 불가') : '';
    }

    function drawLinewidth() {
      linewidthGroup.replaceChildren();
      // Fixed detuning and T axes make a change in width visible. Only the
      // centers are translated; neither energy widths nor peak heights scale.
      let crossings = 0;
      axes(linewidthGroup, [-500, -250, 0, 250, 500].map((value) => [value * 1e-6, String(value)]),
        [0, 0.5, 1].map((value) => [value, String(value)]), xDetuning, yTransmission, 'ΔE (µeV)', 'T', true);
      linewidthGroup.append(element('line', { x1: BOX.left, x2: BOX.right, y1: yTransmission(0.5), y2: yTransmission(0.5), class: 'negf-half-line' }));
      linewidthGroup.append(element('line', { x1: xDetuning(0), x2: xDetuning(0), y1: BOX.top, y2: BOX.bottom, class: 'negf-center-line' }));
      function plot(profile, samples, className) {
        const peak = samples.peaks[0];
        if (!peak) return;
        const offsets = new Set([0]);
        for (let i = 0; i <= 240; i += 1) offsets.add(-rangeEV + 2 * rangeEV * i / 240);
        // Keep the core's adaptive peak samples: a uniform zoom mesh can
        // miss a sub-microelectronvolt peak just as a full-range mesh can.
        samples.energies.forEach((e) => {
          const offset = e - peak.energyEV;
          if (Math.abs(offset) <= rangeEV) offsets.add(offset);
        });
        const sorted = Array.from(offsets).sort((a, b) => a - b);
        const path = sorted.map((offset, index) => {
          const t = core.transmission(peak.energyEV + offset, profile);
          return `${index === 0 ? 'M' : 'L'}${xDetuning(offset).toFixed(3)},${yTransmission(t).toFixed(3)}`;
        }).join('');
        linewidthGroup.append(element('path', { d: path, class: className }));
        if (profile !== device) return;
        // Mark true half-maximum crossings only when they lie in this fixed
        // window. No symmetric-Lorentzian approximation is made here.
        for (const direction of [-1, 1]) {
          const edge = direction * rangeEV;
          const target = peak.transmission / 2;
          if (core.transmission(peak.energyEV + edge, profile) > target) continue;
          let inside = 0, outside = edge;
          for (let step = 0; step < 55; step += 1) {
            const middle = (inside + outside) / 2;
            if (core.transmission(peak.energyEV + middle, profile) > target) inside = middle;
            else outside = middle;
          }
          linewidthGroup.append(element('circle', { cx: xDetuning((inside + outside) / 2), cy: yTransmission(target), r: 4, class: 'negf-half-crossing' }));
          crossings++;
        }
      }
      plot(referenceDevice, referenceSpectrum, 'negf-reference-line negf-linewidth-reference');
      plot(device, spectrum, 'negf-transmission-line negf-linewidth-current');
      const first = spectrum.peaks[0];
      find('fine').hidden = !first;
      for (const field of [offsetInput, find('center'), find('minus'), find('plus')]) field.disabled = !first;
      const note = find('width-note');
      if (!first) {
        linewidthGroup.append(element('path', { d: `M${BOX.left},${yTransmission(1)}H${BOX.right}`, class: 'negf-transmission-line negf-linewidth-current' }));
        note.textContent = choose(
          'With no barriers, T = 1 and there is no distinct resonance peak. Gray dashes retain the default first resonance.',
          'Barrier가 없으면 T = 1이고, 따로 구분되는 resonance peak가 없습니다. 회색 점선은 초기 설정의 첫 resonance입니다.');
        return;
      }
      zoomProbe = element('line', { y1: BOX.top, y2: BOX.bottom, class: 'negf-zoom-line' });
      zoomDot = element('circle', { r: 7, class: 'negf-zoom-dot' });
      linewidthGroup.append(zoomProbe, zoomDot);
      if (!first.widthEV) {
        note.textContent = choose(
          'The search did not find T = 0.5 on both sides of the first peak before the scan boundary or midpoint to the next peak. No isolated FWHM is reported.',
          '에너지 범위의 시작점부터 다음 peak와의 중간 지점까지 살펴봐도 첫 peak 양쪽에서 T = 0.5인 지점을 모두 찾을 수 없습니다. 이 경우에는 FWHM을 표시하지 않습니다.');
        return;
      }
      const separation = first.widthEV * WIDTH / (2 * rangeEV);
      let message;
      if (crossings === 0) message = choose(
        'Both half-height points lie outside this ±500 µeV window.',
        'T = 0.5인 두 지점 모두 확대 범위(±500 µeV) 밖에 있습니다.');
      else if (crossings === 1) message = choose(
        'Only one half-height point lies inside the ±500 µeV window.',
        'T = 0.5인 두 지점 중 하나만 확대 범위(±500 µeV) 안에 있습니다.');
      else if (separation < 10) message = choose(
        'The two half-height points nearly coincide at this scale. Use the 0.1 µeV buttons to follow the drop in T.',
        '이 축에서는 T = 0.5인 두 지점이 거의 겹쳐 보입니다. 0.1 µeV씩 이동하면서 T가 얼마나 떨어지는지 확인해 보세요.');
      else message = choose(
        'The two blue dots mark T = 0.5. Their energy separation is the full width at half maximum (FWHM).',
        '파란 점 두 개는 T = 0.5인 지점입니다. 두 점의 에너지 차이가 peak 높이의 절반에서 잰 폭(FWHM)입니다.');
      const narrow = first.widthEV < 1e-4 ? choose(
        ' A 100 µeV step can skip this peak.',
        ' 입사 에너지를 100 µeV씩 바꾸면 이 peak를 건너뛸 수 있습니다.') : '';
      note.textContent = 'FWHM = ' + widthText(first.widthEV) + '. ' + message + narrow;
    }

    function updateZoom(t) {
      const first = spectrum.peaks[0];
      if (!first) return;
      const offset = energy - first.energyEV;
      // The zoom previews the first peak when the main probe is on a different
      // resonance. Moving this control links both plots, without rounding E₁.
      const linked = Math.abs(offset) <= rangeEV + 1e-14;
      fineOffset = linked ? offset * 1e6 : 0;
      const value = linked ? t : first.transmission;
      const x = xDetuning(fineOffset * 1e-6);
      zoomProbe.setAttribute('x1', x);
      zoomProbe.setAttribute('x2', x);
      zoomDot.setAttribute('cx', x);
      zoomDot.setAttribute('cy', yTransmission(value));
      offsetInput.value = String(fineOffset);
      const label = String(Number(fineOffset.toFixed(3))).replace('-', '−') + ' µeV';
      find('offset-value').textContent = label;
      offsetInput.setAttribute('aria-valuetext', label);
      find('minus').disabled = fineOffset <= -500 + 1e-8;
      find('plus').disabled = fineOffset >= 500 - 1e-8;
      find('fine-energy').textContent = energyText(linked ? energy : first.energyEV);
      find('fine-transmission').textContent = 'T = ' + transmissionText(value);
      find('fine-note').textContent = linked ? choose(
        'The gold dot and the probe above now show the same energy. ΔE = 0 selects the first peak.',
        '금색 점과 위 그래프의 입사 에너지가 같습니다. ΔE = 0을 누르면 첫 peak의 중심으로 돌아갑니다.') : choose(
        'The probe above is outside this view. The gold dot previews the first peak. Select ΔE = 0 or adjust the offset to move the probe here.',
        '위에서 선택한 에너지는 이 그래프의 범위 밖에 있습니다. 금색 점은 첫 peak의 중심입니다. ΔE = 0을 누르거나 ΔE를 조절하면 위 그래프도 같은 에너지로 바뀝니다.');
    }

    function updateProbe() {
      const t = core.transmission(energy, device);
      find('energy-value').textContent = energyText(energy);
      controls.energy.setAttribute('aria-valuetext', energyText(energy));
      find('probe-energy').textContent = energyText(energy);
      find('probe-transmission').textContent = transmissionText(t);
      const potentialY = yPotential(energy);
      potentialProbe.setAttribute('y1', potentialY);
      potentialProbe.setAttribute('y2', potentialY);
      const x = xTransmission(energy);
      transmissionProbe.setAttribute('x1', x);
      transmissionProbe.setAttribute('x2', x);
      transmissionDot.setAttribute('cx', x);
      transmissionDot.setAttribute('cy', yTransmission(t));
      transmissionColumn.setAttribute('x', Math.max(BOX.left, Math.min(BOX.right - 10, x - 5)));
      transmissionColumn.setAttribute('y', yTransmission(t));
      transmissionColumn.setAttribute('height', Math.max(0, BOX.bottom - yTransmission(t)));
      peakButtons.querySelectorAll('button').forEach((button) => {
        button.setAttribute('aria-pressed', String(Math.abs(Number(button.getAttribute('data-negf-peak-energy')) - energy) < 1e-9));
      });
      updateZoom(t);
    }

    function selectEnergy(selected) {
      energy = Math.max(limits.energyMinEV, Math.min(limits.energyMaxEV, selected));
      // The thumb is approximate; the readout and NEGF calculation retain the
      // full resonance energy, including peaks narrower than one slider step.
      controls.energy.value = String(energy);
      if (device) updateProbe();
    }

    function update() {
      frame = 0;
      try {
        const height = Number(controls.height.value);
        const width = Number(controls.width.value);
        const nextSignature = `${height}:${width}`;
        find('height-value').textContent = `${height.toFixed(2)} eV`;
        find('width-value').textContent = `${width} nm`;
        controls.height.setAttribute('aria-valuetext', `${height.toFixed(2)} eV`);
        controls.width.setAttribute('aria-valuetext', `${width} nm`);
        if (nextSignature !== signature) {
          device = core.profile(height, width);
          spectrum = cache.get(nextSignature);
          if (!spectrum) {
            spectrum = core.spectrum(device);
            if (cache.size >= 12) cache.delete(cache.keys().next().value);
            cache.set(nextSignature, spectrum);
          }
          drawPotential();
          drawTransmission();
          drawLinewidth();
          signature = nextSignature;
        }
        updateProbe();
        status.textContent = height === 0
          ? (ko ? 'Barrier가 없으면 이 에너지 구간 전체에서 transmission은 1입니다.' : 'With no barriers, transmission is 1 throughout this energy range.')
          : (ko ? `0.001-0.600 eV 구간에서 찾은 resonance: ${spectrum.peaks.length}개` : `${spectrum.peaks.length} resonances, 0.001-0.600 eV`);
        root.dataset.ready = 'true';
      } catch (error) {
        status.textContent = ko ? '계산을 완료하지 못했습니다. 초기값으로 되돌린 뒤 다시 시도해 주세요.' : 'Calculation failed. Reset to try again.';
        root.dataset.ready = 'error';
        console.error('NEGF lab:', error);
      } finally {
        root.setAttribute('aria-busy', 'false');
      }
    }

    function schedule() {
      if (frame) return;
      root.setAttribute('aria-busy', 'true');
      frame = window.requestAnimationFrame(update);
    }
    // Preserve exact probe energies when a local preview rebuild reloads the page.
    root.addEventListener('article-preview:capture', event => {
      event.detail.state = { v: 1, height: Number(controls.height.value), width: Number(controls.width.value), energy };
    });
    root.addEventListener('article-preview:restore', event => {
      const saved = event.detail.state;
      if (!saved || saved.v !== 1 || !Number.isFinite(saved.height) || saved.height < Number(controls.height.min) || saved.height > Number(controls.height.max) ||
          !Number.isInteger(saved.width) || saved.width < Number(controls.width.min) || saved.width > Number(controls.width.max) ||
          !Number.isFinite(saved.energy) || saved.energy < limits.energyMinEV || saved.energy > limits.energyMaxEV) return;
      controls.height.value = String(saved.height);
      controls.width.value = String(saved.width);
      energy = saved.energy;
      controls.energy.value = String(energy);
      if (frame) { window.cancelAnimationFrame(frame); frame = 0; }
      update();
      event.detail.restored = root.dataset.ready === 'true';
    });
    controls.height.addEventListener('input', schedule);
    controls.width.addEventListener('input', schedule);
    controls.energy.addEventListener('input', () => { energy = Number(controls.energy.value); if (device) updateProbe(); });
    function selectOffset(value) {
      if (!spectrum?.peaks.length) return;
      const offset = Math.min(500, Math.max(-500, value));
      selectEnergy(spectrum.peaks[0].energyEV + offset * 1e-6);
    }
    offsetInput.addEventListener('input', () => selectOffset(Number(offsetInput.value)));
    find('center').addEventListener('click', () => selectOffset(0));
    find('minus').addEventListener('click', () => selectOffset(fineOffset - .1));
    find('plus').addEventListener('click', () => selectOffset(fineOffset + .1));
    find('reset').addEventListener('click', () => {
      controls.height.value = String(limits.defaultHeightEV);
      controls.width.value = String(limits.defaultWellSites);
      energy = 0.1413;
      controls.energy.value = String(energy);
      schedule();
    });
    function scenario(height, width) {
      controls.height.value = String(height);
      controls.width.value = String(width);
      energy = 0.1413;
      controls.energy.value = String(energy);
      schedule();
    }
    find('scenario-high').addEventListener('click', () => scenario(0.6, limits.defaultWellSites));
    find('scenario-wide').addEventListener('click', () => scenario(limits.defaultHeightEV, 24));
    transmissionSVG.addEventListener('click', (event) => {
      const point = transmissionSVG.createSVGPoint();
      point.x = event.clientX;
      point.y = event.clientY;
      const matrix = transmissionSVG.getScreenCTM();
      if (!matrix || !spectrum) return;
      const location = point.matrixTransform(matrix.inverse());
      if (location.x < BOX.left || location.x > BOX.right || location.y < BOX.top || location.y > BOX.bottom) return;
      const nearby = spectrum.peaks.reduce((best, peak) => Math.abs(xTransmission(peak.energyEV) - location.x) < Math.abs(xTransmission(best.energyEV) - location.x) ? peak : best,
        { energyEV: Infinity });
      const selected = Math.abs(xTransmission(nearby.energyEV) - location.x) < 8
        ? nearby.energyEV : limits.energyMinEV + (location.x - BOX.left) / WIDTH * (limits.energyMaxEV - limits.energyMinEV);
      selectEnergy(selected);
    });
    schedule();
    if (window.location.hash === '#negf-lab-title') {
      const anchorAfterTypeset = () => {
        const mathReady = window.MathJax?.startup?.promise || Promise.resolve();
        Promise.all([mathReady, document.fonts.ready]).then(() => {
          if (window.location.hash === '#negf-lab-title') root.scrollIntoView({ block: 'start', behavior: 'instant' });
        });
      };
      if (document.readyState === 'complete') anchorAfterTypeset();
      else window.addEventListener('load', anchorAfterTypeset, { once: true });
    }
  }

  document.querySelectorAll('[data-negf-lab]').forEach(initialize);
})();
