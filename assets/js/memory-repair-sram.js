/* A command runs a complete cycle on one powered cell. Reviewing its
 * snapshots must never run the operation again or rewind the stored bit. */
(() => {
  'use strict';

  const ink = 'var(--mr-ink)', quiet = 'var(--mr-muted)', base = 'var(--mr-paper)';
  const high = 'var(--mr-orange)', low = 'var(--mr-blue)', falling = 'var(--mr-good)';
  const VDD = 1.0; // Ideal rails in volts. No transistor-level timing model.
  const volts = bit => (bit * VDD).toFixed(1) + ' V';
  const level = x => x ? 'H' : 'L';
  const color = x => x === 'fall' ? falling : x === 'H' ? high : low;
  const path = (d, c = ink, width = 2.5) =>
    '<path d="' + d + '" stroke="' + c + '" stroke-width="' + width + '" fill="none" stroke-linejoin="round"/>';
  const dot = (x, y, c) => '<circle cx="' + x + '" cy="' + y + '" r="4" fill="' + c + '"/>';
  const label = (x, y, text, c = ink, size = 18, align = 'middle') =>
    '<text x="' + x + '" y="' + y + '" text-anchor="' + align + '" fill="' + c +
    '" font-size="' + size + '" font-weight="650">' + text + '</text>';
  const panel = s => '<svg viewBox="0 0 400 260" aria-hidden="true">' + s + '</svg>';

  function snapshots(before, op) {
    const read = op === 'read';
    const after = read ? before : Number(op === 'write1');
    // Release precharge before a read. Keep the write drivers on through
    // WL deassertion, then return both bitlines high for the next access.
    return [
      {wl: 0, q: before, bl: read ? 'H' : level(after), blb: read ? 'H' : level(!after)},
      {wl: 1, q: after, bl: read && !after ? 'fall' : level(after),
        blb: read && after ? 'fall' : level(!after)},
      {wl: 0, q: after, bl: 'H', blb: 'H'}
    ];
  }

  function circuit({wl, q, bl, blb}) {
    const gate = color(level(wl));
    let s = label(200, 19, 'WL = ' + volts(wl), gate) + path('M20 34H380',gate,3);
    // WL selects the cell. A high gate voltage need not cause current
    // on the high/high side. Draw NMOS symbols, not two ideal shorts.
    for (const right of [false, true]) {
      const b = right ? blb : bl, wire = color(b), node = right ? 1-q : q;
      const storage = color(level(node)), x = right ? 365 : 35;
      const pin = right ? 270 : 130, g = right ? 321 : 79;
      const a = right ? g+18 : g-18, z = right ? g-18 : g+18;
      s += path('M'+g+' 34V132m-21 0h42',gate,3) + dot(g,34,gate)
        + path('M'+x+' 83V219',wire,3) + dot(x,161,wire)
        + path('M'+x+' 161H'+a+'V141',wire,3)
        + path('M'+pin+' 161H'+z+'V141',storage,3)
        + path('M'+pin+' 103V220',storage,3) + dot(pin,161,storage)
        + label(x,68,right?'BLB':'BL')
        + label(x,245,b==='fall'?'H ↓':volts(b==='H'),wire,18)
        + label(pin,84,(right?'QB':'Q')+' = '+node,storage)
        + path('M'+(g-21)+' 141h42',wl?ink:quiet,4);
      if (b==='fall') {
        const t = right ? x-15 : x+15;
        s += path('M'+t+' 174v40m-6 -8l6 8l6 -8',falling,3);
      }
    }
    const l = color(level(q)), r = color(level(!q));
    s += path('M130 103H180',l,3) + path('M180 79L218 103L180 127Z')
      + '<circle cx="225" cy="103" r="7" fill="'+base+'" stroke="'+ink+'" stroke-width="2.5"/>'
      + path('M232 103H270',r,3)
      + path('M270 220H220',r,3) + path('M220 196L182 220L220 244Z')
      + '<circle cx="175" cy="220" r="7" fill="'+base+'" stroke="'+ink+'" stroke-width="2.5"/>'
      + path('M168 220H130',l,3);
    return panel(s);
  }

  // Qualitative levels, not a voltage or timing simulation. On a read the
  // selected side drops only slightly; a write drives a full low before WL.
  function timing(frames, phases, phase) {
    const [start, active] = frames;
    const marks = [53,167,281,395];
    let s = '<rect x="'+marks[phase]+'" width="114" height="255" fill="var(--mr-tint)" rx="5"/>';
    phases.forEach((name,i) => {
      s += label(marks[i]+57,21,name,i===phase?ink:quiet,16);
    });
    for (const x of marks.slice(1,3)) s += path('M'+x+' 29V250','var(--mr-rule)',1.5);
    const names = ['WL','BL','BLB','Q','QB'];
    const rows = [
      'M56 24H163L171 0H277L285 24H392',
      ...['bl','blb'].map(k=>active[k]==='fall' ? 'M56 0H171L281 9H291L310 0H392' :
        active[k]==='L' ? 'M56 0H71L90 24H291L310 0H392' : 'M56 0H392'),
      ...[0,1].map(inv => {
        const a = start.q===inv?24:0, b = active.q===inv?24:0;
        return 'M56 '+a+'H194L213 '+b+'H392';
      })
    ];
    rows.forEach((d,i) => {
      const y = 37+i*45;
      s += label(44,y+18,names[i],ink,18,'end') + '<g transform="translate(0 '+y+')">'
        + path('M56 0H392 M56 24H392','var(--mr-rule)',1)
        + path(d, i===0?ink:i<3?falling:low,3)+'</g>';
    });
    return panel(s);
  }

  function mount(root) {
    const t = (en, ko) => root.lang==='ko' ? ko : en;
    let op = 'read', phase = 1, frames = snapshots(1,op);
    root.dataset.vdd = VDD.toFixed(1);
    root.setAttribute('role','group');
    root.setAttribute('aria-label',t('One 6T SRAM cell','6T SRAM cell 하나의 동작'));
    const button = (key,name) => '<button type="button" data-action="'+key+'">'+name+'</button>';
    root.innerHTML = '<div class="mr-head"><span><b>6T SRAM</b>'+
      t('Read and write a single bit','한 bit를 읽고 쓰기')+'</span>'+button('reset',t('Reset','초기화'))+'</div>'+
      '<div class="mr-row mr-actions">'+button('read','Read')+button('write0','Write 0')+button('write1','Write 1')+'</div>'+
      '<div class="mr-cell-summary"></div><div class="mr-cell-panels"></div>'+
      '<div class="mr-minor">'+t('Q and QB show logic levels. H ↓ marks a small drop from VDD, exaggerated here. The traces show the order of events, not measured timing.',
        'Q와 QB는 논리값입니다. H ↓는 bitline의 전압이 VDD에서 조금 내려갔다는 뜻입니다. 이 차이는 키워 그렸고, 가로축은 실제 시간 대신 동작 순서를 나타냅니다.')+'</div>'+
      '<div class="mr-row mr-actions">'+[0,1,2].map(i=>'<button type="button" data-phase="'+i+'"></button>').join('')+'</div>'+
      '<div class="mr-info" role="status"></div>';

    function draw() {
      const frame = frames[phase], stored = frames[2].q, read = op==='read';
      const phases = [read?'Precharge':'Drive',read?'Read':'Write','Hold'];
      const drop = stored ? 'BLB' : 'BL';
      const result = (read?'Read '+stored:'Write '+stored)+' : Q = '+frames[0].q+' → '+stored;
      const note = phase===0 ? (read ?
        t('With WL off, precharge both bitlines high. Disconnect the precharge circuit before enabling WL.',
          'WL이 low인 동안 BL과 BLB를 모두 VDD까지 precharge합니다. WL을 high로 바꾸기 전에 precharge 회로를 끕니다.') :
        t('The write driver sets BL and BLB to opposite levels. WL is still off, so Q retains its old value.',
          'Write driver가 BL은 쓸 값에 맞추고 BLB는 그 반대로 설정합니다. 아직 WL이 low라서 Q는 그대로입니다.')) :
        phase===1 ? (read ?
          t(drop+' starts to discharge. The sense amplifier reads '+stored+' from the small voltage difference. Q stays at '+stored+'.',
            drop+' 쪽 전압만 조금 내려갑니다. Sense amplifier는 BL과 BLB의 전압 차이로 '+stored+'을 읽습니다. Q는 그대로입니다.') :
          (frames[0].q===stored ?
            t('The driver reinforces the existing state. Neither storage node needs to switch.',
              '이미 같은 값이 저장돼 있어서 WL을 high로 바꿔도 Q와 QB의 값은 바뀌지 않습니다.') :
            t((stored?'BLB pulls QB':'BL pulls Q')+' low. Feedback switches the cell to Q = '+stored+'.',
              (stored?'BLB가 QB를':'BL이 Q를')+' low로 끌어내립니다. 두 inverter의 feedback으로 Q가 '+stored+(stored?'로':'으로')+' 바뀝니다.'))) :
        t('WL is low again. The bitline pair is precharged for the next access. Feedback holds Q = '+stored+'.',
          'WL이 low가 되면 두 access transistor가 꺼집니다. BL과 BLB를 다시 precharge해도 Q는 '+stored+(stored?'로':'으로')+' 유지됩니다.');

      Object.assign(root.dataset,{stored,...frame});
      root.querySelector('.mr-cell-summary').textContent = result+'   |   VDD = '+volts(1);
      root.querySelector('.mr-cell-panels').innerHTML = circuit(frame)+timing(frames,phases,phase);
      root.querySelectorAll('[data-phase]').forEach((b,i)=>{
        b.textContent = (i+1)+'. '+phases[i];
        b.setAttribute('aria-pressed',String(phase===i));
      });
      const info = root.querySelector('.mr-info');
      info.innerHTML = '<span class="visually-hidden">'+result+', '+phases[phase]+
        ', WL '+frame.wl+', BL '+frame.bl+', BLB '+frame.blb+', Q '+frame.q+', QB '+(1-frame.q)+'. </span>'+note;
    }
    root.addEventListener('click',event=>{
      const button = event.target.closest('button');
      if (!button) return;
      if (button.dataset.phase!==undefined) phase = Number(button.dataset.phase);
      else {
        const action = button.dataset.action;
        op = action==='reset'?'read':action;
        frames = snapshots(action==='reset'?1:frames[2].q,op);
        phase = 1;
      }
      draw();
    });
    draw();
    const fallback = root.previousElementSibling;
    if (fallback?.matches('p') && fallback.querySelector('img[src*="memory-repair/02.svg"]')) fallback.hidden = true;
    root.hidden = false;
  }
  document.querySelectorAll('#repair-sram').forEach(mount);
})();
