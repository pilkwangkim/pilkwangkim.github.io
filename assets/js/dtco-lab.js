/* Only local, pre-authored functions supply SVG. User controls are bounded numbers. */
(() => {
  'use strict';
  for (const root of document.querySelectorAll('[data-dtco]')) {
    const def=window.dtcoModels?.[root.dataset.dtco];
    if (!def) continue;
    const ko=root.dataset.language==='ko', data={}, inputs=[],sliders=new Map();
    const controls=root.querySelector('.dtco-controls');
    const charts=root.querySelector('.dtco-charts'), out=root.querySelector('output');
    const note=root.querySelector('.dtco-note');
    function el(parent,tag,cls,txt) {
      const elem=document.createElement(tag);
      elem.className=cls; elem.textContent=txt||''; parent.append(elem);return elem;
    }
    const lang=ko?1:0;
    const box=el(root,'div','dtco-guide');
    root.insertBefore(box,root.querySelector('.dtco-desk'));
    el(box,'p','',def.question[lang]);
    const choices=el(box,'div','dtco-tools');
    choices.setAttribute('role','group');
    choices.setAttribute('aria-label',ko?'조건 비교':'Compare cases');
    const scenes=def.cases.map(({label,inputs:values})=>{
      const choose=el(choices,'button','',label[lang]);
      choose.type='button';
      choose.onclick=()=>{inputs.forEach(f=>f(values));render();};
      return {choose,values};
    });
    let pinned=null,linear=false;
    function draw(target,plots) {
      target.innerHTML=plots.join('');
      for (const graph of target.children) {
        graph.setAttribute('role','img');
        graph.setAttribute('aria-label',[...new Set([...graph.querySelectorAll('text')].map(e=>e.textContent))].join(', '));
      }
    }
    function render() {
      for (const {choose,values} of scenes)
        choose.setAttribute('aria-pressed',String(Object.keys(values).every(k=>data[k]===values[k])));
      const r=def.render(data,ko,linear);
      // A flat drain waveform has no timing offset. Identical ramps put
      // zero voltage across Cgd. Preserve the setting for the next change.
      for(const [key,{input,hint}] of sliders) {
        input.disabled=key===r.inactive;
        hint.hidden=!input.disabled;
        if(input.disabled)input.setAttribute('aria-describedby',hint.id);
        else input.removeAttribute('aria-describedby');
      }
      draw(charts,r.charts);
      out.textContent=r.readout;
      note.textContent=r.note||'';
    }
    for(const [key,en,kr,lo,hi,step,initial,unit=''] of def.controls) {
      const label=el(controls,'label','dtco-control');
      const legend=el(label,'span','dtco-label');
      el(legend,'span','',ko?kr:en);
      const value=el(legend,'b','');
      const input=el(label,'input','');
      Object.assign(input,{type:'range', min:lo,max:hi,step,value:initial});
      input.setAttribute('aria-label',ko?kr:en);
      const hint=el(label,'span','dtco-inactive');
      hint.id=root.id+'-inactive-'+key;
      hint.hidden=true;
      if(key==='d')hint.textContent=ko?'Drain 전압이 일정합니다.':'No drain transition';
      if(key==='k')hint.textContent=ko?'두 전압이 같습니다.':'Gate and drain track';
      sliders.set(key,{input,hint});
      const update=()=>{
        data[key]=Number(input.value);
        value.textContent=data[key]+(unit?' '+unit:'');
        input.setAttribute('aria-valuetext',value.textContent);
      };
      update();
      input.addEventListener('input',()=>{update();render();});
      inputs.push(values=>{input.value=values?.[key]??initial;update();});
    }
    // A scale change is always deliberate. It applies to both traces and
    // the saved comparison, never as a side effect of moving a slider.
    function setScale(value) {
      linear=value;
      scale.setAttribute('aria-pressed',String(linear));
      if(pinned)draw(snapshot.querySelector('.dtco-charts'),def.render(pinned,ko,linear).charts);
    }
    let scale;
    if(def.linearOption){
      scale=el(el(controls,'div','dtco-tools'),'button','',def.linearOption[lang]);
      scale.type='button';
      scale.onclick=()=>{setScale(!linear);render();};
      setScale(false);
    }
    const buttons=el(controls,'div','dtco-tools');
    const reset=el(buttons,'button','',ko?'초기화':'Reset');
    const pin=el(buttons,'button','',ko?'비교용으로 저장':'Pin for comparison');
    const snapshot=el(root,'div','dtco-snapshot');
    snapshot.hidden=true;
    reset.type=pin.type='button';
    reset.onclick=()=>{inputs.forEach(f=>f());if(scale)setScale(false);render();};
    pin.setAttribute('aria-pressed','false');
    pin.onclick=()=>{
      snapshot.hidden=!snapshot.hidden;
      pinned=snapshot.hidden?null:{...data};
      snapshot.replaceChildren();
      if (!snapshot.hidden) {
        el(snapshot,'b','',ko?'저장한 조건':'Pinned case');
        el(snapshot,'p','',[...controls.querySelectorAll('.dtco-label')].map(n=>n.firstChild.textContent+': '+n.lastChild.textContent).join(', '));
        snapshot.append(charts.cloneNode(true));
        el(snapshot,'p','',out.textContent);
        if(note.textContent)el(snapshot,'p','',note.textContent);
      }
      pin.textContent=snapshot.hidden?(ko?'비교용으로 저장':'Pin for comparison'):(ko?'비교 종료':'Remove comparison');
      pin.setAttribute('aria-pressed',String(!snapshot.hidden));
    };
    render();
    root.dataset.ready='true';
  }
})();
