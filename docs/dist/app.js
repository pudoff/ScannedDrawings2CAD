'use strict';
(() => {
  const content = window.DEFENSE_CONTENT;
  const hypotheses = window.DEFENSE_HYPOTHESES;
  const $ = id => document.getElementById(id);
  const escape = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const stages = new Map(content.pipeline.map(stage => [stage.id, stage]));
  const type = id => id === 'ocr' ? 'neural' : ['roles','assembly','annotations'].includes(id) ? 'domain' : 'library';
  const kind = {neural:'Распознавание текста',domain:'Предметная логика',library:'Компоненты конвейера'};
  function card(id) {
    const stage = stages.get(id);
    return `<button type="button" class="step ${type(id)}" data-step="${id}" id="step-${id}" aria-haspopup="dialog"><span class="step-type">${escape(kind[type(id)])}</span><strong>${escape(stage.title)}</strong><small>${escape(stage.component)}</small></button>`;
  }
  [['flow-input',['intake','preprocess']],['flow-branches',['geometry','ocr']],['flow-assembly',['roles','assembly','annotations']],['flow-output',['dxf','qa','review']]].forEach(([id, items]) => {$(id).innerHTML = items.map(card).join('');});

  function details(stage, modal = false) {
    return `<span class="eyebrow">${escape(stage.component)}</span><h3${modal ? ' id="dialog-title"' : ''}>${escape(stage.title)}</h3><p>${escape(stage.summary)}</p><p class="step-detail-input"><strong>На входе:</strong> ${escape(stage.input)}</p><ol>${stage.steps.map(s => `<li>${escape(s)}</li>`).join('')}</ol><p class="step-detail-output"><strong>На выходе:</strong> ${escape(stage.output)}</p><p class="step-detail-note">${escape(stage.note)}</p>`;
  }
  const preview = $('step-preview'), dialog = $('step-dialog');
  let showTimer, hideTimer, previewTarget;
  function hidePreview() {clearTimeout(showTimer);clearTimeout(hideTimer);preview.hidden = true;previewTarget?.removeAttribute('aria-describedby');previewTarget = null;}
  function showPreview(button) {
    if (dialog.open || matchMedia('(max-width: 600px)').matches) return;
    clearTimeout(hideTimer);
    previewTarget?.removeAttribute('aria-describedby');previewTarget = button;
    preview.innerHTML = details(stages.get(button.dataset.step));
    preview.hidden = false;
    button.setAttribute('aria-describedby','step-preview');
    const box = button.getBoundingClientRect();
    const width = preview.offsetWidth, height = preview.offsetHeight;
    let left = box.right + 14;
    if (left + width > innerWidth - 16) left = box.left - width - 14;
    left = Math.max(16, Math.min(innerWidth - width - 16, left));
    preview.style.left = `${left}px`;
    preview.style.top = `${Math.max(16,Math.min(innerHeight-height-16,box.top-15))}px`;
  }
  function scheduleHide() {clearTimeout(showTimer);hideTimer=setTimeout(hidePreview,180);}
  document.querySelectorAll('[data-step]').forEach(button => {
    button.addEventListener('pointerenter', event => {if(event.pointerType === 'touch') return;clearTimeout(showTimer);clearTimeout(hideTimer);showTimer=setTimeout(()=>showPreview(button),220);});
    button.addEventListener('pointerleave',scheduleHide);
    button.addEventListener('focus',()=>showPreview(button));
    button.addEventListener('blur',scheduleHide);
    button.addEventListener('click',()=>{hidePreview();$('dialog-content').innerHTML=details(stages.get(button.dataset.step),true);dialog.showModal();});
  });
  preview.addEventListener('pointerenter',()=>clearTimeout(hideTimer));
  preview.addEventListener('pointerleave',scheduleHide);
  $('close-dialog').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('click',event=>{const r=dialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dialog.close();});
  document.addEventListener('keydown',event=>{if(event.key==='Escape')hidePreview();});
  addEventListener('scroll',()=>{preview.hidden=true;previewTarget?.removeAttribute('aria-describedby');previewTarget=null;},{passive:true});

  $('libraries').innerHTML = content.libraries.map(lib=>`<div class="library-row"><strong>${escape(lib.name)}</strong><span class="library-stage">${escape(lib.stage)}</span><p>${escape(lib.description)}</p></div>`).join('');
  function algorithm(item) {
    return `<article class="panel algorithm" id="algorithm-${item.id}"><div><span class="component">${escape(item.component)}</span><h3>${escape(item.title)}</h3><p class="intro">${escape(item.intro)}</p></div><div><ol>${item.steps.map(s=>`<li>${escape(s)}</li>`).join('')}</ol><p class="result"><strong>Результат.</strong> ${escape(item.result)}</p><p class="caveat">${escape(item.caveat)}</p></div></article>`;
  }
  $('pixel-algorithm').innerHTML=algorithm(content.algorithms.find(a=>a.id==='pixels'));
  $('pixel-algorithm').style.marginTop='28px';
  $('object-algorithms').innerHTML=content.algorithms.filter(a=>a.id!=='pixels').map(algorithm).join('');

  function filterHypotheses(filter) {
    const shown=hypotheses.filter(item=>filter==='all'||item.status===filter);
    $('hypotheses').innerHTML=shown.map(item=>`<tr><td><strong>${escape(item.name)}</strong><span class="status ${item.status}">${escape(item.label)}</span></td><td>${escape(item.question)}</td><td><span class="result-metric">${escape(item.metric)}</span>${escape(item.decision)}</td></tr>`).join('');
    $('hypothesis-count').textContent=`Показано ${shown.length} из ${hypotheses.length}`;
    document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.filter===filter)));
  }
  document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>filterHypotheses(button.dataset.filter)));
  filterHypotheses('all');
  $('research-notes').innerHTML='<p><strong>Как читать числа.</strong> Опыты проведены на разных контрольных наборах и с разными критериями. 28/49, 2/20 и показатели OCR нельзя складывать в единую оценку точности сервиса. Частичная разметка не даёт точности всего листа.</p><p><strong>Почему VLM пока не в основном конвейере.</strong> Для текста и таблиц найденный выигрыш сопровождался новыми ошибками. Для геометрии реальная оценка ещё не проведена. Нужны привязка к исходным штрихам и проверка параметров, чтобы предложение модели стало допустимым CAD-объектом.</p><p><strong>RapidOCR и PaddleOCR.</strong> В выбранном решении RapidOCR запускает модели семейства PaddleOCR в формате ONNX. Сравнение касается моделей, настроек и способа обработки; это не выбор между двумя полностью независимыми технологиями.</p>';

  function drawConnections() {
    const graph=$('pipeline-graph'), svg=$('connections'), parent=graph.getBoundingClientRect();
    svg.setAttribute('viewBox',`0 0 ${parent.width} ${parent.height}`);
    const box=id=>{const r=$(`step-${id}`).getBoundingClientRect();return {x:r.x-parent.x,y:r.y-parent.y,w:r.width,h:r.height};};
    const edges=[['intake','preprocess'],['preprocess','geometry'],['preprocess','ocr'],['geometry','roles'],['ocr','roles'],['roles','assembly'],['assembly','annotations'],['ocr','annotations'],['annotations','dxf'],['dxf','qa'],['qa','review']];
    const mobile=matchMedia('(max-width: 600px)').matches;
    svg.querySelector('g').innerHTML=edges.map(([from,to])=>{
      const a=box(from), b=box(to);let d;
      if(Math.abs(a.y-b.y)<3 && !mobile) d=`M${a.x+a.w+3},${a.y+a.h/2} L${b.x-7},${b.y+b.h/2}`;
      else if(mobile && b.y>a.y+a.h+60){const lane=parent.width-5;d=`M${a.x+a.w-10},${a.y+a.h} C${lane},${a.y+a.h+10} ${lane},${b.y-10} ${b.x+b.w-10},${b.y-4}`;}
      else{const x1=a.x+a.w/2,y1=a.y+a.h+3,x2=b.x+b.w/2,y2=b.y-6,mid=(y1+y2)/2;d=`M${x1},${y1} C${x1},${mid} ${x2},${mid} ${x2},${y2}`;}
      return `<path d="${d}"/>`;
    }).join('');
  }
  new ResizeObserver(drawConnections).observe($('pipeline-graph'));
  document.fonts.ready.then(drawConnections);
  addEventListener('resize',()=>{hidePreview();drawConnections();});
  const sections=[...document.querySelectorAll('main>.section')];
  let framePending=false;
  function position() {
    const max=document.documentElement.scrollHeight-innerHeight;
    $('reading-progress').style.width=`${max>0?Math.min(100,scrollY/max*100):0}%`;
    let active=sections[0].id;
    sections.forEach(section=>{if(section.getBoundingClientRect().top<innerHeight*.38)active=section.id;});
    document.querySelectorAll('.topbar nav a').forEach(link=>{if(link.hash==='#'+active)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');});
    framePending=false;
  }
  addEventListener('scroll',()=>{if(!framePending){framePending=true;requestAnimationFrame(position);}},{passive:true});position();
  const printable=document.createElement('section');printable.className='print-details';
  printable.innerHTML='<h2>Подробности этапов конвейера</h2>'+content.pipeline.map(stage=>`<article>${details(stage)}</article>`).join('');
  $('pipeline').append(printable);
  let previousFilter='all';
  addEventListener('beforeprint',()=>{previousFilter=document.querySelector('[data-filter][aria-pressed=true]').dataset.filter;filterHypotheses('all');hidePreview();dialog.close();drawConnections();});
  addEventListener('afterprint',()=>{filterHypotheses(previousFilter);drawConnections();});
  $('print-page').addEventListener('click',()=>print());
})();
