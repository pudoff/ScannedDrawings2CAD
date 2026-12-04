import {createCanvas} from './cad-editor-canvas.js';
import {add, annotationFromSelection, dimensionAnchors, dimensionTools, dist, followDimension, frameFromSelection,
  fromPoints, geometryMeasures, geometryTools, joinLines, labels, measurement, nativePreviewRequired, preview, propertyLabels,
  splitEntity, tools, translated, withHandle} from './cad-editor-shapes.js';

const $ = id => document.getElementById(id);
const styleKeys = ['layer', 'linetype', 'lineweight', 'linetype_scale'];
const later = (a, b) => JSON.stringify(a) !== JSON.stringify(b);
const subset = (obj, keys) => Object.fromEntries(keys.map(key => [key, obj[key]]));
const typesToCopy = new Set([...Object.keys(geometryTools), 'DIMENSION', 'ARC_DIMENSION']);
const status = $('cad-status');

function element(tag, label) {
  const node = document.createElement(tag);
  if (label !== undefined) node.textContent = label;
  return node;
}

function options(select, values, choice) {
  select.replaceChildren(...values.map(([value, label]) => new Option(label, value)));
  if (choice !== undefined) select.value = choice;
}

function uuid() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  const hex = Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
  return [hex.slice(0,8), hex.slice(8,12), hex.slice(12,16), hex.slice(16,20), hex.slice(20)].join('-');
}

export function createCadEditor({request, current}) {
  const modal = $('cad-editor');
  const entry = element('button', 'Редактировать чертёж');
  entry.id = 'edit-cad';
  entry.type = 'button';
  entry.className = 'button';
  $('download-dxf').after(entry);
  options($('cad-geometry'), [['', 'Создать…'], ...Object.entries(geometryTools).map(([id, [name]]) => [id, name])]);
  options($('cad-dimension'), [['', 'Создать…'], ...Object.entries(dimensionTools).map(([id, [name]]) => [id, name])]);
  let route, drawing, controller, rasterUrl, downloadUrl, context, pendingSave;
  let entities = new Map(), base = new Map(), selected = new Set(), stack = [], redo = [];
  let shape, points = [], anchorSource, tool = 'select', serial = 0, localId = 0, offset = 0, hand = false, busy = false;
  let fieldReaders = new Map(), propertiesDirty = false;
  let previewTimer, previewController, previewPromise, previewGeneration = 0, previewPending = false, previewError = false;
  const view = createCanvas($('cad-canvas'), {point: addPoint, pick, box, move, handle,
    coords: p => { $('cad-pointer').textContent = 'X ' + p[0].toFixed(2) + '   Y ' + p[1].toFixed(2); }});

  function refresh() {
    entry.disabled = !current().ready;
  }

  function message(value, error = false) {
    status.textContent = value;
    status.dataset.error = String(error);
  }

  function setBusy(value) {
    busy = value;
    modal.querySelector('.cad-bar').inert = value;
    modal.querySelector('.cad-workarea').inert = value;
    $('cad-reviewed').disabled = value;
    $('cad-close').disabled = value;
    update();
  }

  function update({properties = false, list = false} = {}) {
    $('cad-save').disabled = busy || !drawing || !!shape || points.length > 0 || previewPending || previewError;
    $('cad-download').disabled = busy;
    $('cad-download-windows').disabled = busy;
    $('cad-undo').disabled = busy || !stack.length;
    $('cad-redo').disabled = busy || !redo.length;
    $('cad-pointer').hidden = !drawing;
    $('cad-canvas').dataset.tool = hand ? 'pan' : tool;
    const command = tools[tool];
    const hints = {select: 'Выберите объект. Shift добавляет к выбору, Alt перебирает перекрытия.',
      pan: 'Перетащите лист. Колесо меняет масштаб.',
      move: 'Выберите объект или группу и перетащите.'};
    const nextPoint = command && command[1][command[2] ? 0 : points.length];
    $('cad-tool-hint').textContent = shape ? 'Заполните свойства и примените. Esc отменяет создание.'
      : (command ? command[0] + ' · ' + nextPoint + (command[2] ? ' ' + (points.length + 1) : '') : hints[tool]);
    $('cad-point-form').hidden = !drawing || !command || !!shape;
    $('cad-finish-shape').hidden = !command?.[2] || !!shape || points.length < command[2];
    view.update(drawing ? {entities, selected, layers: drawing.layers, linetypes: drawing.linetypes,
      linetypeScale: drawing.linetype_scale, tool, points,
      hidden: $('cad-hidden').checked, layer: $('cad-layer-filter').value, source: $('cad-source').checked,
      opacity: Number($('cad-opacity').value)/100, snap: $('cad-snap').checked, ortho: $('cad-ortho').checked,
      hand, busy, draft: !!shape} : null);
    if (properties) renderProperties();
    if (list) renderList();
  }

  function configure(result, raster, {resetView = true} = {}) {
    cancelNativePreview();
    drawing = result;
    base = new Map(result.entities.map(e => [e.id, e]));
    entities = new Map(base);
    selected = new Set();
    stack = [];
    redo = [];
    shape = null;
    points = [];
    offset = 0;
    $('cad-suggestions').disabled = false;
    $('cad-suggestions').hidden = !result.has_suggestions || !result.dxf_to_source;
    $('cad-suggestion-list').replaceChildren();
    $('cad-source').disabled = !result.dxf_to_source;
    $('cad-opacity').disabled = !result.dxf_to_source;
    const unit = !result.units ? 'единицы DXF без подтверждённого масштаба'
      : new Map([[1, 'дюймы'], [2, 'футы'], [4, 'мм'], [5, 'см'], [6, 'м']]).get(result.units) || 'единицы DXF ' + result.units;
    $('cad-context').textContent = 'Версия ' + context.version + ' · лист ' + (context.page + 1) + ' · ' + unit +
      (result.revision_id ? ' · исправленная ревизия' : '') +
      (!result.dxf_to_source ? ' · без совмещения со сканом' : '');
    if (resetView) view.start(result, raster);
    refreshLayers();
    changeTool('select');
  }

  async function open() {
    context = current();
    if (!context.ready || modal.open) return;
    const jobPath = '/v1/jobs/' + encodeURIComponent(context.jobId) + '/versions/' + context.version;
    route = jobPath + '/pages/' + context.page + '/cad-editor';
    const epoch = ++serial;
    controller = new AbortController();
    const signal = controller.signal;
    drawing = pendingSave = downloadUrl = null;
    localId = 0;
    hand = false;
    $('cad-reviewed').checked = $('cad-hidden').checked = false;
    $('cad-download').hidden = true;
    $('cad-download-windows').hidden = true;
    $('cad-context').textContent = 'Подготавливаем лист…';
    $('cad-object-search').value = '';
    message('');
    modal.showModal();
    setBusy(true);
    try {
      const result = await request(route, {signal});
      let raster = null;
      if (result.dxf_to_source) {
        const source = await request(jobPath + '/artifacts/' + result.source_id, {signal}, true);
        if (epoch !== serial) return;
        rasterUrl = URL.createObjectURL(source);
        raster = new Image();
        raster.src = rasterUrl;
        await raster.decode();
      }
      if (epoch !== serial) return;
      configure(result, raster);
      if (result.revision_id) {
        downloadUrl = route + '/' + result.revision_id + '/download';
        $('cad-download').hidden = false;
        $('cad-download-windows').hidden = false;
      }
    } catch (error) {
      if (epoch === serial) message(error.message, true);
    } finally {
      if (epoch === serial) setBusy(false);
    }
  }

  function shutdown(event) {
    event?.preventDefault();
    if (busy) return;
    if ((stack.length || shape || points.length || propertiesDirty) &&
        !window.confirm('Закрыть редактор и удалить несохранённые правки?')) return;
    serial++;
    cancelNativePreview();
    controller?.abort();
    if (rasterUrl) URL.revokeObjectURL(rasterUrl);
    rasterUrl = null;
    drawing = null;
    view.update(null);
    modal.close();
    entry.focus({preventScroll: true});
  }

  function refreshLayers() {
    const filter = $('cad-layer-filter');
    const current = filter.value;
    const values = Object.entries(drawing.layers).map(([id, style]) => [id, style.label]);
    options(filter, [['', 'Все слои'], ...values], drawing.layers[current] ? current : '');
    options($('cad-layer'), [...values, ['__new__', 'Создать слой…']]);
    options($('cad-linetype'), Object.entries(drawing.linetypes).map(([id, style]) => [id, style.label]));
    options($('cad-weight'), drawing.lineweights.map(weight => [weight, weight < 0 ?
      ({'-1': 'По слою', '-2': 'По блоку', '-3': 'По умолчанию'}[weight]) : (weight/100).toFixed(2) + ' мм']));
  }

  function changeTool(next, useSelected = false) {
    tool = next;
    shape = null;
    points = useSelected && selected.size === 1 ? dimensionAnchors(next, selection()[0]) : [];
    anchorSource = points.length ? selection()[0].id : null;
    $('cad-geometry').value = next in geometryTools ? next : '';
    $('cad-dimension').value = next in dimensionTools ? next : '';
    for (const b of modal.querySelectorAll('[data-cad-tool]')) b.setAttribute('aria-pressed', b.dataset.cadTool === next);
    update({properties: true, list: true});
  }

  function pick(id, shift) {
    shape = null;
    if (!shift) selected = new Set();
    if (id && selected.has(id)) selected.delete(id);
    else if (id) selected.add(id);
    update({properties: true, list: true});
  }

  function box(ids, shift) {
    selected = new Set(shift ? [...selected, ...ids] : ids);
    update({properties: true, list: true});
  }

  function record(changes, selection) {
    const adjusted = new Map(changes);
    for (const current of entities.values()) {
      const row = adjusted.has(current.id) ? adjusted.get(current.id) : current;
      if (!row?.props.source || !adjusted.has(row.props.source)) continue;
      const linked = followDimension(row, adjusted.get(row.props.source));
      if (later(linked.props, row.props)) adjusted.set(row.id, linked);
    }
    changes = [...adjusted].filter(([id, next]) => entities.get(id) !== next).map(([id, next]) => {
      const current = entities.get(id);
      if (current && next && (current.layer !== next.layer || later(current.props, next.props))) {
        return [id, {...next, role_confirmed: false, confirm_role: false}];
      }
      return [id, next];
    });
    if (!changes.length) return;
    const previous = changes.map(([id]) => [id, entities.get(id)]);
    stack.push({previous, changes, selected: [...selected], selection});
    redo = [];
    message('');
    apply(changes, selection);
  }

  function apply(changes, selection) {
    entities = new Map(entities);
    for (const [id, next] of changes) {
      if (next) entities.set(id, next);
      else entities.delete(id);
    }
    selected = new Set(selection);
    queueNativePreview();
    update({properties: true, list: true});
  }

  function cancelNativePreview() {
    previewGeneration++;
    clearTimeout(previewTimer);
    previewTimer = previewPromise = null;
    previewController?.abort();
    previewController = null;
    previewPending = previewError = false;
    modal.dataset.preview = 'ready';
  }

  function queueNativePreview() {
    cancelNativePreview();
    if (!drawing || !operations().length || ![...entities.values()].some(nativePreviewRequired)) {
      message('');
      return;
    }
    previewPending = true;
    modal.dataset.preview = 'pending';
    message('Уточняем предпросмотр размеров и кривых…');
    previewTimer = setTimeout(() => { previewTimer = null; previewPromise = renderNativePreview(); }, 120);
  }

  async function renderNativePreview() {
    const generation = previewGeneration, epoch = serial, parent = drawing.revision_id;
    const payload = {parent, manifest_sha: drawing.manifest_sha, base_dxf_sha: drawing.base_dxf_sha,
      operations: operations()};
    previewController = new AbortController();
    const valid = () => generation === previewGeneration && epoch === serial && !!drawing;
    try {
      const result = await request(route + '/preview', {method: 'POST', signal: previewController.signal,
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
      if (!valid()) return false;
      if (result.parent !== parent) throw new Error('Лист уже изменён. Откройте редактор заново.');
      const paths = new Map(result.entities.map(row => [row.id, row.paths]));
      if ([...entities.values()].some(row => nativePreviewRequired(row) && !paths.has(row.id))) {
        throw new Error('Предпросмотр размеров и кривых неполон. Повторите правку или отмените её.');
      }
      entities = new Map([...entities].map(([id, row]) => [id, paths.has(id) ? {...row, paths: paths.get(id)} : row]));
      previewPending = previewError = false;
      modal.dataset.preview = 'ready';
      message('');
      update();
      return true;
    } catch (error) {
      if (valid()) {
        previewPending = false;
        previewError = true;
        modal.dataset.preview = 'error';
        message(error.message, true);
        update();
      }
      return false;
    }
  }

  async function finishNativePreview() {
    if (previewTimer) {
      clearTimeout(previewTimer);
      previewTimer = null;
      previewPromise = renderNativePreview();
    }
    return previewPending ? await previewPromise : !previewError;
  }

  function traverseHistory(isRedo) {
    const step = (isRedo ? redo : stack).pop();
    if (!step) return;
    (isRedo ? stack : redo).push(step);
    changeTool('select');
    apply(isRedo ? step.changes : step.previous, isRedo ? step.selection : step.selected);
  }

  function addPoint(p) {
    if (!tools[tool] || shape) return;
    if (points.length >= 2000 || points.length && dist(points.at(-1), p) < 1e-9) return;
    points.push(p);
    if (!tools[tool][2] && points.length === tools[tool][1].length) {
      finishShape();
    } else {
      update();
    }
  }

  function finishShape() {
    try {
      shape = fromPoints(tool, points, view.scale());
      if (anchorSource && shape.props.kind) shape.props.source = anchorSource;
      if (Object.values(shape.props).some(value => typeof value === 'number' && !Number.isFinite(value))) {
        throw new Error('Проверьте выбранные точки.');
      }
      selected = new Set();
      points = [];
      if (Object.hasOwn(shape.props, 'text') && !shape.props.kind) {
        update({properties: true});
        $('cad-prop-text').focus();
      } else {
        insertMany([shape]);
      }
    } catch (error) {
      points.pop();
      message(error.message, true);
      update();
    }
  }

  function insertMany(items, deletions = []) {
    const changes = items.map(next => {
      const id = 'new-' + ++localId;
      const entity = {...next, id, role_eligible: drawing.role_types.includes(next.type),
        role_confirmed: false, confirm_role: false};
      if (entity.props.kind) {
        const factor = ['linear', 'aligned', 'radius', 'diameter'].includes(entity.props.kind) ? {factor: 1} : {};
        const height = Math.min(14, Math.max(.5, dist(entity.props.a, entity.props.b)*.08));
        entity.props = {...factor, text_height: height, arrow_size: height*.8, ...entity.props};
      }
      return [id, {...entity, paths: preview(entity)}];
    });
    const selection = changes.map(([id]) => id);
    changeTool('select');
    record([...deletions.map(id => [id, undefined]), ...changes], selection);
  }

  function move(delta) {
    const changes = [...selected].filter(id => Object.keys(entities.get(id).props).some(key =>
      Array.isArray(entities.get(id).props[key]))).map(id => {
      const entity = entities.get(id);
      const moved = entity.props.source ? withHandle(entity, {field: 'position'}, add(entity.props.position, delta))
        : translated(entity, delta);
      return [id, moved];
    });
    record(changes, [...selected]);
  }

  function handle(id, handle, point) {
    const previous = entities.get(id);
    const next = withHandle(previous, handle, point);
    if (later(previous.props, next.props)) record([[id, next]], [id]);
  }

  function selection() {
    return [...selected].map(id => entities.get(id)).filter(Boolean);
  }

  function renderProperties() {
    const rows = selection();
    const chosen = shape || rows[0];
    $('cad-selection-actions').hidden = !rows.length || !!shape;
    $('cad-copy').disabled = !rows.length || rows.some(e => !typesToCopy.has(e.type) || !Object.keys(e.props).length);
    $('cad-split').disabled = rows.length !== 1 || !['LINE', 'LWPOLYLINE'].includes(chosen.type) || !Object.keys(chosen.props).length;
    $('cad-join').disabled = rows.length < 2 || rows.some(e => e.type !== 'LINE');
    $('cad-make-frame').hidden = !frameFromSelection(rows);
    const confirmRole = $('cad-confirm-role');
    const confirmable = rows.filter(e => e.role_eligible && drawing.role_layers.includes(e.layer));
    confirmRole.hidden = !confirmable.length;
    confirmRole.disabled = confirmable.every(e => e.role_confirmed || e.confirm_role);
    confirmRole.textContent = confirmRole.disabled ? 'Роль подтверждена' : 'Подтвердить роль';
    const annotation = annotationFromSelection(rows);
    $('cad-combine-dimension').hidden = !annotation;
    const names = {angular: 'Собрать угловой размер', linear: 'Собрать линейный размер',
      radius: 'Собрать радиус', diameter: 'Собрать диаметр', arc_length: 'Собрать длину дуги'};
    $('cad-combine-dimension').textContent = names[annotation?.entity.props.kind] || 'Собрать выноску с текстом';
    $('cad-properties').hidden = !chosen;
    $('cad-selection-title').textContent = shape ? 'Новый объект' : 'Свойства';
    $('cad-selection-info').textContent = chosen ? (labels[chosen.type] || chosen.type) +
      (shape ? '' : rows.length > 1 ? ' · выбрано ' + rows.length : ' · ' + chosen.id) : 'Выберите объект на чертеже.';
    $('cad-custom-wrap').hidden = true;
    $('cad-custom').required = false;
    fieldReaders = new Map();
    propertiesDirty = false;
    if (!chosen) return;
    for (const [id, key] of [['cad-layer', 'layer'], ['cad-linetype', 'linetype'], ['cad-weight', 'lineweight']]) {
      const select = $(id);
      select.querySelector('option[value="__mixed__"]')?.remove();
      if (!shape && rows.some(row => row[key] !== chosen[key])) select.add(new Option('Разные значения', '__mixed__'), 0);
      select.value = select.querySelector('option[value="__mixed__"]') ? '__mixed__' : String(chosen[key]);
    }
    const scale = $('cad-linetype-scale');
    const linetypeScale = chosen.linetype_scale ?? 1;
    scale.value = rows.some(row => (row.linetype_scale ?? 1) !== linetypeScale) ? '' : linetypeScale;
    scale.placeholder = scale.value ? '' : 'Разные значения';
    $('cad-fields').replaceChildren();
    if (!shape && rows.length !== 1) return;
    for (const [key, value] of Object.entries(chosen.props)) {
      if (key !== 'kind' && key !== 'source' && key !== 'text_layout' && key !== 'hatch_layout') {
        renderField(key, value, !!chosen.props.kind);
      }
    }
    if (chosen.props.kind) {
      const automatic = element('button', 'Подставлять измерение');
      automatic.type = 'button';
      automatic.id = 'cad-use-measurement';
      automatic.onclick = () => {
        $('cad-prop-text').value = '<>';
        propertiesDirty = true;
        $('cad-prop-text').focus();
      };
      const value = element('output', 'Измерение по геометрии ' + measurement(chosen));
      value.id = 'cad-measurement';
      $('cad-fields').append(value, automatic);
      if (chosen.props.source) {
        const linked = element('output', 'Опоры связаны с объектом ' + chosen.props.source);
        linked.id = 'cad-dimension-link';
        const detach = element('button', 'Отвязать опоры');
        detach.type = 'button';
        detach.onclick = () => record([[chosen.id, {...chosen, props: {...chosen.props, source: null}}]], [chosen.id]);
        $('cad-fields').append(linked, detach);
      }
    } else {
      for (const [label, number] of geometryMeasures(chosen)) {
        $('cad-fields').append(element('output', label + ' ' + Number(number.toFixed(3))));
      }
    }
  }

  function numeric(value, id) {
    const input = document.createElement('input');
    input.type = 'number';
    input.step = 'any';
    input.required = true;
    input.id = id;
    input.value = Number(value.toFixed(10));
    return input;
  }

  function renderField(key, value, isDimension) {
    const id = 'cad-prop-' + key, name = propertyLabels[key] || key, container = $('cad-fields');
    const label = element('label', name);
    let input, read;
    if (key === 'vertices' || key === 'boundaries') {
      input = element('textarea');
      input.rows = 3;
      input.required = true;
      const write = loop => loop.map(row => row.map(p => Number(p.toFixed(10))).join(' ')).join('\n');
      const parse = loop => loop.trim().split(/\n+/).map(line => line.trim().split(/[\s,;]+/).map(Number));
      input.value = key === 'boundaries' ? value.map(write).join('\n\n') : write(value);
      input.title = key === 'boundaries' ? 'Одна вершина на строку: X Y bulge. Разделите контуры пустой строкой.'
        : 'Одна вершина на строку: X Y. Для полилинии доступны также начальная ширина, конечная ширина и bulge.';
      read = () => key === 'boundaries' ? input.value.trim().split(/\n[ \t]*\n+/).map(parse) : parse(input.value);
    } else if (key === 'text') {
      input = element('textarea');
      input.rows = 2;
      input.maxLength = 2000;
      input.value = value;
      read = () => input.value;
      if (isDimension) {
        label.textContent = 'Надпись размера';
        input.title = '<> подставляет измерение по геометрии. Можно добавить префикс или ввести свою надпись.';
      }
    } else if (Array.isArray(value)) {
      const row = element('div');
      row.className = 'cad-point';
      row.append(element('span', name));
      const pair = value.map((v, i) => {
        const label = element('label', i ? 'Y' : 'X');
        const input = numeric(v, id + (i ? '-y' : '-x'));
        input.setAttribute('aria-label', name + (i ? ' Y' : ' X'));
        label.append(input);
        row.append(label);
        return input;
      });
      fieldReaders.set(key, () => pair.every(input => input.value === input.defaultValue) ?
        value : pair.map(input => input.valueAsNumber));
      pair.forEach(input => { input.defaultValue = input.value; });
      container.append(row);
      return;
    } else if (typeof value === 'boolean') {
      input = element('input');
      input.type = 'checkbox';
      input.checked = value;
      read = () => input.checked;
    } else {
      input = numeric(value, id);
      if (key === 'factor') input.title = 'Множитель для перевода расстояний DXF в единицы размера.';
      read = () => input.valueAsNumber;
    }
    const displayed = input.value;
    fieldReaders.set(key, () => typeof value !== 'boolean' && displayed === input.value ? value : read());
    input.id = id;
    label.append(input);
    container.append(label);
  }

  function setLayer() {
    const id = $('cad-layer').value;
    $('cad-custom-wrap').hidden = id !== '__new__';
    $('cad-custom').required = id === '__new__';
    if (id === '__mixed__' || id === '__new__') return;
    const {linetype, recommended} = drawing.layers[id];
    $('cad-linetype').value = recommended && recommended !== linetype ? recommended : 'BYLAYER';
    $('cad-weight').value = '-1';
  }

  function applyProperties() {
    const chosenLayer = $('cad-layer').value;
    const layer = chosenLayer === '__new__' ? $('cad-custom').value.trim() : chosenLayer;
    const attrs = {layer, linetype: $('cad-linetype').value, lineweight: $('cad-weight').value};
    for (const key of styleKeys) if (attrs[key] === '__mixed__') delete attrs[key];
    if (attrs.lineweight !== undefined) attrs.lineweight = Number(attrs.lineweight);
    const scale = $('cad-linetype-scale');
    if (scale.value) {
      if (!Number.isFinite(scale.valueAsNumber) || scale.valueAsNumber <= 0) {
        message('Масштаб штрихов должен быть больше нуля.', true);
        return false;
      }
      attrs.linetype_scale = scale.valueAsNumber;
    }
    if (chosenLayer === '__new__') {
      if (!layer || /[<>/\\":;?*|=]/.test(layer)) {
        message('Введите допустимое имя слоя.', true);
        return false;
      }
      drawing.layers[layer] ??= {label: layer, off: false, linetype: 'CONTINUOUS', lineweight: 25};
      refreshLayers();
    }
    const input = Object.fromEntries([...fieldReaders].map(([key, read]) => [key, read()]));
    if (Object.values(input).some(value => (Array.isArray(value) ? value.flat(Infinity) : [value])
      .some(item => typeof item === 'number' && !Number.isFinite(item)))) {
      message('Проверьте координаты и числовые параметры.', true);
      return false;
    }
    if (shape) {
      if (!input.text?.trim()) {
        message('Введите текст.', true);
        return false;
      }
      insertMany([{...shape, ...attrs, props: {...shape.props, ...input}}]);
      return true;
    }
    const changes = selection().map(row => {
      const props = {...row.props, ...input};
      if (props.source && ['a', 'b', 'c'].some(key => later(row.props[key], props[key]))) props.source = null;
      const geometryChanged = later(props, row.props);
      const styled = Object.entries(attrs).some(([key, value]) =>
        value !== (key === 'linetype_scale' ? row[key] ?? 1 : row[key]));
      if (!geometryChanged && !styled) return [row.id, row];
      const next = {...row, ...attrs, props};
      if (geometryChanged) next.paths = preview(next);
      return [row.id, next];
    });
    record(changes, [...selected]);
    propertiesDirty = false;
    return true;
  }

  function renderList() {
    if (!drawing || !$('cad-objects').open) return;
    const query = $('cad-object-search').value.trim().toLowerCase(), layer = $('cad-layer-filter').value;
    const rows = [...entities.values()].filter(e => (!layer || e.layer === layer) &&
      [e.id, e.type, labels[e.type], e.layer, drawing.layers[e.layer]?.label, e.props.text]
        .some(value => value?.toLowerCase().includes(query)));
    const size = 30;
    offset = Math.min(offset, Math.max(0, Math.ceil(rows.length / size)-1));
    $('cad-prev-list').disabled = offset === 0;
    $('cad-next-list').disabled = (offset+1)*size >= rows.length;
    $('cad-list-count').textContent = rows.length ? (offset*size+1) + '–' + Math.min((offset+1)*size, rows.length) + ' из ' + rows.length : 'Нет объектов';
    $('cad-object-list').replaceChildren(...rows.slice(offset*size, (offset+1)*size).map(e => {
      const b = element('button', (labels[e.type] || e.type) + ' · ' + e.id + (e.props.text ? ' · ' + e.props.text : ''));
      b.type = 'button';
      b.title = drawing.layers[e.layer]?.label || e.layer;
      b.setAttribute('aria-pressed', selected.has(e.id));
      b.onclick = event => {
        pick(e.id, event.shiftKey);
        const first = e.paths[0];
        if (first && !event.shiftKey) view.center(first.at || first.points?.[0]);
      };
      return b;
    }));
  }

  function operations() {
    const result = [];
    for (const id of base.keys()) if (!entities.has(id)) result.push({op: 'delete', id});
    for (const [id, next] of entities) {
      const original = base.get(id);
      if (next === original) continue;
      const confirmation = next.confirm_role ? {confirm_role: true} : {};
      if (!original) {
        result.push({op: 'add', type: next.type === 'ARC_DIMENSION' ? 'DIMENSION' : next.type, client_id: id,
          attrs: subset(next, styleKeys), props: subset(next.props, Object.keys(next.props).filter(key =>
            key !== 'text_layout' && key !== 'hatch_layout')), ...confirmation});
      } else {
        const attrs = subset(next, styleKeys.filter(key => original[key] !== next[key]));
        const props = subset(next.props, Object.keys(next.props).filter(key =>
          !(next.props.source && ['a', 'b', 'c'].includes(key)) && later(original.props[key], next.props[key])));
        if (Object.keys(attrs).length || Object.keys(props).length || next.confirm_role) {
          result.push({op: 'update', id, attrs, props, ...confirmation});
        }
      }
    }
    return result;
  }

  async function download(format = 'zip') {
    const blob = await request(downloadUrl + '?format=' + format, {}, true);
    const url = URL.createObjectURL(blob);
    const link = element('a');
    link.href = url;
    link.download = 'лист-' + (context.page+1) + '-исправленный.' + (format === 'zip' ? 'zip' : 'dxf');
    modal.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 3000);
  }

  async function save() {
    if (propertiesDirty && (!$('cad-properties').reportValidity() || !applyProperties())) return;
    setBusy(true);
    try {
      if (!await finishNativePreview()) return;
      const ops = operations();
      const reviewed = $('cad-reviewed').checked;
      if (ops.length || !downloadUrl || !drawing.shared || reviewed) {
        const payload = {manifest_sha: drawing.manifest_sha, base_dxf_sha: drawing.base_dxf_sha, parent: drawing.revision_id,
          operations: ops, reviewed};
        const key = JSON.stringify(payload);
        if (pendingSave?.key !== key) pendingSave = {key, id: uuid()};
        message('Проверяем и сохраняем DXF…');
        const result = await request(route, {method: 'PUT', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({...payload, id: pendingSave.id})});
        pendingSave = null;
        downloadUrl = result.download_url;
        $('cad-download').hidden = false;
        $('cad-download-windows').hidden = false;
        $('cad-reviewed').checked = false;
        stack = []; redo = [];
        message('DXF сохранён. Обучающая пара зарегистрирована.');
        try {
          configure(await request(route), null, {resetView: false});
        } catch (error) {
          drawing = null;
          message('DXF сохранён. Для продолжения редактирования откройте лист заново.', true);
        }
        await download();
      } else {
        await download();
      }
    } catch (error) {
      message(error.message, true);
    } finally {
      setBusy(false);
    }
  }

  async function suggest() {
    const epoch = serial;
    $('cad-suggestions').disabled = true;
    try {
      const result = await request(route + '/suggestions', {signal: controller.signal});
      if (epoch !== serial || !drawing || result.revision_id !== drawing.revision_id) return;
      if (result.status === 'raster_unavailable') {
        message(result.detail, true);
        return;
      }
      $('cad-suggestion-list').replaceChildren(...result.suggestions.map(item => {
        const button = element('button', item.id + ' → ' + drawing.layers[item.layer]?.label);
        button.type = 'button';
        button.onclick = () => {
          if (!entities.has(item.id)) return;
          changeTool('select');
          pick(item.id, false);
          $('cad-layer').value = item.layer;
          setLayer();
          propertiesDirty = true;
          const p = entities.get(item.id).paths[0];
          view.center(p?.points?.[0]);
          message('Проверьте предложенный слой и нажмите «Применить».');
        };
        return button;
      }));
      if (!result.suggestions.length) message('Уверенных предложений по слоям нет.');
    } catch (error) {
      if (epoch === serial) message(error.message, true);
    } finally {
      if (epoch === serial) $('cad-suggestions').disabled = false;
    }
  }

  function remove() { record([...selected].map(id => [id, undefined]), []); }

  entry.onclick = open;
  $('cad-close').onclick = shutdown;
  modal.addEventListener('cancel', shutdown);
  for (const b of modal.querySelectorAll('[data-cad-tool]')) b.onclick = () => changeTool(b.dataset.cadTool);
  $('cad-geometry').onchange = event => changeTool(event.target.value || 'select');
  $('cad-dimension').onchange = event => changeTool(event.target.value || 'select', true);
  for (const id of ['cad-layer-filter', 'cad-hidden', 'cad-source', 'cad-snap', 'cad-ortho']) {
    $(id).onchange = () => { offset = 0; update({list: true}); };
  }
  $('cad-opacity').oninput = () => update();
  $('cad-zoom-in').onclick = () => view.zoom(1.25);
  $('cad-zoom-out').onclick = () => view.zoom(.8);
  $('cad-fit').onclick = () => view.fit();
  $('cad-undo').onclick = () => traverseHistory(false);
  $('cad-redo').onclick = () => traverseHistory(true);
  $('cad-delete').onclick = remove;
  $('cad-copy').onclick = () => insertMany(selection().map(entity => {
    const copy = translated(entity, [9/view.scale(), -9/view.scale()]);
    if (copy.props.source) copy.props.source = null;
    return copy;
  }));
  $('cad-split').onclick = () => insertMany(splitEntity(selection()[0]), [...selected]);
  $('cad-join').onclick = () => {
    try { insertMany([joinLines(selection())], [...selected]); }
    catch (error) { message(error.message, true); }
  };
  $('cad-make-frame').onclick = () => {
    const frame = frameFromSelection(selection());
    if (frame) insertMany([frame], [...selected]);
  };
  $('cad-combine-dimension').onclick = () => {
    const annotation = annotationFromSelection(selection());
    if (annotation) insertMany([annotation.entity], annotation.removed);
  };
  $('cad-confirm-role').onclick = () => {
    if (propertiesDirty && (!$('cad-properties').reportValidity() || !applyProperties())) return;
    const changes = selection().filter(e => e.role_eligible && drawing.role_layers.includes(e.layer) &&
      !e.role_confirmed && !e.confirm_role).map(e => [e.id, {...e, confirm_role: true}]);
    record(changes, [...selected]);
    if (changes.length) message('Подтверждение вступит в силу после сохранения.');
  };
  $('cad-layer').onchange = setLayer;
  $('cad-properties').oninput = () => { propertiesDirty = true; };
  $('cad-properties').onchange = () => { propertiesDirty = true; };
  $('cad-properties').onsubmit = event => { event.preventDefault(); applyProperties(); };
  $('cad-point-form').onsubmit = event => {
    event.preventDefault();
    addPoint([$('cad-x').valueAsNumber, $('cad-y').valueAsNumber]);
    if (!$('cad-point-form').hidden) $('cad-x').focus();
  };
  $('cad-finish-shape').onclick = finishShape;
  $('cad-prev-list').onclick = () => { offset--; renderList(); };
  $('cad-next-list').onclick = () => { offset++; renderList(); };
  $('cad-objects').ontoggle = renderList;
  $('cad-object-search').oninput = () => { offset = 0; renderList(); };
  $('cad-download').onclick = () => download().catch(error => message(error.message, true));
  $('cad-download-windows').onclick = () => download('windows').catch(error => message(error.message, true));
  $('cad-save').onclick = save;
  $('cad-suggestions').onclick = suggest;
  modal.addEventListener('keydown', event => {
    if (busy || !drawing) return;
    if (event.key === 'Escape' && (shape || points.length || tool !== 'select')) {
      event.preventDefault();
      changeTool('select');
      return;
    }
    if (event.target.matches('input, textarea, select')) return;
    const key = event.key.toLowerCase();
    if (event.ctrlKey || event.metaKey) {
      if (key === 'z' || key === 'y') {
        event.preventDefault();
        traverseHistory(key === 'y' || event.shiftKey);
      }
    } else if (key === 'delete') {
      remove();
    } else if (key === 'enter' && event.target === $('cad-canvas') && !$('cad-finish-shape').hidden) {
      finishShape();
    } else if (['v', 'h', 'm'].includes(key)) {
      changeTool({v: 'select', h: 'pan', m: 'move'}[key]);
    } else if (key === ' ' && event.target === $('cad-canvas')) {
      event.preventDefault();
      hand = true;
      update();
    }
  });
  modal.addEventListener('keyup', event => {
    if (event.key === ' ' && hand) {
      hand = false;
      update();
    }
  });
  refresh();
  return {refresh};
}
