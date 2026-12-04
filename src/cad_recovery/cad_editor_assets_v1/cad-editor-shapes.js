export const labels = {
  LINE: 'Отрезок', LWPOLYLINE: 'Полилиния', POLYLINE: 'Полилиния DXF', ARC: 'Дуга',
  CIRCLE: 'Окружность', ELLIPSE: 'Эллипс', SPLINE: 'Сплайн', TEXT: 'Текст',
  MTEXT: 'Многострочный текст', DIMENSION: 'Размер', ARC_DIMENSION: 'Длина дуги',
  LEADER: 'Выноска', MULTILEADER: 'Выноска с текстом', POINT: 'Точка', SOLID: 'Заливка',
  HATCH: 'Штриховка', INSERT: 'Блок',
};

export const propertyLabels = {
  start: 'Начало', end: 'Конец', center: 'Центр', radius: 'Радиус', start_angle: 'Начальный угол, °',
  end_angle: 'Конечный угол, °', major_axis: 'Вектор большой полуоси', ratio: 'Отношение полуосей',
  start_param: 'Начальный параметр, рад.', end_param: 'Конечный параметр, рад.', insert: 'Точка вставки',
  location: 'Координаты', text: 'Текст', height: 'Высота', char_height: 'Высота строки', rotation: 'Поворот, °',
  width: 'Ширина', xscale: 'Масштаб X', yscale: 'Масштаб Y', vertices: 'Вершины', closed: 'Замкнута',
  a: 'Первая опора / центр', b: 'Вторая опора', c: 'Третья опора', position: 'Положение размерной линии',
  angle: 'Угол оси, °', scale: 'Масштаб штриховки', factor: 'Коэффициент измерения',
  text_height: 'Высота числа', arrow_size: 'Длина стрелки', boundaries: 'Контуры штриховки',
  solid_fill: 'Сплошная заливка', pattern_angle: 'Угол штриховки, °',
  shelf_length: 'Длина полки размера',
};

export const geometryTools = {
  LINE: ['Отрезок', ['Начало', 'Конец']], LWPOLYLINE: ['Полилиния', ['Вершина'], 2],
  RECT: ['Прямоугольник', ['Первый угол', 'Противоположный угол']],
  FRAME_RECT: ['Рамка листа', ['Первый угол рамки', 'Противоположный угол']],
  CIRCLE: ['Окружность', ['Центр', 'Точка на окружности']],
  ARC: ['Дуга по трём точкам', ['Начало дуги', 'Точка на дуге', 'Конец дуги']],
  ELLIPSE: ['Эллипс', ['Центр', 'Конец большой полуоси', 'Точка для малой полуоси']],
  SPLINE: ['Сплайн', ['Опорная точка'], 3], POINT: ['Точка', ['Положение точки']],
  TEXT: ['Текст', ['Точка вставки текста']], MTEXT: ['Многострочный текст', ['Верхний левый угол текста']],
  LEADER: ['Выноска', ['Вершина'], 2], HATCH: ['Штриховка по контуру', ['Вершина контура'], 3],
  MULTILEADER: ['Выноска с текстом', ['Острие стрелки', 'Излом выноски', 'Точка вставки текста']],
  SOLID: ['Заливка', ['Первая вершина', 'Вторая вершина', 'Третья вершина']],
};

export const dimensionTools = {
  horizontal: ['Горизонтальный', ['Первая точка', 'Вторая точка', 'Положение размерной линии']],
  vertical: ['Вертикальный', ['Первая точка', 'Вторая точка', 'Положение размерной линии']],
  aligned: ['Параллельный', ['Первая точка', 'Вторая точка', 'Положение размерной линии']],
  radius: ['Радиус', ['Центр', 'Точка на окружности', 'Положение надписи']],
  diameter: ['Диаметр', ['Центр', 'Точка на окружности', 'Положение надписи']],
  angular: ['Угловой', ['Вершина угла', 'Точка на первом луче', 'Точка на втором луче', 'Положение дуги']],
  arc_length: ['Длина дуги', ['Центр', 'Начало дуги', 'Конец дуги', 'Положение дуги размера']],
  ordinate_x: ['Ординатный X', ['Начало отсчёта', 'Контрольная точка', 'Положение надписи']],
  ordinate_y: ['Ординатный Y', ['Начало отсчёта', 'Контрольная точка', 'Положение надписи']],
};

export const tools = {...geometryTools, ...dimensionTools};
const tau = 2 * Math.PI;
export const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
export const mul = (a, k) => [a[0] * k, a[1] * k];
export const dist = (a, b) => Math.hypot(...sub(a, b));
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const cross = (a, b) => a[0] * b[1] - a[1] * b[0];
const angle = (a, b) => Math.atan2(b[1] - a[1], b[0] - a[0]);
const ccw = (a, b) => ((b - a) % tau + tau) % tau;
const degrees = value => value * 180 / Math.PI;
const radians = value => value * Math.PI / 180;
const polar = a => [Math.cos(a), Math.sin(a)];
const mid = (a, b) => mul(add(a, b), .5);
const closed = points => [...points, points[0]];

function ellipse(center, axis, ratio, start, sweep) {
  const tangent = [-axis[1], axis[0]];
  const count = Math.max(8, Math.ceil(Math.abs(sweep) * 16));
  return Array.from({length: count + 1}, (_, i) => {
    const a = start + sweep * i / count;
    return add(center, add(mul(axis, Math.cos(a)), mul(tangent, ratio * Math.sin(a))));
  });
}

function bulged(a, b, bulge) {
  const base = sub(b, a);
  const offset = (1 - bulge * bulge) / (4 * bulge);
  const center = add(mid(a, b), mul([-base[1], base[0]], offset));
  return {center, radius: dist(center, a), start_angle: degrees(angle(center, bulge > 0 ? a : b)),
    end_angle: degrees(angle(center, bulge > 0 ? b : a))};
}

function arc(p) {
  const start = radians(p.start_angle);
  return ellipse(p.center, [p.radius, 0], 1, start, ccw(start, radians(p.end_angle)));
}

function polyline(p) {
  const vertices = p.closed ? closed(p.vertices) : p.vertices;
  const result = [vertices[0].slice(0, 2)];
  for (let i = 1; i < vertices.length; i++) {
    const a = vertices[i - 1], b = vertices[i], bulge = a[4];
    if (bulge && dist(a, b)) {
      const points = arc(bulged(a, b, bulge));
      if (bulge < 0) points.reverse();
      result.push(...points.slice(1));
    } else {
      result.push(b.slice(0, 2));
    }
  }
  return [{points: result, closed: p.closed}];
}

function dimension(p) {
  const {a, b, c, position} = p;
  const height = p.text_height ?? Math.min(14, Math.max(.5, dist(a, b) * .08));
  let value, at, lines, arrows = [], rotation = 0, text = p.text || '<>';
  const arrow = (tip, back) => {
    const size = Math.min(p.arrow_size ?? height*.75, dist(tip, back)*.45);
    if (!size) return null;
    const direction = polar(angle(tip, back));
    const base = add(tip, mul(direction, size));
    const side = mul([-direction[1], direction[0]], size * .23);
    return {points: [tip, add(base, side), sub(base, side)], closed: true, fill: true};
  };
  if (p.kind === 'radius' || p.kind === 'diameter') {
    const dia = p.kind === 'diameter';
    value = (dia ? '⌀' : 'R') + Number((dist(a, b) * (dia ? 2 : 1) * (p.factor ?? 1)).toFixed(2));
    text = text.replace(dia ? /(?:[⌀Øø∅]|%%c)\s*(?=<>)/i : /[RР]\s*(?=<>)/i, '')
      .replace(/^\s*(?=\d)/, dia ? '⌀' : 'R').replace(/%%c/ig, '⌀');
    const start = dia ? sub(mul(a, 2), b) : a;
    lines = [{points: [start, b, position]}];
    arrows = [arrow(b, start), dia && arrow(start, b)];
    at = position;
    if (dia && p.shelf_length && dist(a, position) > dist(a, b)) {
      const direction = position[0] <= b[0] ? -1 : 1;
      const end = add(position, [direction * p.shelf_length, 0]);
      const near = dot(sub(position, a), sub(b, a)) >= 0 ? b : start;
      lines = [{points: [start, b]}, {points: [near, position, end]}];
      at = add(mid(position, end), [0, height * .5]);
    }
  } else if (p.kind === 'angular' || p.kind === 'arc_length') {
    const start = angle(a, b), sweep = ccw(start, angle(a, c)), radius = dist(a, position);
    const points = ellipse(a, [radius, 0], 1, start, sweep);
    lines = [{points}, {points: [b, points[0]]}, {points: [c, points.at(-1)]}];
    arrows = [arrow(points[0], points[2]), arrow(points.at(-1), points.at(-3))];
    at = add(a, mul(polar(start + sweep/2), radius + height * .5));
    if (p.kind === 'arc_length') {
      value = String(Number((dist(a, b) * sweep).toFixed(2)));
      text = text.replace(/^[⌒⏜]\s*/, '');
    } else {
      value = Number(degrees(sweep).toFixed(2)) + '°';
      text = text.replace(/<>\s*°/, '<>').replace(/^(\s*\d+(?:[.,]\d+)?)\s*$/, '$1°');
    }
  } else if (p.kind === 'ordinate_x' || p.kind === 'ordinate_y') {
    at = position;
    lines = [{points: [b, position]}];
    const direction = radians(p.angle) + (p.kind === 'ordinate_y' ? tau/4 : 0);
    value = String(Number(dot(sub(b, a), polar(direction)).toFixed(2)));
  } else {
    const direction = p.kind === 'aligned' ? angle(a, b) : radians(p.angle);
    const tangent = polar(direction), normal = [-tangent[1], tangent[0]];
    const project = q => add(q, mul(normal, dot(sub(position, q), normal)));
    const x = project(a), y = project(b);
    at = add(mid(x, y), mul(normal, height * .35));
    const factor = p.factor ?? 1;
    value = String(Number((dist(x, y)*factor).toFixed(2)));
    rotation = degrees(direction);
    lines = [{points: [a, x, y, b]}];
    arrows = [arrow(x, y), arrow(y, x)];
  }
  text = text.replace('<>', value);
  if (p.kind === 'arc_length' && text.trim()) {
    const center = add(at, [text.length * height * .28, height * 1.08]);
    lines.push({points: ellipse(center, [height * .42, 0], 1, radians(35), radians(110))});
  }
  return [...lines, ...arrows.filter(Boolean), {text, at, height, angle: rotation, width: 0}];
}

export function preview(entity) {
  const p = entity.props, kind = entity.type;
  if (kind === 'LINE') return [{points: [p.start, p.end]}];
  if (kind === 'POINT') return [{points: [p.location]}];
  if (kind === 'ARC') return [{points: arc(p)}];
  if (kind === 'CIRCLE') return [{points: ellipse(p.center, [p.radius, 0], 1, 0, tau), closed: true}];
  if (kind === 'ELLIPSE') return [{points: ellipse(p.center, p.major_axis, p.ratio, p.start_param,
    ccw(p.start_param, p.end_param) || tau)}];
  if (kind === 'TEXT' || kind === 'MTEXT') {
    const {offset = [0, 0], ...layout} = p.text_layout || {};
    return [{text: p.text, at: add(p.insert, offset), height: p.height || p.char_height,
      angle: p.rotation, width: p.width, top: kind === 'MTEXT', ...layout}];
  }
  if (kind === 'MULTILEADER' && p.vertices) {
    const [tip, bend = p.insert] = p.vertices;
    const direction = polar(angle(tip, bend));
    const size = p.char_height*.65;
    const tail = add(tip, mul(direction, size));
    const side = mul([-direction[1], direction[0]], size*.2);
    return [{points: [...p.vertices, p.insert]},
      {points: [tip, add(tail, side), sub(tail, side)], fill: true, closed: true},
      {text: p.text, at: p.insert, height: p.char_height, angle: p.rotation, top: true}];
  }
  if (kind === 'LWPOLYLINE') return polyline(p);
  if (kind === 'HATCH' && p.boundaries) {
    return p.boundaries.flatMap((loop, index) => polyline({
      vertices: loop.map(([x,y,bulge]) => [x,y,0,0,bulge]), closed: true
    }).map(path => ({...path, flags: p.hatch_layout?.flags[index] ?? (index === 0 ? 1 : 0)})));
  }
  if (kind === 'HATCH' && p.vertices) return [{points: p.vertices, closed: true, flags: p.hatch_layout?.flags[0] ?? 1}];
  if (kind === 'SOLID') return [{points: p.vertices, closed: true, fill: true}];
  if (kind === 'LEADER') return [{points: p.vertices}];
  // Complex objects retain their last verified path until /preview returns the
  // native layout. Fit points are not a spline, and DIMSTYLE cannot be reproduced
  // by a generic client-side arrow/text approximation.
  if (nativePreviewRequired(entity)) return entity.paths || [];
  return entity.paths;
}

export function nativePreviewRequired(entity) {
  return ['DIMENSION', 'ARC_DIMENSION', 'SPLINE'].includes(entity.type);
}

export function measurement(entity) {
  return dimension({...entity.props, text: '<>'}).at(-1).text;
}

export function dimensionAnchors(tool, entity) {
  if (!entity) return [];
  const p = entity.props;
  if (entity.type === 'LINE' && ['horizontal', 'vertical', 'aligned'].includes(tool)) {
    const index = tool === 'horizontal' ? 0 : 1;
    if (tool !== 'aligned' && Math.abs(p.start[index]-p.end[index]) < 1e-8) return [];
    return [p.start, p.end];
  }
  if (entity.type === 'ARC' && ['angular', 'arc_length'].includes(tool)) {
    const start = add(p.center, mul(polar(radians(p.start_angle)), p.radius));
    const end = add(p.center, mul(polar(radians(p.end_angle)), p.radius));
    return [p.center, start, end];
  }
  if (['ARC', 'CIRCLE'].includes(entity.type) && ['radius', 'diameter'].includes(tool)) {
    const angle = entity.type === 'CIRCLE' ? 0 :
      radians(p.start_angle) + ccw(radians(p.start_angle), radians(p.end_angle))/2;
    return [p.center, add(p.center, mul(polar(angle), p.radius))];
  }
  return [];
}

export function followDimension(entity, source) {
  const p = entity.props;
  let anchors = dimensionAnchors(p.kind === 'linear' ? 'aligned' : p.kind, source);
  if (anchors.length && ['radius', 'diameter'].includes(p.kind)) {
    anchors = [anchors[0], add(anchors[0], mul(polar(angle(p.a, p.b)), source.props.radius))];
  }
  const props = anchors.length ? {...p, a: anchors[0], b: anchors[1]} : {...p, source: null};
  if (anchors.length === 3) props.c = anchors[2];
  const updated = {...entity, props};
  return {...updated, paths: preview(updated)};
}

export function withHandle(entity, {field, index}, point) {
  const props = {...entity.props};
  if (field === 'radius') {
    props.radius = Math.max(1e-6, dist(props.center, point));
  } else if (field === 'start_angle' || field === 'end_angle') {
    const value = degrees(angle(props.center, point));
    const other = field === 'start_angle' ? props.end_angle : props.start_angle;
    const sweep = ccw(radians(other), radians(value));
    if (dist(props.center, point) > 1e-6 && Math.min(sweep, tau-sweep) > 1e-8) props[field] = value;
  } else if (field === 'major_axis') {
    if (dist(props.center, point) > 1e-6) props.major_axis = sub(point, props.center);
  } else if (field === 'insert' && props.text_layout?.offset) {
    props.insert = sub(point, props.text_layout.offset);
  } else {
    props[field] = index === undefined ? point : props[field].map((p, i) => i === index ? [...point, ...p.slice(2)] : p);
  }
  if (props.source && ['a', 'b', 'c'].includes(field)) props.source = null;
  const next = {...entity, props};
  return {...next, paths: preview(next)};
}

export function curveHandles({type, props: p}) {
  if (type === 'CIRCLE') return [{field: 'radius', point: add(p.center, [p.radius, 0])}];
  if (type === 'ELLIPSE') return [{field: 'major_axis', point: add(p.center, p.major_axis)}];
  if (type !== 'ARC') return [];
  const start = radians(p.start_angle);
  const middle = degrees(start + ccw(start, radians(p.end_angle))/2);
  return [['start_angle', p.start_angle], ['end_angle', p.end_angle], ['radius', middle]].map(([field, value]) =>
    ({field, point: add(p.center, mul(polar(radians(value)), p.radius))}));
}

export function geometryMeasures(entity) {
  const p = entity.props;
  if (entity.type === 'LINE') return [['Длина', dist(p.start,p.end)], ['Угол, °', degrees(angle(p.start,p.end))]];
  if (entity.type === 'ARC') {
    const sweep = ccw(radians(p.start_angle), radians(p.end_angle));
    return [['Длина дуги', p.radius*sweep], ['Угол дуги, °', degrees(sweep)], ['Диаметр', p.radius*2]];
  }
  if (entity.type === 'CIRCLE') return [['Длина окружности', tau*p.radius], ['Площадь', Math.PI*p.radius**2],
    ['Диаметр', p.radius*2]];
  if (entity.type === 'ELLIPSE' && Math.abs(p.end_param-p.start_param) >= tau-1e-8) {
    return [['Площадь', Math.PI*dot(p.major_axis,p.major_axis)*p.ratio]];
  }
  if (['LWPOLYLINE','HATCH'].includes(entity.type) && p.vertices?.length) {
    const isClosed = p.closed || entity.type === 'HATCH';
    const vertices = isClosed ? closed(p.vertices) : p.vertices;
    let length = 0, area = 0;
    for (let i = 1; i < vertices.length; i++) {
      const a = vertices[i-1], b = vertices[i], chord = dist(a,b);
      const sweep = 4*Math.atan(a[4] || 0);
      area += cross(a,b)/2;
      if (!sweep || !chord) {
        length += chord;
      } else {
        const radius = chord/(2*Math.sin(Math.abs(sweep)/2));
        length += radius*Math.abs(sweep);
        area += radius**2*(sweep-Math.sin(sweep))/2;
      }
    }
    return isClosed ? [['Периметр', length], ['Площадь', Math.abs(area)]] : [['Длина', length]];
  }
  return [];
}

export function translated(entity, delta) {
  const props = {...entity.props};
  for (const [name, value] of Object.entries(props)) {
    if (name === 'vertices') props[name] = value.map(p => [...add(p, delta), ...p.slice(2)]);
    else if (name === 'boundaries') props[name] = value.map(loop => loop.map(p => [...add(p, delta), p[2] ?? 0]));
    else if (Array.isArray(value) && name !== 'major_axis') props[name] = add(value, delta);
  }
  const paths = entity.paths.map(path => path.points ? {...path, points: path.points.map(p => add(p, delta))}
    : {...path, at: add(path.at, delta)});
  return {...entity, props, paths};
}

export function snapPoints(entity) {
  const p = entity.props, result = [];
  for (const [name, value] of Object.entries(p)) {
    if (name === 'vertices') result.push(...value.map(v => v.slice(0, 2)));
    else if (name === 'boundaries') result.push(...value.flat().map(v => v.slice(0, 2)));
    else if (Array.isArray(value) && name !== 'major_axis') result.push(value);
  }
  if (entity.type === 'LINE') result.push(mid(p.start, p.end));
  if (['ARC', 'ELLIPSE', 'CIRCLE'].includes(entity.type)) {
    const points = entity.paths[0]?.points || [];
    if (points.length) {
      result.push(points[0], points.at(-1), points[Math.floor(points.length / 2)]);
      if (entity.type === 'CIRCLE') result.push(points[Math.floor(points.length / 4)], points[Math.floor(points.length * .75)]);
    }
  }
  return result;
}

function arcThrough(a, b, c) {
  const u = sub(b, a), v = sub(c, a), side = 2 * cross(u, v);
  if (Math.abs(side) < 1e-8) throw new Error('Для дуги нужны три точки, которые не лежат на одной прямой.');
  const centre = add(a, [(dot(u, u)*v[1] - dot(v, v)*u[1])/side, (dot(v, v)*u[0] - dot(u, u)*v[0])/side]);
  const start = angle(centre, a), middle = angle(centre, b), end = angle(centre, c);
  const forward = ccw(start, middle) < ccw(start, end);
  return {center: centre, radius: dist(centre, a), start_angle: degrees(forward ? start : end),
    end_angle: degrees(forward ? end : start)};
}

export function fromPoints(tool, points, scale) {
  const [a, b, c, d] = points;
  const height = 20 / scale;
  let type = tool, props, layer = 'PART_CV';
  if (tool === 'LINE') props = {start: a, end: b};
  else if (tool === 'CIRCLE') props = {center: a, radius: dist(a, b)};
  else if (tool === 'ARC') props = arcThrough(a, b, c);
  else if (tool === 'ELLIPSE') {
    const axis = sub(b, a), ratio = Math.abs(cross(axis, sub(c, a))) / dot(axis, axis);
    props = {center: a, major_axis: axis, ratio: Math.min(1, ratio), start_param: 0, end_param: tau};
  } else if (tool === 'RECT' || tool === 'FRAME_RECT') {
    type = 'LWPOLYLINE';
    if (tool === 'FRAME_RECT') layer = 'FRAME_CV';
    props = {vertices: [a, [b[0], a[1]], b, [a[0], b[1]]], closed: true};
  } else if (tool === 'POINT') props = {location: a};
  else if (tool === 'TEXT' || tool === 'MTEXT') {
    layer = 'TEXT_DRAFT';
    props = tool === 'TEXT' ? {insert: a, height, rotation: 0, width: 1, text: ''}
      : {insert: a, char_height: height, rotation: 0, width: height * 16, text: ''};
  } else if (tool === 'MULTILEADER') {
    layer = 'LEADERS_CV';
    props = {vertices: [a,b], insert: c, char_height: height, rotation: 0, text: ''};
  } else if (tool in dimensionTools) {
    const circular = tool === 'angular' || tool === 'arc_length';
    type = tool === 'arc_length' ? 'ARC_DIMENSION' : 'DIMENSION';
    layer = 'DIMENSIONS_DRAFT';
    props = {kind: ['horizontal', 'vertical'].includes(tool) ? 'linear' : tool, a, b, position: circular ? d : c, text: '<>'};
    if (circular) props.c = c;
    if ('linear' === props.kind) props.angle = tool === 'vertical' ? 90 : 0;
    if (tool.startsWith('ordinate_')) props.angle = 0;
  } else {
    props = {vertices: points};
    if (tool === 'LWPOLYLINE') props.closed = false;
    if (tool === 'LEADER') layer = 'LEADERS_CV';
    if (tool === 'HATCH') {
      layer = 'HATCH_STROKES_CV';
      props.scale = height / 4;
      props.pattern_angle = 0;
      props.solid_fill = false;
    }
  }
  const entity = {type, props, layer, linetype: 'BYLAYER', lineweight: -1, paths: []};
  entity.paths = preview(entity);
  return entity;
}

export function splitEntity(entity) {
  const p = entity.props;
  const segments = [];
  if (entity.type === 'LINE') {
    const half = mid(p.start, p.end);
    segments.push(['LINE', {start: p.start, end: half}], ['LINE', {start: half, end: p.end}]);
  } else {
    const vertices = p.closed ? closed(p.vertices) : p.vertices;
    for (let i = 1; i < vertices.length; i++) {
      const a = vertices[i-1].slice(0, 2), b = vertices[i].slice(0, 2), offset = vertices[i-1][4];
      if (dist(a, b) === 0) continue;
      segments.push(offset ? ['ARC', bulged(a, b, offset)] : ['LINE', {start: a, end: b}]);
    }
  }
  return segments.map(([type, props]) => ({...entity, type, props}));
}

export function joinLines(entities) {
  if (entities.some(e => e.type !== 'LINE' || ['layer', 'linetype', 'lineweight'].some(k => e[k] !== entities[0][k]))) {
    throw new Error('Выберите отрезки с одинаковыми слоем, типом и толщиной линии.');
  }
  const [first, ...remaining] = entities;
  const vertices = [first.props.start, first.props.end];
  const near = (a, b) => dist(a, b) < 1e-5;
  while (remaining.length) {
    const index = remaining.findIndex(({props: p}) => [p.start, p.end].some(q => near(q, vertices[0]) || near(q, vertices.at(-1))));
    if (index < 0) throw new Error('Концы выбранных отрезков должны образовывать одну цепочку.');
    const {props: {start, end}} = remaining.splice(index, 1)[0];
    if (near(vertices.at(-1), start)) vertices.push(end);
    else if (near(vertices.at(-1), end)) vertices.push(start);
    else if (near(vertices[0], start)) vertices.unshift(end);
    else vertices.unshift(start);
  }
  const loop = near(vertices[0], vertices.at(-1));
  if (loop) vertices.pop();
  return {...first, type: 'LWPOLYLINE', props: {vertices, closed: loop}};
}

export function frameFromSelection(entities) {
  if (entities.length !== 4 || entities.some(e => e.type !== 'LINE')) return null;
  const edges = entities.map(e => {
    const {start, end} = e.props, length = dist(start, end);
    return {start, end, length, axis: length ? mul(sub(end, start), 1/length) : [0,0]};
  });
  const shortest = Math.min(...edges.map(e => e.length));
  if (shortest < 1e-6) return null;
  const reference = edges[0].axis;
  const across = edges.filter(e => Math.abs(dot(e.axis, reference)) >= .99);
  const upright = edges.filter(e => Math.abs(dot(e.axis, reference)) <= .14);
  if (across.length !== 2 || upright.length !== 2) return null;
  const ordered = [across[0], upright[0], across[1], upright[1]];
  const vertices = ordered.map((edge, index) => {
    const next = ordered[(index+1) % 4];
    const separation = sub(next.start, edge.start);
    return add(edge.start, mul(edge.axis, cross(separation, next.axis)/cross(edge.axis, next.axis)));
  });
  const tolerance = shortest * .025;
  if (!ordered.every((edge, index) => {
    const a = vertices[(index+3) % 4], b = vertices[index];
    return dist(a,b) > tolerance && Math.min(Math.max(dist(a,edge.start), dist(b,edge.end)),
      Math.max(dist(a,edge.end), dist(b,edge.start))) <= tolerance;
  })) return null;
  const weight = entities[0].lineweight;
  return {type: 'LWPOLYLINE', layer: 'FRAME_CV', linetype: 'BYLAYER',
    lineweight: entities.every(e => e.lineweight === weight) ? weight : -1,
    props: {vertices, closed: true}, paths: []};
}

function dimensionLabel(text, measure) {
  const label = text.trim();
  const marked = /^([0-9]+(?:[.,][0-9]+)?)\s*°?$/.exec(label);
  return marked && Math.abs(Number(marked[1].replace(',', '.')) - measure) < .02 ? '<>' : label;
}

function angularFromArc(curve, note) {
  const {center, radius, start_angle, end_angle} = curve.props;
  const start = radians(start_angle);
  const sweep = ccw(start, radians(end_angle));
  const at = angle => add(center, mul(polar(angle), radius));
  return {kind: 'angular', a: center, b: at(start), c: at(start+sweep),
    position: at(start+sweep/2), text: dimensionLabel(note.props.text, degrees(sweep))};
}

function linearFromStrokes(strokes, note) {
  const marked = strokes.filter(line => line.layer === 'DIMENSION_LINES_CV');
  const candidates = marked.length === 1 ? marked : strokes;
  let best;
  for (const main of candidates) {
    const {start, end} = main.props, span = dist(start, end);
    if (!span) continue;
    const support = strokes.filter(line => line !== main);
    const direction = angle(start, end);
    const near = (line, point) => {
      const {start, end} = line.props;
      const [a, b] = dist(start, point) < dist(end, point) ? [start, end] : [end, start];
      const parallel = Math.abs(dot(polar(direction), polar(angle(a, b))));
      return {cost: dist(a, point)/span + parallel, anchor: b};
    };
    const orders = support.length ? [support, [...support].reverse()] : [[]];
    for (const order of orders) {
      const u = order.length ? near(order[0], start) : {cost: 0, anchor: start};
      const v = order.length ? near(order[1], end) : {cost: 0, anchor: end};
      const cost = u.cost + v.cost;
      if (cost > 1.1 || best && best.cost <= cost) continue;
      const length = Math.abs(dot(sub(v.anchor, u.anchor), polar(direction)));
      if (!length) continue;
      best = {cost, props: {kind: 'linear', a: u.anchor, b: v.anchor, position: mid(start, end),
        angle: degrees(direction), text: dimensionLabel(note.props.text, length)}};
    }
  }
  return best?.props;
}

function linearFromArrows(shaft, heads, note) {
  const {start, end} = shaft.props;
  const span = dist(start, end);
  if (!span || heads.length !== 2) return null;
  const axis = mul(sub(end, start), 1/span);
  function match(head, endpoint) {
    const points = head.props.vertices.filter((point, index, all) =>
      !all.slice(0, index).some(other => dist(point, other) < 1e-8));
    if (points.length !== 3) return null;
    let best = null;
    for (let i = 0; i < 3; i++) {
      const tip = points[i], a = points[(i+1)%3], b = points[(i+2)%3];
      const pointing = sub(tip, mid(a, b)), length = Math.hypot(...pointing), width = dist(a, b);
      const gap = dist(tip, endpoint);
      if (!length || !width || width > length*1.3 || gap > length*1.35) continue;
      const direction = dot(axis, pointing)/length;
      if (Math.abs(direction) < .94 || Math.abs(dot(axis, sub(a, b)))/width > .35) continue;
      if (!best || gap < best.gap) best = {tip, gap, direction, length};
    }
    return best;
  }
  for (const order of [heads, [...heads].reverse()]) {
    const a = match(order[0], start), b = match(order[1], end);
    if (!a || !b || a.direction*b.direction >= 0) continue;
    const length = dot(sub(b.tip, a.tip), axis);
    if (length <= 1e-8 || Math.max(a.length, b.length) > length*.3) continue;
    return {kind: 'linear', a: a.tip, b: b.tip, position: mid(start, end), angle: degrees(angle(start, end)),
      text: note ? dimensionLabel(note.props.text, length) : '<>'};
  }
  return null;
}

export function annotationFromSelection(entities) {
  if ([3, 4].includes(entities.length)) {
    const lines = entities.filter(e => e.type === 'LINE');
    const heads = entities.filter(e => e.type === 'SOLID' && e.props.vertices?.length >= 3);
    const notes = entities.filter(e => ['TEXT', 'MTEXT'].includes(e.type) && e.props.text?.trim());
    if (lines.length === 1 && lines.length + heads.length + notes.length === entities.length) {
      const props = linearFromArrows(lines[0], heads, notes[0]);
      if (props) {
        return {entity: {type: 'DIMENSION', layer: 'DIMENSIONS_DRAFT', linetype: 'BYLAYER', lineweight: -1,
          props, paths: []}, removed: entities.map(e => e.id)};
      }
    }
  }
  if (![2, 4].includes(entities.length)) return null;
  const notes = entities.filter(e => ['TEXT', 'MTEXT'].includes(e.type));
  if (notes.length !== 1 || !notes[0].props.text?.trim()) return null;
  const marks = entities.filter(e => e !== notes[0]);
  const [mark] = marks, [note] = notes;
  const label = note.props.text.trim();
  const radial = /^([RРØ⌀∅ФD])\s*(\d+(?:[.,]\d+)?)/iu.exec(label);
  const arcLength = /^[⌒⏜]/u.test(label);
  let props, type = 'DIMENSION', layer = 'DIMENSIONS_DRAFT', preserve = null;
  if (marks.length === 1 && ['ARC', 'CIRCLE'].includes(mark.type) && radial) {
    const {center, radius} = mark.props;
    const direction = angle(center, note.props.insert);
    const kind = /^[RР]$/iu.test(radial[1]) ? 'radius' : 'diameter';
    const measured = radius * (kind === 'radius' ? 1 : 2);
    props = {kind, a: center, b: add(center, mul(polar(direction), radius)), position: note.props.insert,
      text: radial[0] === label && dimensionLabel(radial[2], measured) === '<>' ? '<>' : label};
    preserve = mark.id;
  } else if (marks.length === 1 && mark.type === 'ARC') {
    props = angularFromArc(mark, note);
    if (arcLength) {
      type = 'ARC_DIMENSION';
      props.kind = 'arc_length';
      props.position = note.props.insert;
      props.text = label;
      preserve = mark.id;
    }
  } else if (marks.length === 1 && (mark.type === 'LEADER' || mark.type === 'LINE' && mark.layer === 'LEADERS_CV')) {
    const {insert, rotation = 0, height, char_height} = note.props;
    let {vertices} = mark.props;
    if (!vertices) {
      const {start, end} = mark.props;
      vertices = dist(start, insert) >= dist(end, insert) ? [start, end] : [end, start];
    }
    if (vertices.length) {
      type = 'MULTILEADER';
      layer = 'LEADERS_CV';
      props = {vertices, insert, rotation, char_height: char_height || height, text: label};
    }
  } else if (marks.every(e => e.type === 'LINE')) {
    props = linearFromStrokes(marks, note);
  }
  if (!props) return null;
  return {entity: {type, layer, linetype: 'BYLAYER', lineweight: -1, props, paths: []},
    removed: entities.filter(e => e.id !== preserve).map(e => e.id)};
}
