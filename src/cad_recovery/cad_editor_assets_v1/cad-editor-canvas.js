import {add, sub, curveHandles, dimensionTools, dist, followDimension, fromPoints, snapPoints, withHandle} from './cad-editor-shapes.js';

export function createCanvas(canvas, controls) {
  const ctx = canvas.getContext('2d');
  let scene, frame, image, mapping, drag = null, hover = null;
  let width = 0, height = 0, ratio = 1, scale = 1, x = 0, y = 0, scheduled = false;
  let drawn = [], snapIndex = new Map(), indexed = null;
  document.fonts.load('12px "CAD Annotation"').then(paint, () => {});
  const hasPoint = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
  const toScreen = p => [p[0] * scale + x, -p[1] * scale + y];
  const toWorld = p => [(p[0] - x) / scale, (y - p[1]) / scale];

  new ResizeObserver(() => {
    const box = canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const previous = width ? toWorld([width/2, height/2]) : null;
    const resized = width && (Math.abs(box.width/width-1) > .22 || Math.abs(box.height/height-1) > .22);
    width = box.width;
    height = box.height;
    ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    if (scene && (!frame.fitted || resized)) fit();
    else if (scene && previous) center(previous);
    paint();
  }).observe(canvas);

  function invert(matrix) {
    if (!matrix) return null;
    const [[a, c, e], [b, d, f]] = matrix;
    const det = a*d-b*c;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
    return [d/det, -b/det, -c/det, a/det, (c*f-d*e)/det, (b*e-a*f)/det];
  }

  function start(details, raster) {
    frame = {box: details.render_box, fitted: false};
    mapping = invert(details.dxf_to_source);
    image = raster;
    hover = null;
    drag = null;
  }

  function update(next) {
    scene = next;
    if (scene && !frame.fitted) fit();
    paint();
  }

  function fit() {
    if (!scene || !width || !height) return;
    let box = frame.box;
    if (!box) {
      box = [Infinity, Infinity, -Infinity, -Infinity];
      for (const e of scene.entities.values()) {
        for (const path of e.paths) {
          for (const p of path.points || [path.at]) {
            if (!hasPoint(p)) continue;
            box = [Math.min(box[0], p[0]), Math.min(box[1], p[1]), Math.max(box[2], p[0]), Math.max(box[3], p[1])];
          }
        }
      }
    }
    if (!box.every(Number.isFinite)) box = [0, 0, 100, 70];
    frame.box = box;
    scale = Math.min(width / Math.max(1, box[2] - box[0] + 16), height / Math.max(1, box[3] - box[1] + 16)) * .96;
    x = width / 2 - (box[2] + box[0]) * scale / 2;
    y = height / 2 + (box[3] + box[1]) * scale / 2;
    frame.fitted = true;
    hover = null;
    paint();
  }

  function zoom(factor, center = [width / 2, height / 2]) {
    if (!scene) return;
    const p = toWorld(center);
    scale = Math.min(1000, Math.max(.001, scale * factor));
    x = center[0] - p[0] * scale;
    y = center[1] + p[1] * scale;
    hover = null;
    paint();
  }

  function center(point) {
    if (!hasPoint(point)) return;
    x = width/2-point[0]*scale;
    y = height/2+point[1]*scale;
    paint();
  }

  function visible(e) {
    return (!scene.layer || scene.layer === e.layer) &&
      (!scene.layers[e.layer]?.off || scene.hidden || scene.selected.has(e.id));
  }

  function source() {
    if (!frame.box && (!scene.source || !image || !mapping)) return;
    if (frame.box) {
      const a = toScreen([frame.box[0], frame.box[3]]), b = toScreen([frame.box[2], frame.box[1]]);
      ctx.fillStyle = '#fff';
      ctx.fillRect(...a, b[0]-a[0], b[1]-a[1]);
    }
    if (!image || !mapping || !scene.source) return;
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(scale, -scale);
    ctx.transform(...mapping);
    ctx.globalAlpha = scene.opacity;
    ctx.drawImage(image, -.5, -.5);
    ctx.restore();
  }

  function drawText(path, stroke) {
    const outline = new Path2D();
    const p = toScreen(path.at);
    const capHeight = Math.max(.5, Math.min(1600, path.height * scale));
    const fitWidth = path.baseline ? Math.hypot(...path.baseline) * scale : 0;
    const angle = fitWidth ? -Math.atan2(path.baseline[1], path.baseline[0]) : -(path.angle || 0)*Math.PI/180;
    const measure = line => ctx.measureText(line).width;
    ctx.save();
    ctx.translate(...p);
    ctx.rotate(angle);
    ctx.fillStyle = stroke;
    ctx.font = '100px "CAD Annotation", Arial, sans-serif';
    const size = capHeight * 100 / Math.max(1, ctx.measureText('H').actualBoundingBoxAscent);
    ctx.font = size + 'px "CAD Annotation", Arial, sans-serif';
    ctx.textBaseline = 'alphabetic';
    const wrapWidth = path.top && path.width ? path.width * scale : 0;
    const lines = [];
    for (const paragraph of path.text.split('\n')) {
      if (!wrapWidth) {
        lines.push(paragraph);
        continue;
      }
      let line = '';
      for (const word of paragraph.split(/\s+/)) {
        if (line && measure(line + ' ' + word) > wrapWidth) {
          lines.push(line);
          line = word;
        } else line = line ? line + ' ' + word : word;
      }
      lines.push(line);
    }
    const widest = lines.reduce((w, line) => Math.max(w, measure(line)), 1);
    const horizontalScale = fitWidth ? fitWidth / widest : path.top ? 1 : path.width || 1;
    const verticalScale = path.alignment === 'ALIGNED' && fitWidth ? horizontalScale : 1;
    const step = capHeight * 5/3 * (path.spacing || 1);
    const descent = lines.reduce((d, line) => Math.max(d, ctx.measureText(line).actualBoundingBoxDescent), 0);
    const blockHeight = capHeight + descent + step * (lines.length - 1);
    const attachment = Math.max(0, Math.min(8, (path.attachment || 1) - 1));
    const alignment = path.alignment || 'LEFT';
    const column = path.top ? attachment % 3 : alignment.includes('CENTER') || alignment === 'MIDDLE' ? 1
      : alignment.includes('RIGHT') ? 2 : 0;
    const row = path.top ? Math.floor(attachment / 3) : alignment.startsWith('TOP') ? 0
      : alignment.startsWith('MIDDLE') ? 1 : alignment.startsWith('BOTTOM') ? 2 : null;
    const referenceWidth = wrapWidth || widest;
    const left = -referenceWidth * column / 2;
    const top = row === null ? -capHeight : -row * blockHeight / 2;
    ctx.scale(horizontalScale, verticalScale);
    lines.forEach((line, i) => {
      const lineOffset = path.top ? (referenceWidth - measure(line)) * column / 2 : 0;
      ctx.fillText(line, left + lineOffset, top + capHeight + i * step);
    });
    ctx.restore();
    const map = ([x, y]) => add(p, [x*horizontalScale*Math.cos(angle)-y*verticalScale*Math.sin(angle),
      x*horizontalScale*Math.sin(angle)+y*verticalScale*Math.cos(angle)]);
    const right = left + Math.max(referenceWidth, widest);
    const corners = [[left, top], [right, top], [right, top+blockHeight], [left, top+blockHeight]].map(map);
    outline.moveTo(...corners[0]);
    corners.slice(1).forEach(q => outline.lineTo(...q));
    outline.closePath();
    return {outline, filled: true};
  }

  function drawPath(path, selected, stroke, lineWidth, dash) {
    if (typeof path.text === 'string') return drawText(path, stroke);
    const outline = new Path2D();
    if (!path.points?.length) return null;
    const [p, ...rest] = path.points;
    const q = toScreen(p);
    if (!rest.length) outline.arc(...q, 3, 0, 2*Math.PI);
    else {
      outline.moveTo(...q);
      for (const next of rest) outline.lineTo(...toScreen(next));
      if (path.closed) outline.closePath();
    }
    ctx.strokeStyle = ctx.fillStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.setLineDash(dash);
    if (path.fill) {
      ctx.globalAlpha = selected ? .65 : .38;
      ctx.fill(outline);
      ctx.globalAlpha = 1;
      if (selected) ctx.stroke(outline);
    } else ctx.stroke(outline);
    return {outline, filled: path.fill};
  }

  function drawHatch(entity, selected, color) {
    const props = entity.props, layout = props.hatch_layout || {};
    const outline = new Path2D();
    let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity;
    for (const path of entity.paths) {
      if (!path.points?.length || layout.style === 1 && !(path.flags & 17) ||
          layout.style === 2 && !(path.flags & 1)) continue;
      path.points.forEach((point, index) => {
        const [u, v] = toScreen(point);
        if (index) outline.lineTo(u, v);
        else outline.moveTo(u, v);
        l = Math.min(l, u); t = Math.min(t, v); r = Math.max(r, u); b = Math.max(b, v);
      });
      outline.closePath();
    }
    ctx.save();
    ctx.fillStyle = ctx.strokeStyle = color;
    ctx.lineWidth = selected ? 1.5 : .8;
    ctx.setLineDash([]);
    if (props.solid_fill) {
      ctx.fill(outline, 'evenodd');
    } else {
      l = Math.max(0, l); t = Math.max(0, t); r = Math.min(width, r); b = Math.min(height, b);
      if (l < r && t < b) {
        ctx.clip(outline, 'evenodd');
        const angleDelta = (props.pattern_angle || 0) - (layout.angle || 0);
        const factor = (props.scale || 1) / (layout.scale || 1);
        const angle = angleDelta*Math.PI/180;
        const rotate = ([x, y]) => [(x*Math.cos(angle)-y*Math.sin(angle))*factor,
          (x*Math.sin(angle)+y*Math.cos(angle))*factor];
        const corners = [[l,t], [l,b], [r,t], [r,b]];
        const ansi31 = [[45, [0,0], [-2.2450640303, 2.2450640303], []]];
        for (const [direction, base, offset, dashes] of layout.pattern || ansi31) {
          const a = -(direction+angleDelta)*Math.PI/180, u = [Math.cos(a), Math.sin(a)], v = [-u[1],u[0]];
          const origin = toScreen(rotate(base)), step = sub(toScreen(rotate(offset)), toScreen([0,0]));
          const dot = (p, q) => p[0]*q[0] + p[1]*q[1];
          const spacing = dot(step, v);
          if (!Number.isFinite(spacing) || Math.abs(spacing) < 1e-8) continue;
          const indices = corners.map(point => dot(sub(point, origin), v)/spacing);
          const first = Math.ceil(Math.min(...indices)), last = Math.floor(Math.max(...indices));
          const stride = Math.max(1, Math.ceil((last-first+1)/400), Math.ceil(1.5/Math.abs(spacing)));
          const limits = corners.map(point => dot(point, u));
          const lo = Math.min(...limits), hi = Math.max(...limits);
          const signed = [];
          for (const item of dashes) {
            const value = item === 0 ? .8 : item * factor * scale;
            if (signed.length && Math.sign(signed.at(-1)) === Math.sign(value)) signed[signed.length-1] += value;
            else signed.push(value);
          }
          if (signed.length % 2 && signed.length > 1) {
            signed[0] += signed.pop();
          }
          const phase = signed[0] < 0 ? Math.abs(signed.shift()) : 0;
          if (phase) signed.push(-phase);
          const period = signed.reduce((sum, value) => sum + Math.abs(value), 0);
          if (signed.length === 1 && signed[0] < 0) continue;
          ctx.setLineDash(signed.length > 1 && period >= 1 ? signed.map(Math.abs) : []);
          for (let i = Math.ceil(first/stride)*stride; i <= last; i += stride) {
            const q = [origin[0]+i*step[0], origin[1]+i*step[1]];
            const start = lo-dot(q,u), end = hi-dot(q,u);
            ctx.lineDashOffset = period ? (start-phase) % period : 0;
            ctx.beginPath();
            ctx.moveTo(q[0]+start*u[0], q[1]+start*u[1]);
            ctx.lineTo(q[0]+end*u[0], q[1]+end*u[1]);
            ctx.stroke();
          }
        }
      }
    }
    ctx.restore();
    return {outline, filled: true, rule: 'evenodd'};
  }

  function drawShape(entity, selected = false, buffer = drawn) {
    const layer = scene.layers[entity.layer];
    const weight = entity.lineweight >= 0 ? entity.lineweight : layer?.lineweight || 25;
    const color = selected ? '#0069cb' : entity.type === 'SOLID' ? '#536477' : '#192b41';
    if (entity.type === 'HATCH') {
      const result = drawHatch(entity, selected, color);
      if (buffer) buffer.push({...result, id: entity.id});
      return;
    }
    const style = entity.linetype === 'BYLAYER' ? layer?.linetype : entity.linetype;
    const pattern = scene.linetypes[style]?.pattern || [];
    const dashScale = scale * (scene.linetypeScale ?? 1) * (entity.linetype_scale ?? 1);
    const dash = pattern.length > 1 ? pattern.map(v => Math.min(200, Math.max(1, Math.abs(v) * dashScale))) : [];
    for (const path of entity.paths) {
      const result = drawPath(path, selected, color, selected ? 2.1 : Math.max(.85, weight/23), dash);
      if (result && buffer) buffer.push({...result, id: entity.id, residual: entity.type === 'SOLID'});
    }
  }

  function paint() {
    if (!scheduled) {
      scheduled = true;
      requestAnimationFrame(() => {
        scheduled = false;
        draw();
      });
    }
  }

  function draw() {
    if (!width) return;
    ctx.resetTransform();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.scale(ratio, ratio);
    drawn = [];
    if (!scene) return;
    source();
    const emphasized = [];
    const dragged = drag?.type === 'handle' && hover
      ? withHandle(scene.entities.get(drag.id), drag.handle, hover.point) : null;
    for (const e of scene.entities.values()) {
      if (!visible(e)) continue;
      if (e.id === dragged?.id) emphasized.push(dragged);
      else if (dragged && e.props.source === dragged.id) emphasized.push(followDimension(e, dragged));
      else if (scene.selected.has(e.id)) emphasized.push(e);
      else drawShape(e);
    }
    for (const e of emphasized) drawShape(e, true);
    if (emphasized.length === 1 && scene.tool === 'select' && !scene.draft) {
      ctx.fillStyle = '#0069cb';
      ctx.strokeStyle = '#fff';
      ctx.setLineDash([]);
      ctx.lineWidth = 1;
      for (const handle of handles(emphasized[0])) {
        const [a,b] = toScreen(handle.point);
        ctx.fillRect(a-4, b-4, 8, 8);
        ctx.strokeRect(a-4, b-4, 8, 8);
      }
    }
    if (drag?.type === 'box' && dist(drag.start, drag.now) > 4) {
      const [u, v] = drag.start, [a, b] = sub(drag.now, drag.start);
      ctx.fillStyle = '#2073c028';
      ctx.strokeStyle = '#0069cb';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.fillRect(u, v, a, b);
      ctx.strokeRect(u, v, a, b);
    }
    if (scene.points.length || hover?.snapped) {
      const pts = hover && scene.points.length ? [...scene.points, hover.point] : scene.points;
      const tool = dimensionTools[scene.tool];
      if (tool && hover && pts.length === tool[1].length) drawShape(fromPoints(scene.tool, pts, scale), true, null);
      else if (pts.length > 1) {
        ctx.strokeStyle = '#0071dd';
        ctx.lineWidth = 1.3;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(...toScreen(pts[0]));
        pts.slice(1).forEach(p => ctx.lineTo(...toScreen(p)));
        ctx.stroke();
      }
      if (hover?.snapped) {
        const [a, b] = toScreen(hover.point);
        ctx.setLineDash([]);
        ctx.strokeStyle = '#007a54';
        ctx.strokeRect(a-5, b-5, 10, 10);
      }
    }
  }

  function relative(event) {
    const r = canvas.getBoundingClientRect();
    return [event.clientX-r.left, event.clientY-r.top];
  }

  function findPoint(p, skip = null) {
    const world = toWorld(p);
    if (!scene.snap) return {point: world, snapped: false};
    const indexKey = [scene.entities, scene.layer, scene.hidden];
    if (!indexed || indexKey.some((v, i) => v !== indexed[i])) {
      indexed = indexKey;
      snapIndex = new Map();
      for (const e of scene.entities.values()) {
        if (!visible(e) || e.type === 'SOLID') continue;
        for (const point of snapPoints(e)) {
          if (!hasPoint(point)) continue;
          const key = point.map(v => Math.floor(v/32)).join(',');
          if (!snapIndex.has(key)) snapIndex.set(key, []);
          snapIndex.get(key).push({point, id: e.id});
        }
      }
    }
    let best = 9, exact = world;
    const radius = 9/scale, from = world.map(v => Math.floor((v-radius)/32)), to = world.map(v => Math.floor((v+radius)/32));
    if ((to[0]-from[0]+1)*(to[1]-from[1]+1) > 4096) return {point: world, snapped: false};
    for (let u = from[0]; u <= to[0]; u++) for (let v = from[1]; v <= to[1]; v++) {
      for (const item of snapIndex.get(u + ',' + v) || []) {
        const d = dist(p, toScreen(item.point));
        if (item.id !== skip && d < best) {
          best = d;
          exact = item.point;
        }
      }
    }
    return {point: exact, snapped: best < 9};
  }

  function constrained(p) {
    if (!scene.ortho || !scene.points.length || p.snapped) return p;
    const base = scene.points.at(-1), delta = sub(p.point, base);
    return {point: Math.abs(delta[0]) > Math.abs(delta[1]) ? [p.point[0], base[1]] : [base[0], p.point[1]], snapped: false};
  }

  function hits(p) {
    ctx.lineWidth = 12;
    ctx.setLineDash([]);
    const objects = [], residual = [];
    for (let i = drawn.length-1; i >= 0; i--) {
      const d = drawn[i];
      const hit = d.filled && ctx.isPointInPath(d.outline, p[0]*ratio, p[1]*ratio, d.rule || 'nonzero') ||
        ctx.isPointInStroke(d.outline, p[0]*ratio, p[1]*ratio);
      if (hit) (d.residual ? residual : objects).push(d.id);
    }
    return [...new Set([...objects, ...residual])];
  }

  function handles(entity) {
    const handles = [];
    for (const [field, value] of Object.entries(entity.props)) {
      if (field === 'vertices' && value.length <= 64) {
        handles.push(...value.map((p, index) => ({field, index, point: p.slice(0, 2)})));
      } else if (field !== 'major_axis' && hasPoint(value)) {
        const anchor = entity.type === 'TEXT' && field === 'insert' ? entity.paths[0]?.at : null;
        handles.push({field, point: anchor || value});
      }
    }
    return [...handles, ...curveHandles(entity)];
  }

  function adjusted(point, next) {
    const delta = sub(next, point);
    if (!scene.ortho) return delta;
    return Math.abs(delta[0]) >= Math.abs(delta[1]) ? [delta[0], 0] : [0, delta[1]];
  }

  canvas.addEventListener('pointerdown', event => {
    if (!scene || scene.busy || ![0, 1].includes(event.button)) return;
    event.preventDefault();
    canvas.focus({preventScroll: true});
    const pixel = relative(event), world = toWorld(pixel), tool = scene.tool;
    const hit = tool === 'select' || tool === 'move' ? hits(pixel) : [];
    if (event.button === 1 || tool === 'pan' || scene.hand) {
      drag = {type: 'pan', start: pixel, x, y};
    } else if (tool === 'select') {
      const id = scene.selected.size === 1 ? [...scene.selected][0] : null;
      const handle = id && !event.shiftKey && !event.altKey && handles(scene.entities.get(id))
        .find(h => dist(pixel, toScreen(h.point)) <= 6);
      drag = handle ? {type: 'handle', id, handle, start: pixel}
        : {type: 'box', hit, start: pixel, now: pixel, shift: event.shiftKey, cycle: event.altKey};
    } else if (tool === 'move') {
      if (hit[0] && !scene.selected.has(hit[0])) controls.pick(hit[0], false);
      drag = {type: 'move', start: pixel, world};
    } else {
      const pick = constrained(findPoint(pixel));
      controls.point(pick.point);
    }
    if (drag) canvas.setPointerCapture(event.pointerId);
  });

  canvas.addEventListener('pointermove', event => {
    if (!scene) return;
    const p = relative(event);
    if (drag?.type === 'pan') {
      x = drag.x+p[0]-drag.start[0];
      y = drag.y+p[1]-drag.start[1];
    }
    if (drag?.type === 'box') drag.now = p;
    hover = drag?.type === 'handle' || !['select', 'pan', 'move'].includes(scene.tool)
      ? constrained(findPoint(p, drag?.id)) : null;
    controls.coords(hover?.point || toWorld(p));
    if (drag || hover) paint();
  });

  canvas.addEventListener('pointerup', event => {
    if (!drag) return;
    const operation = drag, p = relative(event), length = dist(operation.start, p);
    drag = null;
    if (operation.type === 'box') {
      if (length < 5) {
        const choices = operation.hit;
        const index = operation.cycle ? choices.findIndex(id => scene.selected.has(id)) + 1 : 0;
        controls.pick(choices.length ? choices[index % choices.length] : null, operation.shift);
      } else {
        const start = operation.start;
        const inside = point => {
          const [a, b] = toScreen(point);
          return a >= Math.min(start[0], p[0]) && a <= Math.max(start[0], p[0]) &&
            b >= Math.min(start[1], p[1]) && b <= Math.max(start[1], p[1]);
        };
        const ids = [...scene.entities.values()].filter(e => visible(e) && e.paths.length &&
          e.paths.every(path => (path.points || [path.at]).every(inside))).map(e => e.id);
        controls.box(ids, operation.shift);
      }
    } else if (length >= 3 && operation.type === 'move') {
      controls.move(adjusted(operation.world, toWorld(p)));
    } else if (length >= 3 && operation.type === 'handle') {
      const point = findPoint(p, operation.id).point;
      controls.handle(operation.id, operation.handle, point);
    }
    hover = null;
    paint();
  });

  canvas.addEventListener('pointercancel', () => { drag = hover = null; paint(); });
  canvas.addEventListener('pointerleave', () => { if (!drag) { hover = null; paint(); } });
  canvas.addEventListener('wheel', event => {
    if (!scene) return;
    event.preventDefault();
    zoom(Math.exp(Math.max(-1.6, Math.min(1.6, -event.deltaY * .0016))), relative(event));
  }, {passive: false});
  return {start, update, fit, zoom, center, scale: () => scale};
}
