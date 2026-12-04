const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function checkStar(page, base, path, errors, automatic = false) {
  const drawing = await (await page.request.get(base + path)).json();
  const types = [...new Set(drawing.entities.map(e => e.type))].sort();
  assert.deepEqual(types, ['ARC', 'DIMENSION', 'LINE', 'LWPOLYLINE', 'SOLID', 'TEXT']);
  assert(drawing.entities.every(e => Object.keys(e.props).length && e.paths.length));
  await page.locator('#cad-objects summary').click();

  const select = async id => {
    await page.locator('#cad-object-search').fill(id);
    await page.locator('#cad-object-list').getByRole('button', {
      name: new RegExp(' · ' + id + '(?: · |$)'),
    }).click();
  };
  const fieldByType = {ARC: 'radius', DIMENSION: 'b-x', LINE: 'end-x',
    LWPOLYLINE: 'vertices', SOLID: 'vertices', TEXT: 'text'};
  for (const type of types) {
    const entity = drawing.entities.find(e => e.type === type && !drawing.layers[e.layer].off &&
      (type !== 'SOLID' || e.layer === 'UNRESOLVED_INK'));
    await select(entity.id);
    const input = page.locator('#cad-prop-' + fieldByType[type]);
    const original = await input.inputValue();
    const edited = ['SOLID', 'LWPOLYLINE'].includes(type)
      ? original.replace(/^[-+\d.e]+/i, value => String(Number((Number(value) + 0.5).toFixed(10))))
      : type === 'TEXT' ? original + ' проверка' : String(Number((Number(original) + 2).toFixed(10)));
    await input.fill(edited);
    await page.locator('#cad-apply').click();
    assert.equal(await input.inputValue(), edited);
    await page.locator('#cad-undo').click();
    assert.equal(await input.inputValue(), original);
    await page.locator('#cad-redo').click();
    assert.equal(await input.inputValue(), edited);
    await page.locator('#cad-canvas').focus();
    await page.keyboard.press('Control+z');
    assert.equal(await input.inputValue(), original);
  }
  for (const [id, layer] of [['1CB', 'PART_CV'], ['3AB', 'TITLE_GRID_CV']]) {
    const contour = drawing.entities.find(e => e.type === 'LINE' && (automatic || e.id === id) && e.layer === layer);
    assert(contour, layer);
    await select(contour.id);
    const selector = page.locator('#cad-layer');
    assert.equal(await selector.inputValue(), layer);
    const end = page.locator('#cad-prop-end-y');
    const prior = await end.inputValue();
    const adjusted = String(Number((Number(prior) + 2).toFixed(10)));
    await end.fill(adjusted);
    await selector.selectOption('CAD_THIN');
    await page.locator('#cad-apply').click();
    assert.equal(await end.inputValue(), adjusted);
    assert.equal(await selector.inputValue(), 'CAD_THIN');
    await page.locator('#cad-undo').click();
    assert.equal(await end.inputValue(), prior);
    assert.equal(await selector.inputValue(), layer);
  }
  const dimension = drawing.entities.find(e => e.type === 'DIMENSION' && e.props.kind === 'linear' &&
    e.paths.some(p => p.text === '20'));
  assert(dimension.paths.filter(p => p.fill).length === 2 && dimension.paths.some(p => p.text === '20'));
  if (automatic) {
    const level = dimension.props.position[1];
    for (const [x, y] of [dimension.props.a, dimension.props.b]) {
      assert(dimension.paths.some(p => !p.fill && p.points?.length === 2 &&
        p.points.every(q => Math.abs(q[0] - x) < .02) && Math.min(...p.points.map(q => q[1])) < level - 5));
      assert(!drawing.entities.some(e => e.type === 'LINE' && !drawing.layers[e.layer].off &&
        [e.props.start, e.props.end].every(p => Math.abs(p[0] - x) < 1.75 && p[1] >= level - 17 && p[1] <= y + 2)));
    }
  }
  await select(dimension.id);
  await page.locator('#cad-delete').click();
  assert.equal(await page.locator('#cad-redo').isDisabled(), true);
  await page.locator('#cad-object-list button').getByText('Размер', {exact: false}).waitFor({state: 'hidden'});
  await page.locator('#cad-undo').click();
  await page.locator('#cad-canvas').focus();
  await page.keyboard.press('Control+Shift+Z');
  await page.locator('#cad-object-list button').getByText('Размер', {exact: false}).waitFor({state: 'hidden'});
  await page.locator('#cad-undo').click();
  assert.match(await page.locator('#cad-measurement').textContent(), automatic ? /134$/ : /20$/);
  const angles = drawing.entities.filter(e => e.type === 'DIMENSION' && e.props.kind === 'angular');
  assert.equal(angles.length, 2);
  for (const angle of angles) {
    assert.equal(angle.paths.filter(p => p.fill).length, 2);
    assert(angle.paths.some(p => /^60(?:\.0+)?°$/.test(p.text)));
    await select(angle.id);
    assert.match(await page.locator('#cad-measurement').textContent(), /60(?:\.0+)?°$/);
    const offset = page.locator('#cad-prop-position-x');
    const prior = await offset.inputValue();
    const edited = String(Number((Number(prior) + 2).toFixed(10)));
    await offset.fill(edited);
    await page.locator('#cad-apply').click();
    assert.equal(await offset.inputValue(), edited);
    await page.locator('#cad-undo').click();
    assert.equal(await offset.inputValue(), prior);
  }
  if (automatic) {
    const local = drawing.entities.filter(e => e.type === 'DIMENSION' && e.props.text === '31');
    assert.equal(local.length, 2);
    assert(local.every(e => e.props.kind === 'linear' && e.paths.filter(p => p.fill).length === 2));
    const radial = drawing.entities.filter(e => e.type === 'DIMENSION' && e.props.kind === 'diameter');
    assert.deepEqual(radial.map(e => e.props.text).sort(), ['%%c118', '%%c58']);
    for (const item of radial) {
      assert(item.props.shelf_length > 50);
      assert(item.paths.some(p => p.text && p.angle === 0));
      const arc = drawing.entities.find(e => e.id === item.props.source);
      assert.equal(arc.type, 'ARC');
      assert.equal(item.paths.filter(p => p.fill).length, 2);
      const {center, radius: arcRadius, start_angle: start, end_angle: end} = arc.props;
      const [x, y] = item.props.b;
      const direction = Math.atan2(y-center[1], x-center[0])*180/Math.PI;
      const slack = 2.5/arcRadius*180/Math.PI;
      const positive = n => ((n % 360) + 360) % 360;
      assert(positive(direction-start+slack) <= positive(end-start)+2*slack);
      await select(item.id);
      const readMeasurement = async () => Number((await page.locator('#cad-measurement').textContent()).match(/[\d.]+$/)[0]);
      const initial = await readMeasurement();
      await select(arc.id);
      const radius = page.locator('#cad-prop-radius');
      const prior = await radius.inputValue();
      await radius.fill(String(Number(prior)+2));
      await page.locator('#cad-apply').click();
      await select(item.id);
      assert.equal(await page.locator('#cad-dimension-link').isVisible(), true);
      assert(Math.abs(await readMeasurement()-initial-4) < .02);
      await page.locator('#cad-undo').click();
      assert.equal(await radius.inputValue(), prior);
    }
    const linked = radial.find(e => e.props.text === '%%c58');
    const contour = drawing.entities.find(e => e.id === linked.props.source);
    await page.locator('#cad-fit').click();
    const canvas = await page.locator('#cad-canvas').boundingBox();
    const [left, bottom, right, top] = drawing.render_box;
    const scale = Math.min(canvas.width / (right - left + 16), canvas.height / (top - bottom + 16)) * .96;
    const contact = linked.props.b;
    const contactPixel = [canvas.x + canvas.width / 2 + (contact[0] - (left + right) / 2) * scale,
      canvas.y + canvas.height / 2 - (contact[1] - (bottom + top) / 2) * scale];
    await page.mouse.move(...contactPixel);
    await page.mouse.wheel(0, -900);
    const arrow = linked.paths.find(p => p.fill && p.points.some(([x, y]) => Math.hypot(x-contact[0], y-contact[1]) < .02));
    assert(arrow);
    const center = arrow.points.reduce(([x, y], p) => [x + p[0] / arrow.points.length,
      y + p[1] / arrow.points.length], [0, 0]);
    const zoom = Math.exp(900 * .0016);
    await page.mouse.click(contactPixel[0] + (center[0] - contact[0]) * scale * zoom,
      contactPixel[1] - (center[1] - contact[1]) * scale * zoom);
    assert.equal(await page.locator('#cad-prop-text').inputValue(), '%%c58');
    await page.keyboard.down('Alt');
    const info = page.locator('#cad-selection-info');
    for (let i = 0; i < 10; i++) {
      await page.mouse.click(...contactPixel);
      if ((await info.textContent()).includes(contour.id)) break;
    }
    await page.keyboard.up('Alt');
    assert((await info.textContent()).includes(contour.id));
    assert(Math.abs(Number(await page.locator('#cad-prop-radius').inputValue()) - contour.props.radius) < 1e-8);
    await select(contour.id);
    const radius = page.locator('#cad-prop-radius');
    await radius.fill(String(contour.props.radius + 2));
    await page.locator('#cad-apply').click();
    const download = page.waitForEvent('download');
    await page.locator('#cad-save').click();
    const zip = await download;
    assert.match(zip.suggestedFilename(), /\.zip$/);
    if (process.env.CAD_TEST_EXPORT) await zip.saveAs(process.env.CAD_TEST_EXPORT);
    await page.locator('#cad-save:enabled').waitFor();
    await page.locator('#cad-close').click();
    await page.locator('#edit-cad').click();
    await page.locator('#cad-save:enabled').waitFor();
    const revised = await (await page.request.get(base + path)).json();
    assert.notEqual(revised.revision_id, drawing.revision_id);
    const edited = revised.entities.find(e => e.type === 'DIMENSION' && e.props.text === linked.props.text &&
      e.props.source === contour.id);
    assert(edited);
    assert(Math.abs(edited.props.shelf_length - linked.props.shelf_length) < .02);
    assert(edited.paths.some(p => p.text && p.angle === 0));
    const anchor = revised.entities.find(e => e.id === edited.props.source);
    assert.equal(anchor.id, contour.id);
    assert(Math.abs(anchor.props.radius - contour.props.radius - 2) < 1e-8);
    const [x, y] = edited.props.b;
    assert(Math.abs(Math.hypot(x - anchor.props.center[0], y - anchor.props.center[1]) - anchor.props.radius) < .02);
  }
  if (process.env.CAD_TEST_SCREENSHOT) await page.screenshot({path: process.env.CAD_TEST_SCREENSHOT});
  assert.deepEqual(errors, []);
  console.log(`PASS: Star, all six DXF types, contour and thin lines, 20 and ${angles.length} angular dimensions, undo/redo.`);
}

async function checkLid(page, base, path, errors) {
  const drawing = await (await page.request.get(base + path)).json();
  const dimensions = drawing.entities.filter(e => e.type === 'DIMENSION');
  assert.deepEqual(dimensions.map(e => e.props.text).sort(), ['10', '20', '42', '47']);
  const item = dimensions.find(e => e.props.text === '47');
  assert.equal(item.paths.filter(p => p.fill).length, 2);
  await page.locator('#cad-objects summary').click();
  await page.locator('#cad-object-search').fill(item.id);
  await page.locator('#cad-object-list').getByRole('button', {name: new RegExp(' · ' + item.id + ' · 47')}).click();
  const input = page.locator('#cad-prop-text');
  await input.fill('47*');
  await page.locator('#cad-apply').click();
  await page.locator('#cad-undo').click();
  assert.equal(await input.inputValue(), '47');
  await page.locator('#cad-redo').click();
  assert.equal(await input.inputValue(), '47*');
  const reviewedLine = drawing.entities.find(e => e.type === 'LINE' && drawing.role_layers.includes(e.layer) &&
    !drawing.layers[e.layer].off && !e.role_confirmed);
  assert(reviewedLine);
  await page.locator('#cad-object-search').fill(reviewedLine.id);
  await page.locator('#cad-object-list').getByRole('button', {
    name: new RegExp(' · ' + reviewedLine.id + '(?: · |$)'),
  }).click();
  await page.locator('#cad-confirm-role').click();
  const download = page.waitForEvent('download');
  await page.locator('#cad-save').click();
  const zip = await download;
  assert.match(zip.suggestedFilename(), /\.zip$/);
  if (process.env.CAD_TEST_EXPORT) await zip.saveAs(process.env.CAD_TEST_EXPORT);
  await page.locator('#cad-save:enabled').waitFor();
  await page.locator('#cad-close').click();
  await page.locator('#edit-cad').click();
  await page.locator('#cad-save:enabled').waitFor();
  const revised = await (await page.request.get(base + path)).json();
  assert.notEqual(revised.revision_id, drawing.revision_id);
  assert(revised.entities.some(e => e.type === 'DIMENSION' && e.props.text === '47*'));
  assert(revised.entities.some(e => e.id === reviewedLine.id && e.layer === reviewedLine.layer && e.role_confirmed));
  assert.deepEqual(errors, []);
  console.log('PASS: Lid dimensions, edit, undo/redo, ZIP and saved revision reopened.');
}

async function main() {
  const [base, jobOrUpload, input] = process.argv.slice(2);
  assert(base && jobOrUpload && (jobOrUpload !== '--upload' || input),
    'Usage: node tests/cad_editor_browser.cjs BASE_URL JOB_ID [--star | --recognized-star | --recognized-lid] | BASE_URL --upload SMOKE_PNG');
  const browser = await chromium.launch({headless: true,
    executablePath: process.env.CAD_TEST_CHROME || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 900}, deviceScaleFactor: 1.5});
    const errors = [];
    page.on('pageerror', error => errors.push(error.stack || error.message));
    const open = async () => {
      await page.locator('#edit-cad').click();
      await page.locator('#cad-save:enabled').waitFor();
    };
    let job = jobOrUpload;
    if (jobOrUpload === '--upload') {
      await page.goto(base + '/');
      await page.getByRole('button', {name: 'Как это работает'}).click();
      assert.match(await page.locator('#help-dialog').textContent(), /добавляет скан и оба DXF/);
      await page.locator('#help-dialog [data-close-dialog]').first().click();
      await page.locator('#file-input').setInputFiles(input);
      await page.locator('#submit-upload').click();
      await page.waitForURL(url => new URLSearchParams(url.hash.slice(1)).has('job'));
      job = new URLSearchParams(new URL(page.url()).hash.slice(1)).get('job');
      await page.locator('#edit-cad:enabled').waitFor({timeout: 180000});
    } else {
      await page.goto(base + '/#job=' + job + '&version=1');
    }
    const path = '/v1/jobs/' + job + '/versions/1/pages/0/cad-editor';
    await open();
    if (input === '--star') return await checkStar(page, base, path, errors);
    if (input === '--recognized-star') return await checkStar(page, base, path, errors, true);
    if (input === '--recognized-lid') return await checkLid(page, base, path, errors);
    const commands = await page.evaluate(async () => {
      const {annotationFromSelection, curveHandles, frameFromSelection, fromPoints, joinLines, splitEntity, withHandle} =
        await import('/demo/assets/cad-editor-shapes.js');
      const line = (start, end) => ({type: 'LINE', props: {start, end}, layer: 'PART_CV',
        linetype: 'BYLAYER', lineweight: -1});
      const joined = joinLines([line([0,0], [10,0]), line([20,0], [10,0])]);
      const edges = [line([.1,0], [99.9,0]), line([100,.1], [100,59.9]),
        line([99.9,60], [.1,60]), line([0,59.9], [0,.1])];
      const circle = fromPoints('CIRCLE', [[0,0], [5,0]], 1);
      const [grip] = curveHandles(circle);
      const shaft = line([23,0], [77,0]);
      const arrow = (tip, x) => ({type: 'SOLID', props: {vertices: [tip, [x,-2], [x,2]]}});
      const arrows = [arrow([0,0], 23), arrow([100,0], 77)];
      return {resized: withHandle(circle, grip, [8,6]).props.radius,
        dimension: annotationFromSelection([shaft, ...arrows]).entity.props,
        unrelated: annotationFromSelection([shaft, arrows[0], arrow([100,30], 77)]),
        vertices: joined.props.vertices, split: splitEntity(joined).map(e => e.type),
        curve: splitEntity({...joined, props: {vertices: [[0,0,0,0,.5], [10,0]], closed: false}})[0].type,
        frame: frameFromSelection(edges).props,
        disconnected: frameFromSelection([...edges.slice(0,3), line([-10,60], [-10,0])]),
        frameLayer: fromPoints('FRAME_RECT', [[0,0], [100,60]], 1).layer};
    });
    assert.deepEqual(commands, {resized: 10,
      dimension: {kind: 'linear', a: [0,0], b: [100,0], position: [50,0], angle: 0, text: '<>'},
      unrelated: null, vertices: [[0,0], [10,0], [20,0]], split: ['LINE', 'LINE'], curve: 'ARC',
      frame: {vertices: [[100,0], [100,60], [0,60], [0,0]], closed: true},
      disconnected: null, frameLayer: 'FRAME_CV'});
    assert.equal(await page.locator('#cad-editor').evaluate(e => getComputedStyle(e).colorScheme), 'dark');
    const original = await (await page.request.get(base + path)).json();
    const context = await page.locator('#cad-context').textContent();
    assert.match(context, /лист 1/);
    assert.equal(await page.locator('#cad-source').isChecked(), true);
    await page.locator('#cad-opacity').fill('70');
    await page.locator('#cad-source').uncheck();
    await page.locator('#cad-source').check();
    await page.locator('#cad-snap').uncheck();

    const point = async ([x, y]) => {
      await page.locator('#cad-x').fill(String(x));
      await page.locator('#cad-y').fill(String(y));
      await page.locator('#cad-point-form button').click();
    };
    const create = async (selector, type, points) => {
      await page.locator(selector).selectOption(type);
      for (const p of points) await point(p);
    };

    await create('#cad-geometry', 'LINE', [[80, 65], [115, 65]]);
    await page.locator('#cad-layer').selectOption('AXES_CV');
    await page.locator('#cad-linetype').selectOption('CENTER');
    await page.locator('#cad-weight').selectOption('13');
    await page.locator('#cad-apply').click();

    // Select the line on the canvas, then move its end grip.
    const bounds = await page.locator('#cad-canvas').boundingBox();
    const [left, bottom, right, top] = original.render_box;
    const scale = Math.min(bounds.width / (right-left+16), bounds.height / (top-bottom+16)) * .96;
    const screen = ([x,y]) => [bounds.x+bounds.width/2+(x-(left+right)/2)*scale,
      bounds.y+bounds.height/2-(y-(top+bottom)/2)*scale];
    await page.mouse.click(...screen([75, 50]));
    await page.mouse.click(...screen([99, 65]));
    assert.match(await page.locator('#cad-selection-info').textContent(), /Отрезок/);
    const selectedPixel = screen([102,65]);
    await page.waitForFunction(([x,y]) => {
      const canvas = document.getElementById('cad-canvas'), box = canvas.getBoundingClientRect();
      const ratio = canvas.width / box.width, context = canvas.getContext('2d');
      const data = context.getImageData(Math.round((x-box.left)*ratio)-8, Math.round((y-box.top)*ratio)-5, 16, 10).data;
      for (let i = 0; i < data.length; i += 4) if (data[i] < 60 && data[i+1] > 75 && data[i+2] > 165) return true;
      return false;
    }, selectedPixel);
    await page.mouse.move(...screen([115,65]));
    await page.mouse.down();
    await page.mouse.move(...screen([120,68]), {steps: 5});
    await page.mouse.up();
    const updatedEnd = Number(await page.locator('#cad-prop-end-x').inputValue());
    assert(updatedEnd > 118 && updatedEnd < 122, updatedEnd);
    await page.locator('#cad-undo').click();
    assert.equal(await page.locator('#cad-prop-end-x').inputValue(), '115');
    await page.locator('#cad-redo').click();
    assert.equal(Number(await page.locator('#cad-prop-end-x').inputValue()), updatedEnd);

    await create('#cad-geometry', 'ARC', [[85,99], [100,110], [115,99]]);
    await page.locator('#cad-layer').selectOption('CAD_HIDDEN');
    await page.locator('#cad-apply').click();
    await create('#cad-geometry', 'MTEXT', [[80,43]]);
    await page.locator('#cad-prop-text').fill('Контроль CAD\nРадиус R10');
    await page.locator('#cad-apply').click();
    await create('#cad-dimension', 'radius', [[190,65], [200,65], [210,80]]);
    await create('#cad-dimension', 'arc_length', [[220,60], [230,60], [220,70], [232,72]]);
    await create('#cad-geometry', 'CIRCLE', [[260,65], [264,65]]);
    await page.locator('#cad-delete').click();
    await page.locator('#cad-undo').click();
    assert.match(await page.locator('#cad-selection-info').textContent(), /Окружность/);
    await page.locator('#cad-redo').click();

    await create('#cad-geometry', 'ARC', [[350,65], [347.0710678119,72.0710678119], [340,75]]);
    await create('#cad-geometry', 'TEXT', [[347,80]]);
    await page.locator('#cad-prop-text').fill('90°');
    await page.locator('#cad-apply').click();
    await page.locator('#cad-objects summary').click();
    await page.locator('#cad-object-search').fill('new-7');
    await page.locator('#cad-object-list button').click();
    await page.locator('#cad-object-search').fill('new-8');
    await page.locator('#cad-object-list button').click({modifiers: ['Shift']});
    await page.locator('#cad-combine-dimension').click();
    assert.equal(await page.locator('#cad-prop-text').inputValue(), '<>');
    await page.locator('#cad-prop-text').fill('Контроль 90°');
    await page.locator('#cad-apply').click();
    await create('#cad-geometry', 'LINE', [[390,80], [450,80]]);
    await page.locator('#cad-layer').selectOption('DIMENSION_LINES_CV');
    await page.locator('#cad-apply').click();
    await create('#cad-geometry', 'LINE', [[390,65], [390,82]]);
    await create('#cad-geometry', 'LINE', [[450,65], [450,82]]);
    await create('#cad-geometry', 'TEXT', [[415,85]]);
    await page.locator('#cad-prop-text').fill('60');
    await page.locator('#cad-apply').click();
    for (const [index, id] of ['new-10', 'new-11', 'new-12', 'new-13'].entries()) {
      await page.locator('#cad-object-search').fill(id);
      await page.locator('#cad-object-list button').click({modifiers: index ? ['Shift'] : []});
    }
    await page.locator('#cad-combine-dimension').click();
    assert.equal(await page.locator('#cad-prop-text').inputValue(), '<>');
    await page.locator('#cad-prop-text').fill('Проверено <>');
    await page.locator('#cad-apply').click();
    await create('#cad-geometry', 'MULTILEADER', [[550,68], [565,94], [585,94]]);
    await page.locator('#cad-prop-text').fill('Резьба\nМ12');
    await page.locator('#cad-apply').click();
    await create('#cad-geometry', 'CIRCLE', [[500,65], [510,65]]);
    await create('#cad-geometry', 'TEXT', [[530,86]]);
    await page.locator('#cad-prop-text').fill('⌀20');
    await page.locator('#cad-apply').click();
    await page.locator('#cad-object-search').fill('new-16');
    await page.locator('#cad-object-list button').click();
    await page.locator('#cad-object-search').fill('new-17');
    await page.locator('#cad-object-list button').click({modifiers: ['Shift']});
    await page.locator('#cad-combine-dimension').click();
    assert.equal(await page.locator('#cad-prop-text').inputValue(), '<>');
    await page.locator('#cad-prop-text').fill('⌀20 H7');
    await page.locator('#cad-apply').click();
    const frameSides = original.entities.filter(e => e.type === 'LINE' && e.layer === 'FRAME_CV');
    assert.equal(frameSides.length, 4);
    for (const [index, edge] of frameSides.entries()) {
      await page.locator('#cad-object-search').fill(edge.id);
      await page.locator('#cad-object-list').getByRole('button', {name: 'Отрезок · ' + edge.id, exact: true})
        .click({modifiers: index ? ['Shift'] : []});
    }
    await page.locator('#cad-make-frame').click();
    assert.equal(await page.locator('#cad-prop-closed').isChecked(), true);
    await page.locator('#cad-linetype').selectOption('CONTINUOUS');
    await page.locator('#cad-weight').selectOption('50');
    await page.locator('#cad-apply').click();
    await page.locator('#cad-object-search').fill('new-1');
    await page.locator('#cad-object-list').getByRole('button', {name: 'Отрезок · new-1', exact: true}).click();
    await page.locator('#cad-dimension').selectOption('aligned');
    assert.match(await page.locator('#cad-tool-hint').textContent(), /Положение размерной линии/);
    await point([112,84]);
    assert.equal(await page.locator('#cad-prop-text').inputValue(), '<>');
    assert.match(await page.locator('#cad-dimension-link').textContent(), /new-1/);
    await page.locator('#cad-prop-text').fill('40');
    await page.locator('#cad-use-measurement').click();
    assert.equal(await page.locator('#cad-prop-text').inputValue(), '<>');
    await page.locator('#cad-apply').click();
    await page.locator('#cad-object-search').fill('new-1');
    await page.locator('#cad-object-list').getByRole('button', {name: 'Отрезок · new-1', exact: true}).click();
    await page.locator('#cad-prop-end-x').fill('130');
    await page.locator('#cad-prop-end-y').fill('65');
    await page.locator('#cad-apply').click();
    await page.locator('#cad-object-search').fill('new-20');
    await page.locator('#cad-object-list').getByRole('button', {name: /^Размер · new-20(?: · |$)/}).click();
    assert.match(await page.locator('#cad-measurement').textContent(), /50$/);
    await create('#cad-geometry', 'HATCH', [[155,105], [199,105], [199,151], [155,151]]);
    await page.locator('#cad-finish-shape').click();
    await page.locator('#cad-prop-pattern_angle').fill('37');
    await page.locator('#cad-apply').click();
    const solid = page.locator('#cad-prop-solid_fill');
    await solid.check();
    await page.locator('#cad-apply').click();
    await page.locator('#cad-undo').click();
    assert.equal(await solid.isChecked(), false);
    assert.equal(await page.locator('#cad-prop-pattern_angle').inputValue(), '37');
    await page.locator('#cad-redo').click();
    assert.equal(await solid.isChecked(), true);
    await page.locator('#cad-undo').click();
    assert.equal(await page.locator('#cad-share').count(), 0);
    const downloaded = page.waitForEvent('download');
    await page.locator('#cad-save').click();
    const file = await downloaded;
    assert.match(file.suggestedFilename(), /\.zip$/);
    assert.equal(await file.failure(), null);
    assert.match(await page.locator('#cad-status').textContent(), /пара зарегистрирована/);
    const final = await (await page.request.get(base + path)).json();
    assert(final.shared && final.revision_id && final.revision_id !== original.revision_id);
    const separate = page.waitForEvent('download');
    await page.locator('#cad-download-windows').click();
    const windowsDxf = await separate;
    assert.match(windowsDxf.suggestedFilename(), /\.dxf$/);
    assert.equal(await windowsDxf.failure(), null);
    const fresh = final.entities.filter(e => !original.entities.some(old => e.id === old.id));
    const axis = fresh.find(e => e.type === 'LINE' && e.layer === 'AXES_CV' && e.linetype === 'CENTER');
    assert.deepEqual(axis.props.end, [130,65]);
    assert(fresh.some(e => e.type === 'ARC' && e.layer === 'CAD_HIDDEN'));
    assert(fresh.some(e => e.type === 'MTEXT' && e.props.text === 'Контроль CAD\nРадиус R10'));
    assert(fresh.some(e => e.type === 'DIMENSION' && e.props.kind === 'radius'));
    assert(fresh.some(e => e.type === 'DIMENSION' && e.props.kind === 'angular' &&
      e.props.text === 'Контроль 90°' && e.paths.some(p => p.text === 'Контроль 90°')));
    assert(fresh.some(e => e.type === 'DIMENSION' && e.props.kind === 'linear' &&
      e.props.text === 'Проверено <>' && e.paths.some(p => p.text === 'Проверено 60')));
    assert(fresh.some(e => e.type === 'DIMENSION' && e.props.kind === 'diameter' && e.props.text === '⌀20 H7'));
    const linked = fresh.find(e => e.type === 'DIMENSION' && e.props.kind === 'aligned' && e.props.source === axis.id);
    assert(linked.props.text === '<>' && linked.paths.some(p => p.text === '50'));
    assert(fresh.some(e => e.type === 'MULTILEADER' && e.props.text === 'Резьба\nМ12' &&
      e.paths.some(p => p.text === 'Резьба\nМ12')));
    assert(!fresh.some(e => e.type === 'TEXT' && e.props.text === '90°'));
    assert(fresh.some(e => e.type === 'ARC_DIMENSION'));
    const hatch = fresh.find(e => e.type === 'HATCH');
    assert(hatch && !hatch.props.solid_fill && hatch.props.pattern_angle === 37);
    assert.deepEqual(fresh.filter(e => e.type === 'CIRCLE').map(e => e.props.center), [[500, 65]]);
    const [frame] = fresh.filter(e => e.type === 'LWPOLYLINE' && e.layer === 'FRAME_CV');
    assert(frame.props.closed && frame.props.vertices.length === 4);
    assert.equal(frame.linetype, 'CONTINUOUS');
    assert.equal(frame.lineweight, 50);
    assert(!final.entities.some(e => frameSides.some(edge => edge.id === e.id)));
    assert.equal(final.entities.filter(e => e.layer === 'TITLE_GRID_CV').length,
      original.entities.filter(e => e.layer === 'TITLE_GRID_CV').length);
    const pair = await page.request.get(base + path + '/' + final.revision_id + '/training-pair');
    assert.equal(pair.status(), 200);
    assert.equal(pair.headers()['content-type'], 'application/zip');

    await page.locator('#cad-close').click();
    await open();
    assert.match(await page.locator('#cad-context').textContent(), /исправленная ревизия/);
    if (!await page.locator('#cad-objects').evaluate(e => e.open)) await page.locator('#cad-objects summary').click();
    await page.locator('#cad-object-search').fill(linked.id);
    await page.locator('#cad-object-list').getByRole('button', {name: new RegExp('^Размер · ' + linked.id + '(?: · |$)')}).click();
    assert.match(await page.locator('#cad-dimension-link').textContent(), new RegExp(axis.id + '$'));
    await page.locator('#cad-prop-b-x').fill('135');
    await page.locator('#cad-apply').click();
    assert.equal(await page.locator('#cad-dimension-link').count(), 0);
    assert.match(await page.locator('#cad-measurement').textContent(), /55$/);
    await page.locator('#cad-undo').click();
    assert.match(await page.locator('#cad-measurement').textContent(), /50$/);
    const second = page.waitForEvent('download');
    await page.locator('#cad-download').click();
    assert.equal(await (await second).failure(), null);
    if (process.env.CAD_TEST_SCREENSHOT_DESKTOP) await page.screenshot({path: process.env.CAD_TEST_SCREENSHOT_DESKTOP});
    await page.setViewportSize({width: 390, height: 844});
    const mobile = await page.locator('#cad-editor').boundingBox();
    assert(mobile.width <= 390 && mobile.height <= 844);
    if (process.env.CAD_TEST_SCREENSHOT) await page.screenshot({path: process.env.CAD_TEST_SCREENSHOT});

    await page.setViewportSize({width: 1440, height: 900});
    await create('#cad-geometry', 'TEXT', [[280,340]]);
    await page.locator('#cad-prop-text').fill('⌀10');
    await page.locator('#cad-prop-rotation').fill('35');
    await page.locator('#cad-apply').click();
    await create('#cad-geometry', 'LINE', [[280,337], [313,360]]);
    await create('#cad-dimension', 'diameter', [[550,360], [555,360], [567,382]]);
    const markedDownload = page.waitForEvent('download');
    await page.locator('#cad-save').click();
    assert.equal(await (await markedDownload).failure(), null);
    const marked = await (await page.request.get(base + path)).json();
    const extra = marked.entities.filter(e =>
      e.type === 'TEXT' && e.props.text === '⌀10' && e.props.rotation === 35 ||
      e.type === 'LINE' && e.props.start[0] === 280 && e.props.start[1] === 337 ||
      e.type === 'DIMENSION' && e.props.kind === 'diameter' && e.props.a[0] === 550);
    assert.equal(extra.length, 3);
    for (const [index, entity] of extra.entries()) {
      await page.locator('#cad-object-search').fill(entity.id);
      await page.locator('#cad-object-list').getByRole('button', {name: new RegExp(' · ' + entity.id + '(?: · |$)')})
        .click({modifiers: index ? ['Shift'] : []});
    }
    await page.locator('#cad-canvas').focus();
    await page.keyboard.press('Delete');
    const cleanedDownload = page.waitForEvent('download');
    await page.locator('#cad-save').click();
    assert.equal(await (await cleanedDownload).failure(), null);
    const cleaned = await (await page.request.get(base + path)).json();
    assert(!cleaned.entities.some(e => extra.some(item => e.id === item.id)));
    assert.deepEqual(cleaned.entities.find(e => e.id === frame.id), frame);
    assert.deepEqual(errors, []);
    console.log('PASS: browser upload, geometry, dimensions, text, deletion, undo/redo, DXF, pair and reopen.');
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
