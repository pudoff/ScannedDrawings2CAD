const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function main() {
  const [base, job] = process.argv.slice(2);
  assert(base && job, 'Usage: node tests/cad_editor_browser.cjs http://127.0.0.1:18182 JOB_ID');
  const browser = await chromium.launch({headless: true,
    executablePath: process.env.CAD_TEST_CHROME || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 900}, deviceScaleFactor: 1.5});
    const errors = [];
    page.on('pageerror', error => errors.push(error.stack || error.message));
    const path = '/v1/jobs/' + job + '/versions/1/pages/0/cad-editor';
    const open = async () => {
      await page.locator('#edit-cad').click();
      await page.locator('#cad-save:enabled').waitFor();
    };
    await page.goto(base + '/#job=' + job + '&version=1');
    await open();
    const commands = await page.evaluate(async () => {
      const {frameFromSelection, fromPoints, joinLines, splitEntity} = await import('/demo/assets/cad-editor-shapes.js');
      const line = (start, end) => ({type: 'LINE', props: {start, end}, layer: 'PART_CV',
        linetype: 'BYLAYER', lineweight: -1});
      const joined = joinLines([line([0,0], [10,0]), line([20,0], [10,0])]);
      const edges = [line([.1,0], [99.9,0]), line([100,.1], [100,59.9]),
        line([99.9,60], [.1,60]), line([0,59.9], [0,.1])];
      return {vertices: joined.props.vertices, split: splitEntity(joined).map(e => e.type),
        curve: splitEntity({...joined, props: {vertices: [[0,0,0,0,.5], [10,0]], closed: false}})[0].type,
        frame: frameFromSelection(edges).props,
        disconnected: frameFromSelection([...edges.slice(0,3), line([-10,60], [-10,0])]),
        frameLayer: fromPoints('FRAME_RECT', [[0,0], [100,60]], 1).layer};
    });
    assert.deepEqual(commands, {vertices: [[0,0], [10,0], [20,0]], split: ['LINE', 'LINE'], curve: 'ARC',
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
    await page.locator('#cad-share').check();
    const downloaded = page.waitForEvent('download');
    await page.locator('#cad-save').click();
    const file = await downloaded;
    assert.match(file.suggestedFilename(), /\.dxf$/);
    assert.equal(await file.failure(), null);
    assert.match(await page.locator('#cad-status').textContent(), /пара зарегистрирована/);
    const final = await (await page.request.get(base + path)).json();
    assert(final.shared && final.revision_id && final.revision_id !== original.revision_id);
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
    assert.deepEqual(errors, []);
    console.log('PASS: browser canvas selection and grip movement, geometry, dimensions, text, undo/redo, download, pair and reopen.');
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
