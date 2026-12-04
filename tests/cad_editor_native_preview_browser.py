"""Run Edge against real editor/API with an in-memory revision store, never a live DB.

Usage: python tests/cad_editor_native_preview_browser.py --output <evidence-directory>
Requires Playwright and installed Edge. HTTP requests stay inside TestClient.
"""
import argparse
import asyncio
import json
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from playwright.async_api import async_playwright
from pytest import MonkeyPatch

from test_cad_editor_native_preview import memory_api
from cad_recovery import cad_editor_api_v1 as api
from cad_recovery import cad_editor_geometry_v1 as cad


async def run(output):
    output.mkdir(parents=True, exist_ok=True)
    errors, requests, preview_responses = [], [], []
    delay_next = 0
    fail_next = False
    monkeypatch = MonkeyPatch()
    app, rows, context, endpoint = memory_api(monkeypatch)
    assets = api.ASSETS
    html = ('<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/assets/cad-editor.css">'
            '<button id="download-dxf">DXF</button>' + (assets/'cad-editor.html').read_text('utf-8') +
            '<script type="module" src="/main.js"></script>')
    main = """
import {createCadEditor} from '/assets/cad-editor.js';
const request = async (path, options={}, blob=false) => {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error((await response.json()).detail || 'Request failed');
  return blob ? response.blob() : response.json();
};
createCadEditor({request, current:()=>({ready:true,jobId:JOB,version:1,page:0})});
""".replace('JOB', json.dumps(context['job_id']))
    with TestClient(app, client=('127.0.0.1', 50000), base_url='http://editor.test') as client:
        original = client.get(endpoint).json()
        dimension, spline = original['entities']
        async with async_playwright() as play:
            browser = await play.chromium.launch(channel='msedge', headless=True)
            page = await browser.new_page(viewport=dict(width=1400, height=950), accept_downloads=True)
            page.on('pageerror', lambda error: errors.append(str(error)))
            await page.add_init_script("""
window.cadText = [];
const fill = CanvasRenderingContext2D.prototype.fillText;
const clear = CanvasRenderingContext2D.prototype.clearRect;
CanvasRenderingContext2D.prototype.clearRect = function(...args) {
  if(this.canvas.id==='cad-canvas') window.cadText=[];
  return clear.apply(this,args);
};
CanvasRenderingContext2D.prototype.fillText = function(text,x,y,...args) {
  if(this.canvas.id==='cad-canvas') {
    const p=this.getTransform().transformPoint(new DOMPoint(x,y));
    window.cadText.push({text,at:[p.x,p.y]});
  }
  return fill.call(this,text,x,y,...args);
};
""")

            async def serve(route):
                nonlocal delay_next, fail_next
                request = route.request
                path = urlsplit(request.url).path
                if path == '/':
                    await route.fulfill(status=200, content_type='text/html', body=html)
                    return
                if path == '/main.js':
                    await route.fulfill(status=200, content_type='text/javascript', body=main)
                    return
                if path.startswith('/assets/'):
                    file = assets/path.rsplit('/', 1)[1]
                    if not file.is_file():
                        await route.fulfill(status=404)
                        return
                    body = file.read_bytes()
                    if file.name == 'cad-editor-canvas.js':
                        # Observe actual scene sent to Canvas without a production debug hook.
                        body = body.decode('utf-8').replace('scene = next;',
                            'scene = next; window.cadScene = next ? {entities:[...next.entities.values()], '
                            'selected:[...next.selected]} : null;').encode()
                    mime = {'.js':'text/javascript', '.css':'text/css', '.ttf':'font/ttf'}[file.suffix]
                    await route.fulfill(status=200, content_type=mime, body=body)
                    return
                if path.endswith('/preview'):
                    requests.append(json.loads(request.post_data))
                    delay, delay_next = delay_next, 0
                    failed, fail_next = fail_next, False
                    if delay:
                        await asyncio.sleep(delay)
                    if failed:
                        await route.fulfill(status=422, content_type='application/json', body=json.dumps({'detail':'Preview test failure'}))
                        return
                response = client.request(request.method, path + ('?'+urlsplit(request.url).query if urlsplit(request.url).query else ''),
                                          content=request.post_data_buffer, headers={k:v for k,v in request.headers.items()
                                          if k.lower() not in ('host', 'content-length')})
                if path.endswith('/preview') and response.status_code == 200:
                    preview_responses.append(response.json())
                try:
                    await route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)
                except Exception:
                    # Superseded fetch is intentionally aborted by the editor.
                    if not path.endswith('/preview'):
                        raise

            await page.route('http://editor.test/**', serve)
            await page.goto('http://editor.test/')
            await page.locator('#edit-cad').click()
            await page.locator('#cad-objects summary').click()

            async def select(handle):
                await page.locator('#cad-object-search').fill(handle)
                await page.locator('#cad-object-list button').filter(has_text=' · '+handle).first.click()

            async def ready():
                await page.wait_for_function("document.getElementById('cad-editor').dataset.preview==='ready' && !document.getElementById('cad-save').disabled")
                await page.wait_for_timeout(40)

            async def scene(handle):
                return await page.evaluate('id=>cadScene.entities.find(e=>e.id===id)', handle)

            await select(dimension['id'])
            # Undo back to the untouched document while a previous request is still in flight.
            delay_next = .8
            prior_requests = len(requests)
            await page.locator('#cad-prop-text').fill('UNDONE')
            await page.locator('#cad-apply').click()
            while len(requests) == prior_requests:
                await page.wait_for_timeout(30)
            await page.locator('#cad-undo').click()
            await ready()
            await page.wait_for_timeout(1000)
            assert (await scene(dimension['id']))['paths'] == dimension['paths']
            assert not await page.locator('#cad-status').inner_text()
            assert not rows
            await page.locator('#cad-prop-text').fill('100*')
            await page.locator('#cad-apply').click()
            await ready()
            edited = await scene(dimension['id'])
            assert edited['id'] == dimension['id']
            assert next(p for p in edited['paths'] if p.get('text') == '100*')['attachment'] == 5
            assert await page.evaluate('cadScene.selected') == [dimension['id']]
            await page.locator('#cad-fit').click()
            await page.wait_for_timeout(100)
            after_edit = await page.evaluate("cadText.find(p=>p.text==='100*')")
            await page.screenshot(path=str(output/'native-preview-edited.png'))
            await page.locator('#cad-undo').click()
            await ready()
            assert (await scene(dimension['id']))['props']['text'] == '100'
            assert (await scene(dimension['id']))['paths'] == dimension['paths']
            await page.locator('#cad-redo').click()
            await ready()
            assert (await scene(dimension['id']))['paths'] == edited['paths']

            await select(spline['id'])
            vertices = '0,-30\n40,5\n100,-30'
            await page.locator('#cad-prop-vertices').fill(vertices)
            await page.locator('#cad-apply').click()
            await ready()
            edited_spline = await scene(spline['id'])
            assert len(edited_spline['paths'][0]['points']) > 3
            assert edited_spline['paths'][0]['points'] != edited_spline['props']['vertices']
            await page.locator('#cad-undo').click()
            await ready()
            assert (await scene(spline['id']))['paths'] == spline['paths']
            await page.locator('#cad-redo').click()
            await ready()
            assert (await scene(spline['id']))['paths'] == edited_spline['paths']

            # Slow old request must not overwrite a newer edit (even after undo/redo).
            await select(dimension['id'])
            delay_next = .8
            prior_requests = len(requests)
            await page.locator('#cad-prop-text').fill('OLD')
            await page.locator('#cad-apply').click()
            while len(requests) == prior_requests:
                await page.wait_for_timeout(30)
            await page.locator('#cad-prop-text').fill('CURRENT')
            await page.locator('#cad-apply').click()
            await ready()
            await page.wait_for_timeout(1000)
            assert next(p['text'] for p in (await scene(dimension['id']))['paths'] if 'text' in p) == 'CURRENT'
            assert await page.evaluate('cadScene.selected') == [dimension['id']]

            # Failed preview cannot be silently saved; undo restores a usable editor.
            fail_next = True
            await page.locator('#cad-prop-text').fill('REJECTED')
            await page.locator('#cad-apply').click()
            await page.wait_for_function("document.getElementById('cad-editor').dataset.preview==='error'")
            assert await page.locator('#cad-save').is_disabled()
            assert 'Preview test failure' in await page.locator('#cad-status').inner_text()
            await page.locator('#cad-undo').click()
            await ready()
            assert next(p['text'] for p in (await scene(dimension['id']))['paths'] if 'text' in p) == 'CURRENT'

            # Save with properties still dirty waits for exact native layout first.
            await page.locator('#cad-prop-text').fill('100*')
            delay_next = .4
            await page.locator('#cad-save').click()
            await page.wait_for_function("document.getElementById('cad-editor').dataset.preview==='pending'")
            assert not rows and await page.locator('#cad-save').is_disabled()
            assert await page.locator('#cad-undo').is_disabled()
            assert await page.locator('.cad-workarea').evaluate('(node)=>node.inert')
            async with page.expect_download():
                await page.wait_for_function("document.getElementById('cad-context').textContent.includes('исправленная ревизия')")
            await ready()
            assert len(rows) == 1
            reopened = client.get(endpoint).json()
            final_dim = next(e for e in reopened['entities'] if e['type'] == 'DIMENSION')
            final_spline = next(e for e in reopened['entities'] if e['type'] == 'SPLINE')
            final_preview = {row['id']:row['paths'] for row in preview_responses[-1]['entities']}
            assert final_preview[dimension['id']] == final_dim['paths']
            assert final_preview[spline['id']] == final_spline['paths']
            assert final_spline['paths'] == edited_spline['paths']
            assert next(p for p in final_dim['paths'] if p.get('text') == '100*')['attachment'] == 5
            assert (await scene(final_dim['id']))['paths'] == final_dim['paths']
            await page.locator('#cad-fit').click()
            await page.wait_for_timeout(100)
            after_save = await page.evaluate("cadText.find(p=>p.text==='100*')")
            assert after_edit == after_save
            await page.screenshot(path=str(output/'native-preview-saved.png'))
            await page.locator('#cad-close').click()
            await page.locator('#edit-cad').click()
            await ready()
            await page.locator('#cad-fit').click()
            await page.wait_for_timeout(100)
            after_reopen = await page.evaluate("cadText.find(p=>p.text==='100*')")
            assert after_save == after_reopen
            assert (await scene(final_dim['id']))['paths'] == final_dim['paths']
            assert not errors, errors
            await page.screenshot(path=str(output/'native-preview-reopened.png'))
            await browser.close()
    monkeypatch.undo()
    result = dict(status='passed', browser='Microsoft Edge headless', revision_count=len(rows),
                  preview_requests=len(requests), spline_curve_points=len(final_spline['paths'][0]['points']),
                  native_dimension_text=next(p for p in final_dim['paths'] if 'text' in p),
                  canvas_after_edit=after_edit, canvas_after_save=after_save, canvas_after_reopen=after_reopen,
                  checks=['DIMENSION attachment/position parity', 'SPLINE native curve', 'edit undo redo',
                          'stale response suppression', 'undo all while preview pending',
                          'failed preview blocks save', 'dirty save waits for preview and locks edits',
                          'save/reopen native geometry parity', 'preview creates no revisions'], errors=errors)
    (output/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    asyncio.run(run(parser.parse_args().output))
