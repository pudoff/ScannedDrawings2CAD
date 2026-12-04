"""V33 display semantics with an isolated, installed-runtime renderer child."""
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from uuid import UUID

from fastapi import HTTPException
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from cad_recovery.comparison_display_v2 import DisplayComparisons
from cad_recovery.comparison_service_v1 import AttemptBudget, ComparisonLimit
from cad_recovery.dataset_layout_v1 import encoded
from cad_recovery.native_comparison_v1 import native_frame
from cad_recovery.unified_release_runtime_v1 import child_environment
from cad_recovery.web_correction_contract_v1 import decode

ROOT = Path(__file__).resolve().parents[3]


class UnifiedComparisons(DisplayComparisons):
    def _render(self, path, digest, render_box):
        # Coordinate conventions, rendering algorithm and resource bounds match
        # V33; only the child import/runtime boundary is replaced here.
        report = decode((path.parent/'report.json').read_bytes())
        exported = report['pages'][int(path.stem.split('-')[-1])-1].get('demo_export', {})
        if exported.get('mode') == 'native_annotations_draft':
            render_box, _ = native_frame(exported)
        if exported.get('mode') == 'reviewed_geometry':
            render_box = None
        with tempfile.TemporaryDirectory(prefix='unified-display-', dir=self.work) as directory:
            folder = Path(directory)
            if not folder.resolve().is_relative_to(self.work.resolve()):
                raise ValueError('Invalid derived directory')
            request, output = folder/'request.json', folder/'render.json'
            request.write_text(json.dumps(dict(path=str(path), sha256=digest, render_box=render_box)), encoding='utf-8')
            child = subprocess.Popen([sys.executable, '-I', '-S', '-B',
                str(ROOT/'scripts/render_unified_comparison_v1.py'), '--request', str(request), '--output', str(output)],
                cwd=ROOT, env=child_environment(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            budget = None
            try:
                budget = AttemptBudget(child, folder, self.files, SimpleNamespace(timeout_seconds=20,
                    max_output_bytes=32*1024**2, max_output_files=4), memory_MiB=512)
                with self.lock:
                    if self.stopped:
                        child.terminate()
                    self.children.add(child)
                try:
                    code = child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    return dict(status='unavailable', reason='render_timeout')
                if code or not output.is_file():
                    return dict(status='unavailable', reason='unsupported_or_limited_dxf')
                budget.check()
                if output.stat().st_size > 32*1024**2:
                    return dict(status='unavailable', reason='render_output_limit')
                value = json.loads(output.read_text(encoding='utf-8'))
                if value['dxf_sha256'] != digest:
                    raise ValueError('Render context mismatch')
                value['render_budget'] = budget.measurements()
                value['status'] = 'ready' if 'svg' in value else 'counts_only'
                return value
            finally:
                if budget is not None:
                    budget.stop()
                if child.poll() is None:
                    child.kill()
                    child.wait()
                with self.lock:
                    self.children.discard(child)


def install(api, values):
    comparisons, repo = UnifiedComparisons(values['storage']), values['queue']
    prior = api.router.lifespan_context
    api.state.unified_comparisons = comparisons

    @asynccontextmanager
    async def lifespan(app):
        try:
            async with prior(app):
                yield
        finally:
            comparisons.close()

    api.router.lifespan_context = lifespan
    base = '/v1/jobs/{job_id}/versions/{version}/pages/{page}/comparison'
    api.router.routes = [r for r in api.routes if getattr(r, 'path', None) not in (base, base+'/dxf.svg')]

    def bound(job, version, page):
        if version < 1 or not 0 <= page < 20:
            raise HTTPException(422, 'Invalid version/page')
        document, _ = repo.job(job)
        run = repo.run(job, version)
        if str(document['id']) != str(job) or str(run['job_id']) != str(job) or run['version'] != version:
            raise ValueError('Context mismatch')
        return {**run, 'input_sha256': document['input_sha256']}

    @api.get(base)
    async def description(job_id: UUID, version: int, page: int):
        run = await run_in_threadpool(bound, job_id, version, page)
        try:
            value = await run_in_threadpool(comparisons.describe, run, page)
        except ComparisonLimit as error:
            raise HTTPException(413, 'Comparison resource limit') from error
        body = encoded(value)
        sha = hashlib.sha256(body).hexdigest()
        return Response(body, media_type='application/json', headers={'Cache-Control': 'no-store',
            'ETag': '"'+sha+'"', 'X-Content-SHA256': sha, 'X-Content-Type-Options': 'nosniff'})

    @api.get(base+'/dxf.svg')
    async def svg(job_id: UUID, version: int, page: int):
        run = await run_in_threadpool(bound, job_id, version, page)
        body, value = await run_in_threadpool(comparisons.svg, run, page)
        return Response(body, media_type='image/svg+xml', headers={'ETag': value['dxf']['svg_sha256'],
            'Cache-Control': 'private, no-store', 'X-DXF-SHA256': value['dxf']['sha256'],
            'X-Content-SHA256': hashlib.sha256(body).hexdigest(),
            'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'"})
    return api
