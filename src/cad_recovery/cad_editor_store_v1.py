"""Atomic, immutable CAD revisions and the per-document feedback ledger."""
from hashlib import sha256
from pathlib import Path
import io
import json
import struct

import numpy as np
from PIL import Image

from .cad_editor_geometry_v1 import DXF_LIMIT
from .comparison_frame_v1 import frame
from .native_comparison_v1 import native_frame
from .raster_stream_v2 import dimensions, RasterInputError

SCHEMA = 'cad_editor_v1'
DDL = """
CREATE SCHEMA IF NOT EXISTS cad_editor_v1;
CREATE TABLE IF NOT EXISTS cad_editor_v1.revisions (
    sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    id uuid UNIQUE NOT NULL,
    job_id uuid NOT NULL,
    version integer NOT NULL,
    page integer NOT NULL,
    request_sha text NOT NULL,
    metadata jsonb NOT NULL,
    dxf bytea NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS cad_editor_revision_page_v1
    ON cad_editor_v1.revisions (job_id, version, page, sequence DESC);
CREATE TABLE IF NOT EXISTS cad_editor_v1.training_runs (
    sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    fingerprint text UNIQUE NOT NULL,
    pairs jsonb NOT NULL,
    report jsonb NOT NULL,
    model jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);
"""


def digest(data):
    return sha256(data).hexdigest()


def verified(files, ref, *, limit):
    path = files.path(ref['path'])
    if ref['size_bytes'] > limit:
        raise OverflowError('Артефакт превышает предел редактора.')
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) != ref['size_bytes'] or digest(data) != ref['sha256']:
        raise ValueError('Контрольная сумма страницы не совпадает.')
    return data


def source_context(queue, files, job, version, page):
    if version < 1 or not 0 <= page < 20:
        raise ValueError('Неверный номер листа или версии.')
    document, _ = queue.job(job)
    run = queue.run(job, version)
    manifest_path, manifest = files.manifest(run)
    prefix = f'page-{page+1:03d}'

    def entry(name, required=True):
        row = next((f for f in manifest['files'] if f['filename'] == name), None)
        if row is None:
            if required:
                raise KeyError(name)
            return None
        path = files.path((manifest_path.parent / row['path']).relative_to(files.root).as_posix())
        if not path.is_relative_to(manifest_path.parent):
            raise ValueError('Неверная ссылка на артефакт.')
        return dict(id=row['id'], path=path.relative_to(files.root).as_posix(),
                    sha256=row['sha256'], size_bytes=row['size_bytes'])

    if page >= manifest['summary'].get('page_count', 0):
        raise KeyError(page)
    dxf = entry(prefix+'.dxf')
    raster = entry(prefix+'-source.png')
    report = json.loads(verified(files, entry('report.json'), limit=64*1024**2))
    original_sha = document['input_sha256']
    if report['source_sha256'] != original_sha:
        raise ValueError('Исходник результата не совпадает.')
    current = report['pages'][page]
    exported = current.get('demo_export', {})
    if exported.get('dxf_sha256', dxf['sha256']) != dxf['sha256']:
        raise ValueError('Контрольная сумма DXF не совпадает.')
    raster_data = verified(files, raster, limit=50*1024**2)
    header = raster_data[:24]
    if header.startswith(b'\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR') and len(header) == 24:
        size = list(struct.unpack('>II', header[16:]))
    else:
        with Image.open(io.BytesIO(raster_data)) as image:
            size = list(image.size)
    try:
        dimensions(*size)
    except RasterInputError as error:
        raise OverflowError('Размер растра выходит за пределы редактора.') from error
    box, dxf_to_source = None, None
    try:
        graph_ref = entry(prefix+'-graph.json', required=False)
        page_graph = json.loads(verified(files, graph_ref, limit=32*1024**2)) if graph_ref else {'page': {'kind': 'raster'}}
        coords = frame(current, page_graph, size, rotation=exported.get('requested_rotation_clockwise_deg', 0))
        box, mapping = coords['render_box'], coords['dxf_to_canvas']
        if exported.get('mode') == 'native_annotations_draft':
            box, mapping = native_frame(exported)
        if mapping is not None:
            dxf_to_source = np.linalg.solve(coords['source_to_canvas'], mapping).tolist()
    except (LookupError, ValueError, np.linalg.LinAlgError):
        pass  # Draw and edit in DXF coordinates if no overlay is established.
    kind = Path(document['original_name']).suffix.lower().lstrip('.')
    dpi = run['options'].get('render_dpi' if kind == 'pdf' else 'image_dpi')
    common = report.get('common_input', {})
    original_size = common.get('original_size_px')
    feature_raster = dict(reference=raster, size=size, mapping=dxf_to_source,
                          mode='native' if original_size == size and kind != 'pdf' and not common.get('resized')
                          else 'overview')
    if (kind == 'png' and dxf_to_source is not None and common.get('native_windows_available')
            and not common.get('compatibility_normalization') and original_size and
            original_size[0] * original_size[1] > 16_000_000 and common.get('analysis_size_px') == size):
        chain = np.asarray(common.get('source_pixel_to_analysis_px'), dtype=float)
        if chain.shape == (3, 3) and np.isfinite(chain).all() and abs(np.linalg.det(chain)) > 1e-12:
            feature_raster = dict(reference=dict(path=document['input_path'], sha256=original_sha,
                                  size_bytes=document['size_bytes']), size=original_size,
                                  mapping=np.linalg.solve(chain, dxf_to_source).tolist(), mode='native')
    return dict(job_id=str(job), version=version, page=page, manifest_sha=run['manifest']['sha256'],
                group=original_sha, profile=run['options']['profile'], format=kind, dpi=dpi,
                raster=raster, raster_size=size, original_dxf=dxf, render_box=box, dxf_to_source=dxf_to_source,
                export_mode=exported.get('mode'), feature_raster=feature_raster)


class EditorStore:
    def __init__(self, queue):
        self.queue = queue

    def initialize(self):
        with self.queue.connect() as db:
            db.execute('SELECT pg_advisory_xact_lock(23140719)')
            db.execute(DDL)

    def latest(self, db, job, version, page):
        return db.execute(f"""SELECT id, metadata FROM {SCHEMA}.revisions
            WHERE job_id=%s AND version=%s AND page=%s ORDER BY sequence DESC LIMIT 1""",
            (job, version, page)).fetchone()

    def revision(self, db, job, version, page, revision, *, full=False):
        columns = 'id, metadata, request_sha, dxf' if full else 'id, metadata, request_sha'
        row = db.execute(f"""SELECT {columns} FROM {SCHEMA}.revisions
            WHERE job_id=%s AND version=%s AND page=%s AND id=%s""",
            (job, version, page, revision)).fetchone()
        if row is None:
            raise KeyError(revision)
        return row

    def lock_page(self, db, job, version, page):
        db.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s, 65821))', (f'{job}/{version}/{page}',))

    def create(self, db, job, version, page, revision, request_sha, metadata, data):
        from psycopg.types.json import Jsonb
        db.execute(f"""INSERT INTO {SCHEMA}.revisions (job_id,version,page,id,request_sha,metadata,dxf)
            VALUES (%s,%s,%s,%s,%s,%s,%s)""", (job, version, page, revision, request_sha, Jsonb(metadata), data))

    def model(self, db):
        row = db.execute(f'SELECT model FROM {SCHEMA}.training_runs WHERE model IS NOT NULL ORDER BY sequence DESC LIMIT 1').fetchone()
        return row['model'] if row else None


def revision_dxf(row):
    data = bytes(row['dxf'])
    if len(data) > DXF_LIMIT or digest(data) != row['metadata']['corrected_sha']:
        raise ValueError('Контрольная сумма исправленного DXF не совпадает.')
    return data
