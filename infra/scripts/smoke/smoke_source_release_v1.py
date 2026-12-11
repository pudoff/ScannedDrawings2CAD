"""One real V36 source-build smoke run, with durable identity and DXF readback.

Run inside the built web image, for example:
  python -I -S -B /app/docker/smoke_source_release_v1.py --output /tmp/source-smoke
A timed-out/interrupted run can be observed again with the same --output and
--resume. Resume never submits another job. This checks delivery, not recognition
accuracy, physical scale, or a particular expected CAD object/text.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in (
    'src', 'scripts', 'runtime/algorithm-deps',
    'artifacts/service-runtime-v1/deps', 'artifacts/cv-skeleton-runtime-v1/deps')]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def save(path, value, *, replace=False):
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    path = Path(path)
    if replace:
        temporary = path.with_suffix(path.suffix + '.new')
        temporary.write_bytes(data)
        temporary.replace(path)
    else:
        with path.open('xb') as stream:
            stream.write(data)


def now():
    return datetime.now(timezone.utc).isoformat()


class HTTP:
    def __init__(self, base, deadline):
        parsed = urllib.parse.urlsplit(base)
        need(parsed.scheme in ('http', 'https') and parsed.netloc
             and not parsed.username and not parsed.password and not parsed.query
             and not parsed.fragment and parsed.path in ('', '/'), 'Expected an HTTP service origin')
        self.base, self.deadline = base.rstrip('/'), deadline

    def remaining(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Smoke deadline reached; resume the saved job instead of submitting another')
        return remaining

    def request(self, path, *, data=None, expected=200):
        parsed = urllib.parse.urlsplit(path)
        need(path.startswith('/') and not path.startswith('//')
             and not parsed.scheme and not parsed.netloc, 'Foreign result URL')
        headers = {'Content-Type': 'image/png'} if data is not None else {}
        request = urllib.request.Request(self.base + path, data=data, headers=headers,
                                         method='POST' if data is not None else 'GET')
        with urllib.request.urlopen(request, timeout=min(60., self.remaining())) as response:
            need(response.status == expected, 'Unexpected HTTP status: ' + str(response.status))
            target = urllib.parse.urlsplit(response.geturl())
            origin = urllib.parse.urlsplit(self.base)
            need((target.scheme, target.netloc) == (origin.scheme, origin.netloc), 'Redirect to another service')
            body = response.read()
        self.remaining()
        return body

    def json(self, path, **kwargs):
        return json.loads(self.request(path, **kwargs))


def fixture():
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new('RGB', (640, 480), 'white')
    drawing = ImageDraw.Draw(image)
    drawing.rectangle((20, 20, 620, 460), outline='black', width=2)
    drawing.rectangle((130, 120, 460, 310), outline='black', width=3)
    drawing.ellipse((240, 170, 340, 270), outline='black', width=3)
    drawing.line((130, 340, 460, 340), fill='black', width=2)
    drawing.line((130, 315, 130, 355), fill='black', width=2)
    drawing.line((460, 315, 460, 355), fill='black', width=2)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 24)
    drawing.text((150, 55), '\u0414\u0415\u0422\u0410\u041b\u042c 120 \u00b12', fill='black', font=font)
    drawing.text((270, 350), '120', fill='black', font=font)
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def run_for(job, submitted):
    need(str(job['job_id']) == submitted['job_id'], 'Status belongs to another document')
    rows = [row for row in job['versions'] if row['version'] == submitted['version']]
    need(len(rows) == 1, 'Submitted version absent or ambiguous')
    run = rows[0]
    UUID(str(run['id']))
    need(str(run['job_id']) == submitted['job_id'], 'Run belongs to another document')
    return run


def verify_report(report, view, run, submitted, plan):
    profile = plan['profile']
    need(report['source_sha256'] == view['source_sha256'] == plan['source_sha256'], 'Result source changed')
    need(report['processing_profile'] == view['processing_profile'] == profile
         and run['options']['_profile_binding'] == profile, 'Requested numerical profile changed')
    need(view['seal_verified'] is True and view['integrity_scope'] == 'nested_inventory', 'Full result seal not verified')
    need(len(view['manifest_sha256']) == 64, 'Verified manifest identity missing')
    need(view['consistency_checked'].get('request_binding') is True
         and view['consistency_checked'].get('document_source') is True, 'Result consistency checks missing')
    public_options = {key: value for key, value in run['options'].items() if not key.startswith('_')}
    need(report['processing_options'] == view['processing_options'] == public_options, 'Result options changed')
    service = report['service_runtime_binding']
    need(service['numerical_profile_sha256'] == profile['sha256']
         and service['runtime_index_sha256'] == plan['runtime']['runtime_index_sha256'], 'Worker runtime differs from submitted runtime')
    identity = service['identity']
    for key, expected in (('job_id', submitted['job_id']), ('version', submitted['version']),
                          ('request_id', run['id']), ('run_id', run['id'])):
        need(str(identity[key]) == str(expected), 'Worker identity changed: ' + key)
    UUID(identity['attempt_id'])
    need(identity.get('page_index') is None and identity.get('proposal_id') is None, 'Foreign worker operation')
    need(report['page_count'] == len(report['pages']) == 1, 'Smoke raster must produce exactly one page')
    need(report['status'] != 'failed' and all(page['status'] != 'failed' for page in report['pages']), 'Published failed page')
    return identity


def main(args):
    output = args.output.resolve()
    if args.resume:
        need(output.is_dir(), 'Resume requires an existing output directory')
        need((output / 'job.json').is_file(), 'No saved acknowledgement; a submission may have committed. Inspect it before retrying')
        need(not (output / 'qualification.json').exists(), 'This saved smoke run is already qualified')
    else:
        output.mkdir(parents=True, exist_ok=False)
    client = HTTP(args.base, time.monotonic() + args.timeout)
    try:
        if args.resume:
            plan, submitted = read(output / 'submission-plan.json'), read(output / 'job.json')
            need(plan['base'] == client.base and sha((output / 'source.png').read_bytes()) == plan['source_sha256'], 'Saved smoke source or service differs')
        else:
            need(client.json('/health')['status'] == 'ok', 'Service is unhealthy')
            runtime = client.json('/v1/service-runtime')
            need(runtime['service_version'] == 'V36' and runtime['service_wired'] is True, 'Expected a wired V36 service')
            catalog = client.json('/v1/profiles')
            selected = catalog['default'] if args.profile == 'default' else args.profile
            candidates = [profile for profile in catalog['profiles'] if profile['name'] == selected]
            need(len(candidates) == 1, 'Requested executable profile missing or ambiguous: ' + selected)
            source = fixture()
            (output / 'source.png').write_bytes(source)
            options = dict(filename='source-release-smoke.png', profile=selected)
            plan = dict(schema_version='source-release-smoke-plan/1.0', at=now(), base=client.base,
                        source_sha256=sha(source), source_bytes=len(source), runtime=runtime,
                        profile=candidates[0], options=options, submissions_max=1)
            save(output / 'submission-plan.json', plan)
            save(output / 'submission-started.json', dict(at=now(), source_sha256=plan['source_sha256']))
            submitted = client.json('/v1/jobs?' + urllib.parse.urlencode(options), data=source, expected=202)
            UUID(submitted['job_id'])
            need(type(submitted['version']) is int and submitted['version'] >= 1, 'Invalid submitted version')
            need(submitted['status_url'] == '/v1/jobs/' + submitted['job_id'], 'Unexpected status URL')
            save(output / 'job.json', submitted)
            print('Submitted ' + submitted['status_url'], flush=True)
        previous, last_log, request_id = None, 0., None
        if (output / 'request-identity.json').exists():
            request_id = read(output / 'request-identity.json')['request_id']
        while True:
            job = client.json(submitted['status_url'])
            need(job['input_sha256'] == plan['source_sha256'] and job['size_bytes'] == plan['source_bytes'], 'Stored source differs')
            run = run_for(job, submitted)
            if request_id is None:
                request_id = run['id']
                save(output / 'request-identity.json', dict(job_id=submitted['job_id'], version=submitted['version'], request_id=request_id))
            need(run['id'] == request_id, 'Polling switched to another run')
            save(output / 'latest-job.json', job, replace=True)
            if run['status'] != previous or time.monotonic() - last_log >= 30:
                previous, last_log = run['status'], time.monotonic()
                print('Status ' + run['status'] + ' for request ' + request_id, flush=True)
            if run['status'] in ('failed', 'cancelled', 'canceled'):
                raise RuntimeError('Worker did not complete: ' + json.dumps(run.get('error'), ensure_ascii=False))
            if run['status'] == 'completed':
                break
            need(run['status'] in ('queued', 'running'), 'Unknown worker state: ' + run['status'])
            time.sleep(min(2., client.remaining()))
        prefix = '/v1/jobs/' + submitted['job_id'] + '/versions/' + str(submitted['version'])
        view = client.json(prefix + '/result-info')
        bundle = client.json(prefix + '/artifacts')
        need(str(bundle['job_id']) == submitted['job_id'] and bundle['version'] == submitted['version'], 'Foreign artifact bundle')
        need(bundle['result_identity'] == view, 'Artifact and result identity differ')
        files = bundle['artifacts']
        reports = [item for item in files if item['filename'] == 'report.json']
        dxfs = [item for item in files if item['filename'].endswith('.dxf')]
        need(len(reports) == len(dxfs) == 1, 'Expected one public report and one page DXF')
        downloaded = []
        download = output / 'download'
        download.mkdir(exist_ok=True)
        for item in reports + dxfs:
            name = item['filename']
            need(Path(name).name == name and '/' not in name and '\\' not in name, 'Unsafe artifact filename')
            need(item['download_url'].startswith(prefix + '/artifacts/'), 'Artifact URL belongs to another run')
            data = client.request(item['download_url'])
            need(sha(data) == item['sha256'] and len(data) == item['size_bytes'], 'Artifact bytes differ from sealed manifest')
            target = download / name
            if target.exists():
                need(target.read_bytes() == data, 'Previously downloaded result changed')
            else:
                with target.open('xb') as stream:
                    stream.write(data)
            downloaded.append(dict(filename=name, sha256=sha(data), bytes=len(data)))
        report_bytes = (download / 'report.json').read_bytes()
        need(sha(report_bytes) == view['report_sha256'], 'Report differs from verified result identity')
        report = json.loads(report_bytes)
        identity = verify_report(report, view, run, submitted, plan)
        import ezdxf
        document = ezdxf.readfile(download / dxfs[0]['filename'])
        count = len(document.modelspace())
        need(count > 0, 'Published DXF is empty')
        audit = document.audit()
        need(not audit.errors and not audit.fixes, 'Published DXF requires repair')
        client.remaining()
        receipt = dict(schema_version='source-release-smoke-result/1.0', status='PASS', at=now(),
                       base=client.base, job_id=submitted['job_id'], version=submitted['version'],
                       worker_identity=identity, source_sha256=plan['source_sha256'],
                       runtime_version=plan['runtime']['runtime_version'],
                       runtime_index_sha256=plan['runtime']['runtime_index_sha256'],
                       profile_name=plan['profile']['name'], profile_sha256=plan['profile']['sha256'],
                       full_result_seal_verified=True, downloaded=downloaded,
                       DXF_entities=count, DXF_types=dict(Counter(entity.dxftype() for entity in document.modelspace())),
                       audit_errors=len(audit.errors), audit_fixes=len(audit.fixes),
                       real_HTTP_upload_worker_download=True, recognition_accuracy_qualified=False)
        save(output / 'result-info.json', view, replace=True)
        save(output / 'qualification.json', receipt)
        print(json.dumps({key:receipt[key] for key in ('status', 'job_id', 'profile_name', 'DXF_entities', 'audit_errors', 'audit_fixes')}, ensure_ascii=False), flush=True)
    except Exception as error:
        save(output / 'last-failure.json', dict(at=now(), error_type=type(error).__name__, error=str(error),
             submitted_job_file_exists=(output / 'job.json').exists(),
             resume_same_handle=True, job_cancelled_by_test=False), replace=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8000')
    parser.add_argument('--output', type=Path, required=True, help='New writable directory for source, job handle and results')
    parser.add_argument('--profile', default='native_cad_defense_draft', help='Executable profile name, or default for the catalog default')
    parser.add_argument('--timeout', type=float, default=2100, help='Total observation/download deadline in seconds')
    parser.add_argument('--resume', action='store_true', help='Observe the already saved job; never submit again')
    arguments = parser.parse_args()
    if not 0 < arguments.timeout <= 7200:
        parser.error('--timeout must be in (0, 7200] seconds')
    main(arguments)
