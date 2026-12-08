"""Supervised service adaptation; numerical imports stay in an isolated child."""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import subprocess
import sys

from .dataset_layout_v1 import digest, read
from .pipeline import write_json
from .service_profiles_v9.storage import Storage
from .unified_release_runtime_v1 import child_environment
from .unified_service_profile_v1 import ROOT, NAME, ProcessingOptions, validate_binding
from .unified_service_runtime_v1 import verify

# No new adapter module is imported into M3's measured numerical closure.
BOOTSTRAP = (
    "import json,sys;from pathlib import Path;root=Path(sys.argv[1]).resolve();"
    "sys.path[:0]=[str(root/p) for p in ('artifacts/cv-skeleton-runtime-v1/deps',"
    "'artifacts/service-runtime-v1/deps','runtime/algorithm-deps','src','scripts')];"
    "r=json.loads(Path(sys.argv[2]).read_text('utf8'));"
    "import importlib;schema=r['profile_binding']['schema_version'];"
    "pipelines={'unified-cad/2.0':'unified_pipeline_v2','unified-cad/3.0':'unified_pipeline_v3',"
    "'unified-cad/4.0':'unified_pipeline_v4','unified-cad/5.0':'unified_pipeline_v5',"
    "'unified-cad/6.0':'unified_pipeline_v6'};"
    "module=importlib.import_module('cad_recovery.'+pipelines[schema]);"
    "run_profile=module.run_profile;"
    "run_profile(r['source'],r['output'],r['options'],expected_binding=r['profile_binding'])"
)


def verified_numerical(files, receipt):
    _, manifest = files.manifest(dict(status='completed',manifest=receipt['manifest']))
    if manifest.get('schema_version') != 'service-result/2.0':
        raise ValueError('Exact numerical nested-inventory schema required')
    inventory = manifest['inventory']
    names = [row['path'] for row in inventory]
    if len(set(names)) != len(names) or len({name.casefold() for name in names}) != len(names):
        raise ValueError('Duplicate numerical inventory entry')
    for row in inventory:
        if not row['path'].startswith('output/'):
            raise ValueError('Numerical evidence outside owned output')
        path = files.path(row['path'])
        if path.stat().st_size != row['size_bytes'] or digest(path) != row['sha256']:
            raise ValueError('Numerical sealed evidence changed')
    return manifest


def verify_copy(output, manifest):
    expected = {row['path'][len('output/'):]:row for row in manifest['inventory']
                if row['path'] != 'output/evidence-inventory.json'}
    actual = {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}
    if actual != set(expected):
        raise ValueError('Copied numerical evidence inventory differs')
    for name,row in expected.items():
        path=output/name
        if path.stat().st_size != row['size_bytes'] or digest(path) != row['sha256']:
            raise ValueError('Copied numerical evidence changed')


def execute(request, progress):
    options = ProcessingOptions.model_validate(request['options'])
    binding = validate_binding(options.profile, request['profile_binding'])
    source = Path(request['source']).resolve()
    output = Path(request['output']).resolve()
    folder = output.parent
    files = Storage(SimpleNamespace(root=Path(request['_artifact_storage']).resolve()))
    if (files.path(output.relative_to(files.root).as_posix()) != output
            or not output.is_relative_to(ROOT/'artifacts') or output.exists()):
        raise ValueError('New owned service output required inside runtime artifacts')
    if digest(source) != request['input_sha256']:
        raise ValueError('Uploaded source changed before conversion')
    before = verify()
    numerical = folder/'numerical'
    numerical.mkdir(exist_ok=False)
    numerical_request = dict(source=str(source), output=str(numerical/'output'),
        options=options.model_dump(), profile_binding=binding)
    write_json(numerical/'request.json', numerical_request)
    environment = child_environment()
    environment.pop('CAD_RUNTIME_PROGRESS', None)
    with progress.phase('document_conversion'):
        with (numerical/'process.log').open('xb') as log:
            try:
                subprocess.run([sys.executable,'-I','-S','-B','-c',BOOTSTRAP,str(ROOT),str(numerical/'request.json')],
                    cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            except subprocess.CalledProcessError as error:
                # The retained Python exception exits with 1. Signals, OOM or
                # launcher failures must not inherit an earlier CV diagnostic.
                if error.returncode != 1:
                    raise
                from .nested_cv_failure_v1 import verified_nested_cv_failure
                failure = verified_nested_cv_failure(ROOT, numerical, request, numerical_request)
                if failure is not None:
                    after = verify()
                    if after['runtime_index_sha256'] != before['runtime_index_sha256']:
                        raise ValueError('Service runtime changed during failed conversion')
                    raise failure
                raise
    with progress.phase('numerical_result_verification'):
        receipt = read(numerical/'unified-result.json')
        if (not receipt['complete'] or receipt['source_sha256'] != request['input_sha256']
                or receipt['profile_sha256'] != binding['sha256']
                or receipt['manifest']['path'] != 'result-manifest.json'):
            raise ValueError('Numerical child identity differs')
        numerical_files = Storage(SimpleNamespace(root=numerical))
        manifest = verified_numerical(numerical_files, receipt)
        report = read(numerical/'output/report.json')
        if (report['processing_profile'] != binding or report['processing_options'] != options.model_dump()
                or report['source_sha256'] != request['input_sha256']):
            raise ValueError('Numerical options, profile or source differs')
        after = verify()
        if after['runtime_index_sha256'] != before['runtime_index_sha256']:
            raise ValueError('Service runtime changed during conversion')
    with progress.phase('service_result_adaptation'):
        shutil.copytree(numerical/'output', output,
            ignore=lambda folder,names: {'evidence-inventory.json'} if Path(folder)==numerical/'output' else set())
        verify_copy(output, manifest)
        verified_numerical(numerical_files, receipt)
        write_json(output/'private/unified-numerical-report.json', report)
        write_json(output/'private/unified-numerical-receipt.json', receipt)
        write_json(output/'private/unified-numerical-manifest.json', manifest)
        # New service metadata is separate; numerical profile/options and CAD
        # bytes are retained. The immutable numerical run remains beside output.
        report['service_runtime_binding'] = dict(schema_version='unified-service-result/1.0',
            version='36.0',runtime_index_sha256=before['runtime_index_sha256'],
            numerical_profile_sha256=binding['sha256'],identity=request['_worker_identity'],
            numerical_manifest_sha256=receipt['manifest']['sha256'],
            Web_connected=True,quality_admitted=False,manual_CAD_verified=False)
        write_json(output/'report.json', report)
        write_json(output/'service-runtime.json', report['service_runtime_binding'])
        write_json(output/'profile-artifacts.json', dict(schema_version='profile-artifacts/unified-service/1.0',
            source_sha256=report['source_sha256'],profile_sha256=binding['sha256'],
            files=[dict(name=p.name,sha256=digest(p),size_bytes=p.stat().st_size)
                   for p in sorted(output.iterdir()) if p.is_file()
                   and p.suffix in ('.json','.png','.dxf') and p.name!='profile-artifacts.json']))
        if digest(source) != request['input_sha256']:
            raise ValueError('Uploaded source changed during service publication')
    from .sealed_child_v1 import finalize
    finalize(request, progress)
    with progress.phase('runtime_after_seal'):
        final = verify()
        if final['runtime_index_sha256'] != before['runtime_index_sha256']:
            raise ValueError('Runtime changed during service sealing')
        sealed = read(folder/'sealed-result.json')
        write_json(folder/'runtime-after-seal.json',dict(identity=request['_worker_identity'],
            manifest=sealed['manifest'],profile_sha256=binding['sha256'],
            runtime_index_sha256=final['runtime_index_sha256'],local_modules=final['imported_files']))
