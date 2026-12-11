"""Prepare an offline source overlay on the previously qualified native Linux image."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

BASE_IMAGE='sha256:898e3aa3613dbb2ff6a2fa1c50241d009cb8aabec825f7ec66d2f6c620f92fd1'
BASE_REFERENCE='cad-v36-compact-stage4:linux-v2'
LINUX_ARCHIVE_SHA='3d882853a7ea95dd23d336115d5de8348e27b013655c5e992fb2728575a9abe6'
LINUX_INDEX_SHA='53f3e74ec79e8b7638155159eedde331b949a789d1ddfd2575470e171d454a27'
ROOT=Path(__file__).resolve().parents[3]
CHECKOUT_PATHS = {
    'docker/unified_linux_service_v2.py': 'infra/scripts/container/unified_linux_service_v2.py',
    'docker/linux_large_feedback_metadata_v1.py': 'infra/scripts/build/linux_large_feedback_metadata_v1.py',
}
FILES=('src/cad_recovery/exporter.py','src/cad_recovery/service_unified_v1/api.py',
 'src/cad_recovery/unified_release_runtime_v1.py','src/cad_recovery/unified_result_compat_v1.py',
 'src/cad_recovery/unified_service_entry_v1.py','src/cad_recovery/unified_service_pipeline_v1.py',
 'src/cad_recovery/unified_service_profile_v1.py','src/cad_recovery/unified_service_runtime_v1.py',
 'src/cad_recovery/retained_numerical_runtime_v1.py','src/cad_recovery/retained_cache_publish_linux_v1.py',
 'src/cad_recovery/unified_linux_font_v2.py',
 'src/cad_recovery/unified_contract_v4.py','src/cad_recovery/unified_contract_v5.py',
 'src/cad_recovery/unified_pipeline_v4.py','src/cad_recovery/unified_pipeline_v5.py',
 'scripts/run_unified_candidate_v4.py','scripts/run_unified_candidate_v5.py',
 'scripts/unified_runtime_probe_v1.py','scripts/service_unified_v1.py',
 'configs/unified-release-v4.json','docker/unified_linux_service_v2.py',
 'docker/linux_large_feedback_metadata_v1.py',
 'src/cad_recovery/frontend_asset_contract_v1.py','src/cad_recovery/service_unified_v1/assets.py',
 'docs/STAGE4_FRONTEND_CONTRACT.md',
 'src/cad_recovery/cad_editor_learning_v1.py','src/cad_recovery/raster_bitspool_v1.py',
 'docs/STAGE4_LARGE_FEEDBACK.md')


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def encoded(value):return (json.dumps(value,sort_keys=True,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def checked_path(root,name):
    if '\\' in name or ':' in name or any(x in ('','.','..') for x in name.split('/')):raise ValueError('Unsafe source path')
    path=root/name
    if not path.resolve().is_relative_to(root.resolve()):raise ValueError('Source escaped checkout')
    for ancestor in (path,*path.parents):
        if ancestor==root:break
        if ancestor.is_symlink() or getattr(ancestor,'is_junction',lambda:False)():raise ValueError('Linked source path')
    return path
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(data)
def replace(path,before,after):
    text=path.read_text('utf-8')
    if text.count(before)!=1:raise ValueError('Platform adapter source differs: '+str(path)+' '+repr(before[:60]))
    path.write_text(text.replace(before,after),encoding='utf-8',newline='\n')


def prepare(output,archive,configuration):
    source_contract=json.loads(checked_path(ROOT,'configs/unified-release-v4.json').read_text('utf-8'))
    if not isinstance(source_contract,dict) or source_contract.get('runtime_version')!='unified-runtime/4.2-large-feedback':
        raise ValueError('This context builder requires source release unified-runtime/4.2-large-feedback; use its matching source checkout/builder')
    output=output.absolute();archive=archive.resolve();configuration=configuration.resolve()
    for parent in (output,*output.parents):
        if parent.is_symlink() or getattr(parent,'is_junction',lambda:False)():raise ValueError('Linked context destination')
    if output.exists() or ROOT.resolve().is_relative_to(output.resolve()):raise ValueError('New non-ancestor context required')
    if sha(archive)!=LINUX_ARCHIVE_SHA:raise ValueError('Original Linux capsule differs')
    config=json.loads(configuration.read_text('utf-8'))
    if config['archive']['sha256']!=LINUX_ARCHIVE_SHA or config['index']['sha256']!=LINUX_INDEX_SHA:
        raise ValueError('Original native Linux configuration differs')
    output.mkdir(parents=True);overlay=output/'overlay';original=[]
    for name in FILES:
        source=checked_path(ROOT,CHECKOUT_PATHS.get(name,name))
        original.append(dict(path=name,sha256=sha(source)))
        write(overlay/name,source.read_bytes())
    with ZipFile(archive) as source:
        for origin,target in (('runtime/compact/index.json','configs/original-linux-runtime-index-v1.json'),
                              ('unified-runtime-distribution.json','configs/original-linux-distribution-v1.json')):
            data=source.read(origin)
            if origin=='runtime/compact/index.json' and hashlib.sha256(data).hexdigest()!=LINUX_INDEX_SHA:
                raise ValueError('Capsule original index differs')
            write(overlay/target,data)
    target=overlay/'runtime/retained-c12-runtime-v1.zip';target.parent.mkdir(parents=True,exist_ok=True)
    with archive.open('rb') as incoming,target.open('xb') as outgoing:shutil.copyfileobj(incoming,outgoing,1024*1024)
    if sha(target)!=LINUX_ARCHIVE_SHA:raise ValueError('Copied Linux capsule differs')
    write(overlay/'configs/retained-c12-runtime-v1.json',configuration.read_bytes())
    helper=overlay/'src/cad_recovery/retained_numerical_runtime_v1.py'
    replace(helper,'from .dataset_layout_v1 import digest,encoded',
        'from .dataset_layout_v1 import digest,encoded\nfrom .retained_cache_publish_linux_v1 import publish as publish_cache')
    replace(helper,'        stage.rename(target)','        publish_cache(stage,target)')
    replace(helper,"    require(set(expected)==set(indexed)|special,'Retained archive and original index scopes differ')",
        "    supplemental={r['path']:r for r in value.get('supplemental_original_binding_code',[])}\n"
        "    require(len(supplemental)==len(value.get('supplemental_original_binding_code',[])),'Duplicate supplemental code record')\n"
        "    required={}\n"
        "    for binding in value['bindings'].values():\n"
        "        for name,checksum in binding['code'].items():\n"
        "            if name in indexed or name in special:continue\n"
        "            require(name not in required or required[name]==checksum,'Original code bindings disagree')\n"
        "            required[name]=checksum\n"
        "    require(set(supplemental)==set(required),'Supplemental code scope differs from original bindings')\n"
        "    require(set(expected)==set(indexed)|special|set(supplemental),'Retained archive and explicit original code scopes differ')\n"
        "    for name,row in supplemental.items():\n"
        "        require(expected.get(name)==row and row['sha256']==required[name],'Supplemental code pin differs from original binding')\n"
        "        path=inside(base,name)\n"
        "        require(path.stat().st_size==row['size_bytes'] and digest(path)==row['sha256'],'Supplemental original code bytes differ')")
    replace(helper,'original_index_sha256=value[\'index\'][\'sha256\'],files_verified=count,full=full,',
        'original_index_sha256=value[\'index\'][\'sha256\'],files_verified=count+len(supplemental),original_index_files_verified=count,\n        supplemental_original_binding_code_verified=len(supplemental),full=full,')
    runtime=overlay/'src/cad_recovery/unified_release_runtime_v1.py'
    replace(runtime,"os.name != 'nt'","sys.platform != 'linux'")
    replace(runtime,"platform.machine() != 'AMD64'","platform.machine() != 'x86_64'")
    replace(runtime,'This pinned runtime requires Windows x64 CPython ','This pinned runtime requires Linux x86_64 CPython ')
    replace(runtime,'Pinned Windows font differs: ','Pinned Linux font differs: ')
    replace(runtime,"    pg = root/'artifacts/service-postgres-v1/pgsql/bin/postgres.exe'\n    version = subprocess.run([str(pg), '--version'], cwd=pg.parent, env=child_environment(),\n                             check=True, capture_output=True, text=True, encoding='utf8').stdout.strip()",
        "    version = 'external PostgreSQL: require server_version_num 180006 in Linux entrypoint'\n    from .ocr_engine import _preflight\n    _preflight(root/'artifacts/models/ppocr-v5')\n    from .unified_linux_font_v2 import prepare as prepare_font\n    prepare_font(root)")
    probe=overlay/'scripts/unified_runtime_probe_v1.py'
    replace(probe,"roots = [ROOT/name for name in DEP_PATHS]+[ROOT/'src', ROOT/'scripts']",
        "roots = [ROOT/name for name in DEP_PATHS]+[ROOT/'src', ROOT/'scripts', ROOT/'docker']")
    for name,marker in (('scripts/run_unified_candidate_v4.py','from cad_recovery.unified_contract_v4 import'),
                        ('scripts/run_unified_candidate_v5.py','from cad_recovery.unified_contract_v5 import'),
                        ('scripts/service_unified_v1.py','from cad_recovery.child_lifecycle_v1 import')):
        path=overlay/name;text=path.read_text('utf-8')
        if text.count(marker)!=1:raise ValueError('Numerical font bootstrap changed')
        path.write_text(text.replace(marker,'from cad_recovery.unified_linux_font_v2 import prepare as prepare_font\nprepare_font(ROOT)\n'+marker),encoding='utf-8',newline='\n')
    service=overlay/'src/cad_recovery/unified_service_pipeline_v1.py'
    replace(service,'    "r=json.loads(Path(sys.argv[2]).read_text(\'utf8\'));"',
        '    "from cad_recovery.unified_linux_font_v2 import prepare;prepare(root);"\n    "r=json.loads(Path(sys.argv[2]).read_text(\'utf8\'));"')
    compat=overlay/'src/cad_recovery/unified_result_compat_v1.py'
    replace(compat,"'unified-cad/4.0', 'unified-cad/5.0'):",
        "'unified-cad/4.0', 'unified-cad/5.0', 'unified-cad/2.0-linux.1', 'unified-cad/3.0-linux.1'):")
    names=sorted(p.relative_to(overlay).as_posix() for p in overlay.rglob('*') if p.is_file())
    manifest=dict(schema_version='linux-IO-guard-overlay/2.0',base_image=BASE_IMAGE,base_reference=BASE_REFERENCE,original_index_sha256=LINUX_INDEX_SHA,
        original_capsule_sha256=LINUX_ARCHIVE_SHA,original_profiles={k:b['sha256'] for k,b in config['bindings'].items()},
        source_inputs=original,files=[dict(path=n,sha256=sha(overlay/n),size_bytes=(overlay/n).stat().st_size) for n in names],
        original_native_OS_modules_preserved=True,outer_historical_metadata_activation=False,
        new_release_admitted=False,no_training_or_threshold_change=True)
    write(overlay/'linux-io-guard-source-inputs-v2.json',encoded(manifest))
    dockerfile='''FROM BASE_IMAGE
USER root
COPY overlay/ /app/
RUN mkdir -p /app/artifacts/c12 && chown cad:cad /app/artifacts/c12
ENV CAD_SERVICE_STORAGE="" XDG_CACHE_HOME=/tmp/cad-startup-cache
USER cad
WORKDIR /app
ENTRYPOINT ["python","-I","-S","-B","/app/docker/unified_linux_service_v2.py"]
CMD ["check"]
'''.replace('BASE_IMAGE',BASE_REFERENCE)
    write(output/'Dockerfile.prep',dockerfile.encode())
    write(output/'.dockerignore',b'**\n!overlay/\n!overlay/**\n!Dockerfile.prep\n')
    write(output/'context-receipt.json',encoded(manifest))
    return dict(output=str(output),source_files=len(names),base_image=BASE_IMAGE,new_release_admitted=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--retained-runtime-archive',type=Path,required=True);parser.add_argument('--retained-runtime-configuration',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(prepare(args.output,args.retained_runtime_archive,args.retained_runtime_configuration)))
