"""Build a separately identified Linux V36 from an exact selected Windows package.

Only deployment/identity factories and entry paths change. CV/OCR/CAD algorithms,
thresholds and ONNX bytes are copied verbatim. Construction-time metadata is
not qualification: a new isolated interpreter must verify the sealed package.
"""
import ast
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path('/app')
WINDOWS_C12 = '64ca4253c42ebcac4231ea08d3ecec35306c0b493a98a9a3d459fdb1355201a2'
WINDOWS_UNIFIED = 'b5e9f2402f0209022dbc95fcf31b2ff39a422b1d7899e18030a0ca6fc2add561'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def read(name):
    return json.loads((ROOT/name).read_text('utf8'))


def write(name, value):
    (ROOT/name).write_bytes(encoded(value))


def patch(name, before, after):
    path = ROOT/name
    text = path.read_text('utf8')
    if text.count(before) != 1:
        raise ValueError('Deployment adapter source changed: '+name+' '+repr(before[:60]))
    path.write_text(text.replace(before, after), encoding='utf8', newline='')


def main():
    original = read('runtime/compact/index.json')
    source_index_sha=sha(ROOT/'runtime/compact/index.json')
    expected_index='b02842ff61f2d28c155159c89fc998ebb71bd905213fe0ff4ab51b89a4055767'
    if (ROOT/'linux-source-pin.json').is_file():
        pin=read('linux-source-pin.json')
        if pin.get('schema_version')!='unified-linux-source-pin/1.0':raise ValueError('Unknown Linux source pin')
        expected_index=pin['index_sha256']
        if len(expected_index)!=64 or any(c not in '0123456789abcdef' for c in expected_index):raise ValueError('Invalid source index SHA')
        if set(pin['adapter_files'])!={'docker/linux_prepare_v1.py','docker/unified_linux_service_v1.py'}:raise ValueError('Adapter pins incomplete')
        for name,checksum in pin['adapter_files'].items():
            if sha(ROOT/name)!=checksum:raise ValueError('Deployment adapter differs from context pin')
    if source_index_sha!=expected_index:raise ValueError('Windows index differs from explicit release pin')
    windows_release=read('configs/unified-release-v2.json')
    if windows_release['numerical']['profile_sha256']!=WINDOWS_UNIFIED:raise ValueError('Retained Windows default differs')
    missing_environment = []
    for row in original['files']:
        if row['kind'] == 'environment' and not row['path'].startswith('artifacts/models/'):
            missing_environment.append(row['path'])
            continue
        path = ROOT/row['path']
        if not path.is_file() or sha(path) != row['sha256']:
            raise ValueError('Windows source/model bytes differ: '+row['path'])

    # Windows paths are case-insensitive; Linux paths are not. Preserve ONNX
    # bytes and the canonical names in the existing OCR manifest.
    model_dir=ROOT/'artifacts/models/ppocr-v5'
    model_manifest=read('src/cad_recovery/data/ocr-models-v1.json')
    actual_models={path.name.casefold():path for path in model_dir.iterdir() if path.is_file()}
    model_renames=[]
    for model in model_manifest['models']:
        source=actual_models[model['filename'].casefold()]
        if sha(source)!=model['sha256']:raise ValueError('Canonical model SHA differs')
        target=model_dir/model['filename']
        if source.name!=target.name:
            model_renames.append(dict(before=source.name,after=target.name,sha256=model['sha256']))
            source.rename(target)

    # Keep compact loading/index/version/font verification. Remove ONLY the
    # colleague's optional profile10 binding, rejected by M6. All profiles1..9
    # still resolve their explicitly generated, separately identified metadata.
    compact = 'src/cad_recovery/compact_runtime_v1.py'
    patch(compact, "        from .compact_trust_v1 import INDEX_SHA256\n",
          "        import ast\n        INDEX_SHA256=ast.literal_eval(ast.parse((ROOT/TRUST).read_text('utf8')).body[0].value)\n")
    patch(compact, "                if version==9 and name==profiles[-1].CANDIDATE:\n                    from .profile_contract_v10 import bind\n                    return bind(core)\n", '')
    patch(compact, "                if version==9 and value:\n                    from .profile_contract_v10 import SCHEMAS, validate_binding\n                    if value.get('schema_version') in SCHEMAS:\n                        return validate_binding(name,value)\n", '')
    patch(compact, "        from .profile_contract_v10 import install_table_compatibility\n        install_table_compatibility()\n", '')
    patch(compact, 'def activate():',
          "def _prepare_pinned_font(index):\n    from ezdxf.fonts import fonts\n    fonts.font_manager.clear()\n    fonts.font_manager.build([str(Path(os.environ.get('WINDIR','/font'))/'Fonts')], support_dirs=False)\n    if not fonts.font_manager.has_font(index['font']['file']):\n        raise CompactContractError('Pinned CAD font is not discoverable by ezdxf')\n\ndef activate():")
    patch(compact, '        index,data=load(ROOT,INDEX_SHA256)',
          '        index,data=load(ROOT,INDEX_SHA256)\n        _prepare_pinned_font(index)')
    # DXF group 41 is Double. ezdxf omits a default 1.0 and reads its Python
    # default as int 1. Normalize the field type, retaining exact value hashes.
    patch('src/cad_recovery/native_annotation_export_v1.py',
          'height=d.height,width=d.width,rotation=float(d.rotation)',
          'height=d.height,width=float(d.width),rotation=float(d.rotation)')

    # All numerical child entry points have explicit paths under -I -S.
    insertion = "from cad_recovery.compact_runtime_v1 import activate\nactivate()\n"
    patch('scripts/service_dch_candidate_v12.py', 'from cad_recovery.child_lifecycle_v1 import child_main',
          "sys.path.insert(0,str(ROOT/'runtime/algorithm-deps'))\n"+insertion+'from cad_recovery.child_lifecycle_v1 import child_main')
    patch('scripts/run_unified_candidate_v2.py', 'from cad_recovery.unified_contract_v2 import resolve_profile, ProcessingOptions',
          insertion+'from cad_recovery.unified_contract_v2 import resolve_profile, ProcessingOptions')
    if windows_release.get('additional_numerical_profiles'):
        patch('scripts/run_unified_candidate_v3.py', 'from cad_recovery.unified_contract_v3 import resolve_profile,ProcessingOptions',
              insertion+'from cad_recovery.unified_contract_v3 import resolve_profile,ProcessingOptions')
    patch('scripts/service_unified_v1.py', 'from cad_recovery.child_lifecycle_v1 import child_main',
          insertion+'from cad_recovery.child_lifecycle_v1 import child_main')
    service_source=(ROOT/'src/cad_recovery/unified_service_pipeline_v1.py').read_text('utf8')
    old_bootstrap='    "from cad_recovery.unified_pipeline_v2 import run_profile;"'
    bootstrap_marker=(old_bootstrap if old_bootstrap in service_source
        else '    "r=json.loads(Path(sys.argv[2]).read_text(\'utf8\'));"')
    patch('src/cad_recovery/unified_service_pipeline_v1.py',bootstrap_marker,
          '    "from cad_recovery.compact_runtime_v1 import activate;activate();"\n'+bootstrap_marker)
    # Display imports imported_files() without activating numerical metadata.
    # The numerical probe activates only inside its own main entrypoint.
    patch('scripts/unified_runtime_probe_v1.py', 'from cad_recovery.unified_contract_v2 import resolve_profile', '')
    patch('scripts/unified_runtime_probe_v1.py', 'def main():',
          'def main():\n    from cad_recovery.compact_runtime_v1 import activate\n    activate()\n    from cad_recovery.unified_contract_v2 import resolve_profile')
    patch('scripts/unified_runtime_probe_v1.py', "    if compact_runtime_v1._active is not None:\n        raise ValueError('Historical metadata adapters must remain inactive')",
          "    if compact_runtime_v1._active is None or index.get('producer') != 'unified-linux-c12/1.0':\n        raise ValueError('Linux metadata must use the sealed Linux distribution')")
    patch('scripts/unified_runtime_probe_v1.py', 'compact_adapters_activated=False', 'compact_adapters_activated=True, platform_metadata_only=True')
    patch('scripts/unified_runtime_probe_v1.py', "roots = [ROOT/name for name in DEP_PATHS]+[ROOT/'src', ROOT/'scripts']",
          "roots = [ROOT/name for name in DEP_PATHS]+[ROOT/'src', ROOT/'scripts', ROOT/'docker']")
    patch('scripts/render_unified_comparison_v1.py', '    before, index, contract = load_distribution(ROOT)',
          "    before, index, contract = load_distribution(ROOT)\n    from ezdxf.fonts import fonts\n    font=Path('/font/Fonts')/index['font']['file']\n    if not font.is_file() or digest(font)!=index['font']['sha256']:\n        raise ValueError('Pinned Linux rendering font differs')\n    fonts.font_manager.clear()\n    fonts.font_manager.build([str(font.parent)],support_dirs=False)")

    runtime = 'src/cad_recovery/unified_release_runtime_v1.py'
    patch(runtime, "os.name != 'nt'", "sys.platform != 'linux'")
    patch(runtime, "platform.machine() != 'AMD64'", "platform.machine() != 'x86_64'")
    patch(runtime, 'This pinned runtime requires Windows x64 CPython ', 'This pinned runtime requires Linux x86_64 CPython ')
    patch(runtime, "    pg = root/'artifacts/service-postgres-v1/pgsql/bin/postgres.exe'\n    version = subprocess.run([str(pg), '--version'], cwd=pg.parent, env=child_environment(),\n                             check=True, capture_output=True, text=True, encoding='utf8').stdout.strip()",
          "    version = 'external PostgreSQL: require server_version_num 180006 in Linux entrypoint'")
    patch(runtime, 'compact_profile_adapters_activated=False', 'compact_profile_adapters_activated=True, platform_metadata_only=True')
    patch(runtime, "    after = verify_release(root)",
          "    from .ocr_engine import _preflight\n    _preflight(root/'artifacts/models/ppocr-v5')\n    after = verify_release(root)")
    contract = 'src/cad_recovery/unified_contract_v2.py'
    patch(contract, "SCHEMA = 'unified-cad/2.0'", "SCHEMA = 'unified-cad/2.0-linux.1'")
    patch(contract, "'selected_numerics': 'exact_C12'", "'selected_numerics': 'C12_algorithms_Linux_metadata', 'source_windows_C12_sha256': '"+WINDOWS_C12+"'")
    reader=(ROOT/'src/cad_recovery/unified_result_compat_v1.py').read_text('utf8')
    schemas=("('unified-cad/1.0', 'unified-cad/2.0', 'unified-cad/3.0')" if "'unified-cad/3.0'" in reader
             else "('unified-cad/1.0', 'unified-cad/2.0')")
    patch('src/cad_recovery/unified_result_compat_v1.py',schemas,schemas[:-1]+", 'unified-cad/2.0-linux.1', 'unified-cad/3.0-linux.1')")

    # Fresh Linux bindings contain actual source hashes and retain Windows
    # ancestry. No Windows SHA is used as the new executable identity.
    bindings_path = ROOT/'runtime/compact/bindings.json.gz'
    bindings = json.loads(gzip.decompress(bindings_path.read_bytes()))
    originals = {}
    def collect(value):
        if isinstance(value, dict):
            if {'sha256','code','schema_version'} <= value.keys():
                originals[value['sha256']] = value
            for item in value.values(): collect(item)
        elif isinstance(value,list):
            for item in value: collect(item)
    collect(bindings)
    metadata_paths = [compact]+[f'src/cad_recovery/profile_contract_v{i}.py' for i in range(1,10)]+[f'src/cad_recovery/web_tables_contract_v{i}.py' for i in range(1,8)]
    adapted = {}
    def adapt(value):
        if isinstance(value,list): return [adapt(item) for item in value]
        if not isinstance(value,dict): return value
        binding = {'sha256','code','schema_version'} <= value.keys()
        if binding and value['sha256'] in adapted: return adapted[value['sha256']]
        result = {key:adapt(item) for key,item in value.items()}
        if isinstance(result.get('code'),dict):
            result['code'] = {name:sha(ROOT/name) for name in result['code']}
            result['code'].update({name:sha(ROOT/name) for name in metadata_paths})
        if binding:
            for key in ('legacy_binding_sha256','baseline_binding_sha256'):
                if result.get(key) in originals:
                    result[key] = adapt(originals[result[key]])['sha256']
            result['source_windows_binding_sha256'] = result.pop('sha256')
            result['deployment_platform'] = 'linux-amd64-cambria-v1'
            result['sha256'] = hashlib.sha256(encoded(result)).hexdigest()
            adapted[value['sha256']] = result
        return result
    bindings = adapt(bindings)
    bindings_path.write_bytes(gzip.compress(encoded(bindings),mtime=0))
    for registry_name in ('configs/dch-candidate-runtime-v8.json','configs/dch-candidate-runtime-v11.json'):
        registry=read(registry_name)
        registry['code']={name:sha(ROOT/name) for name in registry['code']}
        registry['deployment_platform']='linux-amd64-cambria-v1'
        write(registry_name,registry)

    # Construct metadata with builders only, then seal it. This interpreter is
    # discarded; qualification always uses a new process and full verify_files.
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'runtime/algorithm-deps')]
    from cad_recovery import compact_runtime_v1 as metadata
    metadata.load=lambda root,index_sha:(original,bindings)
    metadata.verify_current=lambda:None
    metadata._prepare_pinned_font=lambda index:None  # Metadata construction, not inference or runtime qualification.
    metadata.activate()
    from cad_recovery.dch_candidate_contract_v11 import resolve_profile as c11
    from cad_recovery.dch_candidate_contract_v12 import ROOTS, resolve_profile as c12
    from cad_recovery.candidate_runtime_binding_v1 import environment,required_paths
    previous=c11()
    registry=read('configs/dch-candidate-runtime-v12.json')
    registry.update(numerical_candidate_sha256=previous['sha256'],environment=environment(),
        code={name:sha(ROOT/name) for name in sorted(required_paths(ROOT,ROOTS,previous['code']))},
        deployment_platform='linux-amd64-cambria-v1',source_windows_C12_sha256=WINDOWS_C12)
    write('configs/dch-candidate-runtime-v12.json',registry)
    base=c12()
    patch(contract,"C12_SHA256 = '"+WINDOWS_C12+"'","C12_SHA256 = '"+base['sha256']+"'")
    from cad_recovery.unified_contract_v2 import resolve_profile
    numerical=resolve_profile()
    write('configs/unified-numerical-v2.json',numerical)
    release=read('configs/unified-release-v2.json')
    release['runtime_version']='unified-runtime/2.0-linux.1'
    additional={}
    if release.get('additional_numerical_profiles'):
        if len(release['additional_numerical_profiles'])!=1 or release['additional_numerical_profiles'][0]['profile_name']!='native_cad_compact_draft':
            raise ValueError('Unsupported additional Windows profile')
        windows_compact=read('configs/unified-numerical-v3.json')
        patch('src/cad_recovery/unified_contract_v3.py',"SELECTED_SHA256 = '"+WINDOWS_UNIFIED+"'",
              "SELECTED_SHA256 = '"+numerical['sha256']+"'")
        patch('src/cad_recovery/unified_contract_v3.py',"SCHEMA = 'unified-cad/3.0'","SCHEMA = 'unified-cad/3.0-linux.1'")
        from cad_recovery.unified_contract_v3 import resolve_profile as compact_binding
        linux_compact=compact_binding()
        write('configs/unified-numerical-v3.json',linux_compact)
        release['additional_numerical_profiles']=[dict(profile_name=linux_compact['name'],path='configs/unified-numerical-v3.json',
            schema_version=linux_compact['schema_version'],profile_sha256=linux_compact['sha256'],source_windows_profile_sha256=windows_compact['sha256'])]
        release['runtime_version']='unified-runtime/3.0-compact-linux.1'
        additional[linux_compact['name']]=linux_compact['sha256']
    release['host_prerequisites'].update(platform='linux',machine='x86_64',external_PostgreSQL='18.6')
    release['host_prerequisites']['pinned_font_mount']=release['host_prerequisites'].pop('Windows_font')
    release['numerical'].update(profile_sha256=numerical['sha256'],schema_version=numerical['schema_version'])
    release['service'].update(entrypoint='docker/unified_linux_service_v1.py')
    release['source_windows_profile_sha256']=WINDOWS_UNIFIED
    write('configs/unified-release-v2.json',release)

    # The mounted Cambria is a checked host prerequisite, not a redistributed
    # image asset. It is intentionally outside managed directories/inventory.
    dependencies={dist.metadata['Name']:dist.version for dist in importlib.metadata.distributions(path=[str(ROOT/'runtime/algorithm-deps')])}
    rows=[]
    for folder in ('src','scripts','configs','runtime','artifacts/models','docker'):
        for path in sorted((ROOT/folder).rglob('*')):
            name=path.relative_to(ROOT).as_posix()
            if not path.is_file() or name in ('runtime/compact/index.json','src/cad_recovery/compact_trust_v1.py','configs/unified-environment-v1.json'):
                continue
            kind='environment' if name.startswith('runtime/algorithm-deps/') else 'runtime'
            rows.append(dict(path=name,sha256=sha(path),size_bytes=path.stat().st_size,kind=kind))
    environment_rows=[{key:row[key] for key in ('path','sha256','size_bytes')} for row in rows if row['kind']=='environment' or row['path'].startswith('artifacts/models/')]
    archive=dict(filename='linux-image-local-v1',sha256=hashlib.sha256(encoded(environment_rows)).hexdigest(),size_bytes=sum(row['size_bytes'] for row in environment_rows))
    env=dict(schema_version='unified-environment/1.0',dependencies=dependencies,font=original['font'],files=environment_rows,archive=archive,platform='linux/amd64')
    write('configs/unified-environment-v1.json',env)
    path=ROOT/'configs/unified-environment-v1.json'
    rows.append(dict(path='configs/unified-environment-v1.json',sha256=sha(path),size_bytes=path.stat().st_size,kind='runtime'))
    index={**original,'files':sorted(rows,key=lambda row:row['path']),'dependencies':dependencies,
        'producer':'unified-linux-c12/1.0','source_windows_index_sha256':source_index_sha,
        'platform':'linux/amd64','unified_release':{**original['unified_release'],'runtime_version':release['runtime_version'],'numerical_profile_sha256':numerical['sha256']}}
    if additional:index['unified_release']['additional_numerical_profiles']=additional
    write('runtime/compact/index.json',index)
    trust=ROOT/'src/cad_recovery/compact_trust_v1.py'
    trust.write_text('INDEX_SHA256 = '+repr(sha(ROOT/'runtime/compact/index.json'))+'\n',encoding='utf8')
    distribution=read('unified-runtime-distribution.json')
    distribution.update(index_sha256=sha(ROOT/'runtime/compact/index.json'),trust_sha256=sha(trust),
        release_contract_sha256=sha(ROOT/'configs/unified-release-v2.json'),numerical_profile_sha256=numerical['sha256'],
        runtime_version=release['runtime_version'],archive=archive,archive_files=len(environment_rows),platform='linux/amd64')
    if additional:distribution['additional_numerical_profiles']=additional
    write('unified-runtime-distribution.json',distribution)
    # Every changed source is explicitly recorded. Pure numerical algorithms
    # cannot drift without appearing in this finite adapter receipt.
    changed=[row['path'] for row in original['files'] if row['kind']!='environment' and (not (ROOT/row['path']).is_file() or sha(ROOT/row['path'])!=row['sha256'])]
    write('linux-platform-adaptation.json',dict(schema_version='linux-C12-adaptation/1.0',changed_files=changed,Windows_C12=WINDOWS_C12,
        Linux_C12=base['sha256'],Windows_unified=WINDOWS_UNIFIED,Linux_unified=numerical['sha256'],
        model_case_renames=model_renames,font_substitution=False,pinned_font_discovery='explicit_ezdxf_font_manager',
        validation_canonicalization='TEXT width group41 cast to Double; exact hashes retained',
        training_performed=False,Windows_qualification_is_ancestry_only=True))
    print(json.dumps(dict(status='BUILT_NOT_YET_QUALIFIED',C12=base['sha256'],unified=numerical['sha256'],changed=changed)))


if __name__=='__main__':main()
