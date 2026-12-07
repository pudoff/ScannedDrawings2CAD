"""Generate actual native Linux IO-guard metadata without activating old profiles."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path('/app')
sys.path[:0]=[str(ROOT/p) for p in ('src','scripts','runtime/algorithm-deps',
    'artifacts/service-runtime-v1/deps','artifacts/cv-skeleton-runtime-v1/deps')]


def require(value,message):
    if not value:raise ValueError(message)
def encoded(value):return (json.dumps(value,sort_keys=True,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(name):return json.loads((ROOT/name).read_text('utf-8'))
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(data)


def main(output):
    output=Path(output);inputs=read('linux-io-guard-source-inputs-v2.json')
    original=read('configs/original-linux-runtime-index-v1.json')
    require(sha(ROOT/'configs/original-linux-runtime-index-v1.json')==inputs['original_index_sha256'],'Original Linux index pin changed')
    overlay={r['path']:r for r in inputs['files']}
    for row in overlay.values():
        path=ROOT/row['path'];require(path.stat().st_size==row['size_bytes'] and sha(path)==row['sha256'],'Linux overlay changed: '+row['path'])
    for row in original['files']:
        if row['path'] not in overlay:
            path=ROOT/row['path'];require(path.stat().st_size==row['size_bytes'] and sha(path)==row['sha256'],'Original native source/environment changed: '+row['path'])
    from cad_recovery import compact_runtime_v1
    require(compact_runtime_v1._active is None,'New outer runtime unexpectedly activated original metadata')
    from cad_recovery.unified_contract_v4 import resolve_profile as selected
    from cad_recovery.unified_contract_v5 import resolve_profile as compact
    default=selected();residual=compact()
    require(default['sha256']=='0e4330d83addd3d4cccf85bbd05aade470d47e21bd2599aaf18f297c78ec188a' and residual['sha256']=='d3f10c3a4d40f0a23ce4dec2349fd875c35ba17037cf97c6d2f277d1ee5bef2e','Feedback allocation overlay changed native numerical profiles')
    require(default['numerical_base_profile_sha256']==inputs['original_profiles']['c12'],'Native C12 ancestry differs')
    require(residual['selected_default_profile_sha256']==default['sha256'],'Native compact ancestor differs')
    generated={
        'configs/unified-numerical-v4.json':encoded(default),
        'configs/unified-numerical-v5.json':encoded(residual)}
    release=read('configs/unified-release-v4.json')
    release.update(runtime_version='unified-runtime/4.2-large-feedback-linux.1',
        numerical=dict(path='configs/unified-numerical-v4.json',profile_name=default['name'],schema_version=default['schema_version'],profile_sha256=default['sha256']),
        additional_numerical_profiles=[dict(path='configs/unified-numerical-v5.json',profile_name=residual['name'],schema_version=residual['schema_version'],profile_sha256=residual['sha256'])])
    font=release['host_prerequisites'].pop('Windows_font')
    release['host_prerequisites'].update(platform='linux',machine='x86_64',OS_and_CPython_stdlib_not_bundled=False,
        OS_kernel_not_bundled=True,original_native_image=inputs['base_image'],
        external_CAD_font={**font,'mount':'/font/Fonts/'+font['file'],'bundled_in_image':False})
    release['service'].update(entrypoint='docker/unified_linux_service_v2.py',PostgreSQL='external_exact_180006',
        original_qualified_inner_metadata_activation=True,outer_historical_profile_adapters_activated=False)
    historical={key:release['rollback'].pop(key) for key in ('archive','V35_source_package_sha256','main','previous_installation_relative_directory','previous_source_index_sha256') if key in release['rollback']}
    release['rollback'].update(previous_runtime='unified-runtime/4.1-api-frontend-guard-linux.1',previous_image='sha256:a340280d39716f0dcb596c54ad7251825f24afda435e1e77b7b97af0dfdf5880',
        previous_source_index_sha256='8c6685f81c9367a23b46e5cee6f455ba56dfce5206bea3e00a5ccfc43b3e5b5a',previous_compose='compose.api-frontend-guard.yaml',
        previous_default_sha256=default['sha256'],previous_compact_sha256=residual['sha256'],
        C12_profile_sha256=inputs['original_profiles']['c12'],historical_Windows_reference=historical)
    release['acceptance'].update(Web_integration_verified=False,release_integration_verified=False,quality_admitted=False)
    generated['configs/unified-release-v4.json']=encoded(release)
    names={r['path'] for r in original['files']}|set(overlay)|{'linux-io-guard-source-inputs-v2.json'}|set(generated)
    reserved={'runtime/compact/index.json','src/cad_recovery/compact_trust_v1.py','unified-runtime-distribution.json'}
    names-=reserved
    original_rows={r['path']:r for r in original['files']}
    records={}
    for name in sorted(names):
        if name in generated:
            data=generated[name];checksum=hashlib.sha256(data).hexdigest();size=len(data)
        else:
            path=ROOT/name;checksum=sha(path);size=path.stat().st_size
        old=original_rows.get(name,{})
        environment=old.get('kind')=='environment' or name.startswith('artifacts/models/')
        records[name]=dict(path=name,sha256=checksum,size_bytes=size,kind='environment' if environment else 'source',
            reasons=['unchanged_original_native_environment'] if environment else ['explicit_native_Linux_source_or_IO_overlay'])
    recipe_path='configs/unified-runtime-sources-v4.json'
    recipe=dict(schema_version='unified-source-selection/1.0',producer='linux-large-feedback-overlay/1.0',
        numerical_profile_sha256=default['sha256'],additional_numerical_profiles={residual['name']:residual['sha256']},
        original_image=inputs['base_image'],original_index_sha256=inputs['original_index_sha256'],
        files=[{k:v for k,v in row.items() if k!='kind'} for name,row in records.items() if row['kind']=='source' and name!=recipe_path],
        original_native_environment_unchanged=True,original_C12_source_unchanged=True,outer_metadata_adapters_active=False)
    generated[recipe_path]=encoded(recipe)
    records[recipe_path]=dict(path=recipe_path,sha256=hashlib.sha256(generated[recipe_path]).hexdigest(),
        size_bytes=len(generated[recipe_path]),kind='source',reasons=['explicit_native_Linux_selection'])
    for binding in (default,residual):
        for name,checksum in binding['code'].items():
            require(name in records and records[name]['sha256']==checksum,'Native numerical code omitted/changed: '+name)
    index=dict(schema_version='compact-runtime/1.0',producer='build_linux_large_feedback_context_v1/1.0',
        dependencies=original['dependencies'],font=original['font'],files=sorted(records.values(),key=lambda r:r['path']),
        unified_release=dict(runtime_version=release['runtime_version'],service_version='V36',
            numerical_profile_sha256=default['sha256'],additional_numerical_profiles={residual['name']:residual['sha256']},
            service_entrypoint='docker/unified_linux_service_v2.py'),
        policy=dict(strict_no_extra_managed_files=True,original_native_environment_unchanged=True,
            original_C12_retained_in_separate_root=True,outer_historical_profile_adapters_inactive=True,
            quality_admitted=False,Web_connected=True))
    index_bytes=encoded(index);index_sha=hashlib.sha256(index_bytes).hexdigest()
    trust=('"""Generated native Linux IO-guard release trust anchor."""\nINDEX_SHA256 = '+repr(index_sha)+'\n').encode()
    generated['runtime/compact/index.json']=index_bytes
    generated['src/cad_recovery/compact_trust_v1.py']=trust
    environment=read('configs/unified-environment-v1.json')
    distribution=dict(schema_version='unified-runtime-distribution/1.0',platform='linux/amd64',
        runtime_version=release['runtime_version'],index_sha256=index_sha,trust_sha256=hashlib.sha256(trust).hexdigest(),
        release_contract_sha256=hashlib.sha256(generated['configs/unified-release-v4.json']).hexdigest(),
        release_contract_path='configs/unified-release-v4.json',numerical_configuration_path='configs/unified-numerical-v4.json',
        numerical_profile_sha256=default['sha256'],additional_numerical_profiles={residual['name']:residual['sha256']},
        archive=environment['archive'],archive_files=len(environment['files']),publication_status='local_only',Web_connected=True,quality_admitted=False)
    generated['unified-runtime-distribution.json']=encoded(distribution)
    for name,data in generated.items():write(output/'payload'/name,data)
    require(compact_runtime_v1._active is None,'Metadata generation activated old outer adapters')
    write(output/'metadata-receipt.json',encoded(dict(status='NATIVE_LINUX_IO_METADATA_GENERATED_NOT_ADMITTED',
        numerical_profile_sha256=default['sha256'],compact_profile_sha256=residual['sha256'],index_sha256=index_sha,
        files=len(records),original_C12_sha256=inputs['original_profiles']['c12'],new_numerical_conversions=0,
        outer_historical_profile_adapters_activated=False)))
    print('GENERATED NATIVE LINUX IO METADATA',index_sha,default['sha256'],residual['sha256'],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
