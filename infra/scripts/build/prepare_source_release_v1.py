"""Build the V36 Linux service from repository source and installed public wheels.

No image, external runtime ZIP, working Git tree, or host Office font is read.
The original selected C12 source is reconstructed from its recorded recipe and
small historical source snapshots. Linux and the bundled DejaVu font receive
new bindings; the current public service and recognition overlay are then sealed
in a separate root. This is package construction, never quality qualification.
"""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

sys.dont_write_bytecode = True
VERSION = 'unified-runtime/6.2-source-linux.2'
RECIPE = 'configs/unified-runtime-sources-v1.json'
INDEX = 'runtime/compact/index.json'
TRUST = 'src/cad_recovery/compact_trust_v1.py'
DISTRIBUTION = 'unified-runtime-distribution.json'
FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
FOLDERS = ('src', 'scripts', 'configs', 'runtime', 'artifacts/models', 'docker')


def encoded(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2,
                       allow_nan=False)+'\n').encode()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else encoded(data))


def require(value, message):
    if not value:
        raise ValueError(message)


def checked(root, name):
    require(isinstance(name, str) and name and '\\' not in name and ':' not in name
            and not Path(name).is_absolute()
            and all(part not in ('', '.', '..') for part in name.split('/')),
            'Invalid package path: '+str(name))
    path = root/name
    require(path.resolve().is_relative_to(root.resolve()), 'Source escapes package')
    for ancestor in (path, *path.parents):
        if ancestor == root:
            break
        require(not ancestor.is_symlink() and not getattr(ancestor, 'is_junction', lambda: False)(),
                'Linked package source: '+name)
    return path


def exact_bytes(path, row):
    """Git checkout line endings may differ; accept only the recorded SHA."""
    value = path.read_bytes()
    lf = value.replace(b'\r\n', b'\n')
    for candidate in (value, lf, lf.replace(b'\n', b'\r\n')):
        if len(candidate) == row['size_bytes'] and hashlib.sha256(candidate).hexdigest() == row['sha256']:
            return candidate
    raise ValueError('Historical source checksum differs: '+row['path'])


def patch(path, before, after):
    value = path.read_text('utf8')
    require(value.count(before) == 1, 'Platform adaptation source differs: '+str(path)+' '+repr(before[:60]))
    path.write_text(value.replace(before, after), encoding='utf8', newline='\n')


def run(script, *args, cwd=None):
    subprocess.run([sys.executable, '-I', '-S', '-B', str(script), *map(str, args)],
                   cwd=cwd, check=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})


def row(root, path, kind='source'):
    return dict(path=path.relative_to(root).as_posix(), sha256=sha(path),
                size_bytes=path.stat().st_size, kind=kind)


def files(root):
    result = []
    for folder in FOLDERS:
        for path in sorted((root/folder).rglob('*')):
            if not path.is_file():
                continue
            name = path.relative_to(root).as_posix()
            require('__pycache__' not in path.parts and path.suffix != '.pyc',
                    'Untracked bytecode in package: '+name)
            if name in (INDEX, TRUST):
                continue
            kind = 'environment' if name.startswith(('runtime/algorithm-deps/', 'artifacts/models/')) else 'source'
            result.append(row(root, path, kind))
    return result


def source_input(source, name, *, historical=False):
    """Resolve build-only documents without exposing them as current user guides."""
    origin = checked(source, name)
    archive = source/'infra/docker/source-inputs-v36'
    manifest = archive/'manifest.json'
    if manifest.is_file():
        entries = read(manifest)['files']
        require(len({entry['path'] for entry in entries}) == len(entries), 'Duplicate build input')
        entry = next((entry for entry in entries if entry['path'] == name), None)
        if entry is not None and (historical or not origin.is_file()):
            origin = checked(archive, name)
            require(origin.is_file() and sha(origin) == entry['sha256']
                    and origin.stat().st_size == entry['size_bytes'], 'Archived build input differs: '+name)
    return origin


def reconstruct(source, stage):
    recipe = read(source/RECIPE)
    snapshots = source/'docker/source-snapshots-v36'
    manifest = read(snapshots/'manifest.json')
    raw_recipe = (source/RECIPE).read_bytes()
    lf_recipe = raw_recipe.replace(b'\r\n', b'\n')
    recipe_bytes = next((data for data in (raw_recipe, lf_recipe, lf_recipe.replace(b'\n', b'\r\n'))
        if hashlib.sha256(data).hexdigest() == manifest['recipe_sha256']), None)
    require(manifest['recipe'] == RECIPE and recipe_bytes is not None, 'Historical source recipe changed')
    frozen = {entry['path']: entry for entry in manifest['files']}
    for entry in recipe['files']:
        name = entry['path']
        origin = snapshots if name in frozen else source
        if name in frozen:
            require(frozen[name]['sha256'] == entry['sha256'], 'Snapshot is outside historical recipe')
        path = checked(origin, name) if name in frozen else source_input(source, name, historical=True)
        write(stage/name, exact_bytes(path, entry))
    write(stage/RECIPE, recipe_bytes)
    print(json.dumps(dict(stage='selected_C12_source', files=len(recipe['files']), snapshots=len(frozen))), flush=True)


def copy_models(source, target, original_index):
    models = {p.name.casefold(): p for p in (source/'artifacts/models/ppocr-v5').iterdir() if p.is_file()}
    for entry in original_index['files']:
        if not entry['path'].startswith('artifacts/models/'):
            continue
        origin = models[Path(entry['path']).name.casefold()]
        require(sha(origin) == entry['sha256'] and origin.stat().st_size == entry['size_bytes'],
                'Tracked ONNX model differs')
        write(target/entry['path'], origin.read_bytes())


def font_descriptor():
    require(FONT.is_file(), 'Install the Debian fonts-dejavu-core package')
    return dict(file=FONT.name, sha256=sha(FONT), glyph_coverage_verified=False,
                distribution='Debian fonts-dejavu-core', family='DejaVu Sans',
                source_font='Cambria', substitution_explicit=True)


def inner_adapter(source, root, work, font):
    """Apply the current input adapter and font after checking historical bytes."""
    original = source/'docker/linux_prepare_v1.py'
    value = original.read_text('utf8')
    value = value.replace("ROOT = Path('/app')", 'ROOT = Path('+repr(str(root))+')', 1)
    value = value.replace("'linux-amd64-cambria-v1'", "'linux-amd64-dejavu-source-v1'")
    marker = '    # Fresh Linux bindings contain actual source hashes'
    require(value.count(marker) == 1, 'Linux adapter binding point changed')
    # The worker opens PDFs inside the retained child. Install the same input
    # module in both roots before computing the Linux registries and signatures.
    pdf_modules = ('lossless_pdf_input_v1', 'profile_pipeline_v3', 'profile_pipeline_v4', 'profile_pipeline_v5')
    pdf_inputs = {f'src/cad_recovery/{name}.py': checked(source, f'src/cad_recovery/{name}.py')
                  for name in pdf_modules}
    value = value.replace(marker,
        "    for name in "+repr(tuple(pdf_inputs))+":\n"
        "        origin = Path("+repr(str(source))+")/name\n"
        "        (ROOT/name).write_bytes(origin.read_bytes().replace(b'\\r\\n', b'\\n'))\n"
        "    original['font'] = "+repr(font)+"\n"
        "    patch('src/cad_recovery/native_annotation_export_v1.py',\n"
        "          \"FONT_FILE = 'cambria.ttc'\", \"FONT_FILE = 'DejaVuSans.ttf'\")\n"+marker)
    value = value.replace("        if isinstance(result.get('code'),dict):",
        "        if 'annotation_font' in result: result['annotation_font'] = original['font']\n"
        "        if isinstance(result.get('code'),dict):", 1)
    value = value.replace('    base=c12()\n',
        "    base=c12()\n    write('configs/portable-c12-binding.json',base)\n", 1)
    value = value.replace("release['host_prerequisites'].pop('Windows_font')",
                          "original['font']", 1)
    value = value.replace('font_substitution=False', 'font_substitution=True')
    # One original numerical helper lives under artifacts rather than src.
    # Preserve the complete selected source scope, including these witnesses.
    value = value.replace('    environment_rows=[',
        "    indexed_names={entry['path'] for entry in rows}\n"
        "    for entry in original['files']:\n"
        "        if entry['kind']!='environment' and entry['path'] not in indexed_names and entry['path'] not in ('runtime/compact/index.json','src/cad_recovery/compact_trust_v1.py','configs/unified-environment-v1.json'):\n"
        "            path=ROOT/entry['path']\n"
        "            rows.append(dict(path=entry['path'],sha256=sha(path),size_bytes=path.stat().st_size,kind='runtime'))\n"
        "    environment_rows=[", 1)
    # Font selection is part of every new identity; historical documents remain ancestry.
    helper = work/'prepare-inner-linux.py'
    write(helper, value.encode())
    adapters = ('docker/linux_prepare_v1.py', 'docker/unified_linux_service_v1.py')
    write(root/'linux-source-pin.json', dict(schema_version='unified-linux-source-pin/1.0',
        index_sha256=sha(root/INDEX), adapter_files={name: sha(root/name) for name in adapters}))
    run(helper, cwd=root)
    for name, origin in pdf_inputs.items():
        require((root/name).read_bytes() == origin.read_bytes().replace(b'\r\n', b'\n'),
                'Retained PDF adapter differs: '+name)


def retain(inner, output):
    index = read(inner/INDEX)
    names = {entry['path'] for entry in index['files']} | {INDEX, TRUST, DISTRIBUTION}
    inventory = [row(inner, inner/name) for name in sorted(names)]
    archive_path = 'runtime/retained-c12-runtime-v1.zip'
    archive = output/archive_path
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as target:
        for entry in inventory:
            path = inner/entry['path']
            info = zipfile.ZipInfo(entry['path'], date_time=(2026, 12, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | stat.S_IMODE(path.stat().st_mode)) << 16
            with path.open('rb') as src, target.open(info, 'w', force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 1024*1024)
    value = dict(schema_version='retained-numerical-runtime/1.0',
        archive=dict(path=archive_path, sha256=sha(archive), size_bytes=archive.stat().st_size),
        files=[{k:v for k,v in entry.items() if k != 'kind'} for entry in inventory],
        unpacked_bytes=sum(entry['size_bytes'] for entry in inventory),
        bindings=dict(c12=read(inner/'configs/portable-c12-binding.json'),
            default=read(inner/'configs/unified-numerical-v2.json'),
            compact=read(inner/'configs/unified-numerical-v3.json')),
        build_origin='tracked_source_and_public_Linux_dependencies',
        platform_font_adaptation=read(inner/'linux-platform-adaptation.json'))
    for key, name in (('index', INDEX), ('trust', TRUST), ('distribution', DISTRIBUTION)):
        value[key] = dict(path=name, sha256=sha(inner/name))
    expected = {entry['path']: entry['sha256'] for entry in inventory}
    for binding in value['bindings'].values():
        for name, checksum in binding['code'].items():
            require(expected.get(name) == checksum, 'Retained binding outside package: '+name)
    write(output/'configs/retained-c12-runtime-v1.json', value)
    print(json.dumps(dict(stage='retained_Linux_C12', files=len(inventory), archive_bytes=archive.stat().st_size)), flush=True)


def current_sources(source, output):
    # The reviewed source recipe includes fixtures/documents referenced by the
    # contracts. All current Python modules are included for dynamic imports.
    recipe = read(source/'configs/unified-runtime-sources-v4.json')
    names = {entry['path'] for entry in recipe['files']}
    for folder in ('src', 'scripts', 'configs'):
        names.update(path.relative_to(source).as_posix() for path in (source/folder).rglob('*')
                     if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc')
    names.update(('docker/unified_linux_service_v2.py', 'docker/prepare_source_release_v1.py',
                  'docker/smoke_source_release_v1.py'))
    names -= {INDEX, TRUST, DISTRIBUTION, 'runtime/retained-c12-runtime-v1.zip',
              'configs/retained-c12-runtime-v1.json'}
    copied = []
    for name in sorted(names):
        require(not name.startswith(('runtime/algorithm-deps/', '.git/', 'artifacts/c12/')),
                'Source recipe contains local runtime state')
        origin = source_input(source, name)
        require(origin.is_file(), 'Tracked current source missing: '+name)
        data = origin.read_bytes()
        # Pin source semantics independently of checkout CRLF settings.
        if origin.suffix in ('.py', '.json', '.md', '.yaml', '.toml', '.txt', '.html', '.css', '.js'):
            data = data.replace(b'\r\n', b'\n')
        write(output/name, data)
        copied.append(dict(path=name, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)))
    return copied


def adapt_outer(root, inner):
    runtime = root/'src/cad_recovery/unified_release_runtime_v1.py'
    patch(runtime, "os.name != 'nt'", "sys.platform != 'linux'")
    patch(runtime, "platform.machine() != 'AMD64'", "platform.machine() != 'x86_64'")
    patch(runtime, 'This pinned runtime requires Windows x64 CPython ', 'This pinned runtime requires Linux x86_64 CPython ')
    patch(runtime, 'Pinned Windows font differs: ', 'Pinned Linux font differs: ')
    patch(runtime, "    pg = root/'artifacts/service-postgres-v1/pgsql/bin/postgres.exe'\n    version = subprocess.run([str(pg), '--version'], cwd=pg.parent, env=child_environment(),\n                             check=True, capture_output=True, text=True, encoding='utf8').stdout.strip()",
          "    version = 'external PostgreSQL: require server_version_num 180006 in Linux entrypoint'\n    from .ocr_engine import _preflight\n    _preflight(root/'artifacts/models/ppocr-v5')\n    from .unified_linux_font_v2 import prepare as prepare_font\n    prepare_font(root)")
    patch(root/'scripts/unified_runtime_probe_v1.py',
          "roots = [ROOT/name for name in DEP_PATHS]+[ROOT/'src', ROOT/'scripts']",
          "roots = [ROOT/name for name in DEP_PATHS]+[ROOT/'src', ROOT/'scripts', ROOT/'docker']")
    # Font setup only: the outer runtime must never activate the old factories.
    compact = root/'src/cad_recovery/compact_runtime_v1.py'
    helper = (inner/'src/cad_recovery/compact_runtime_v1.py').read_text('utf8')
    helper = helper[helper.index('def _prepare_pinned_font(index):'):helper.index('def activate():')]
    patch(compact, 'def activate():', helper+'def activate():')
    patch(root/'src/cad_recovery/native_annotation_export_v1.py',
          "FONT_FILE = 'cambria.ttc'", "FONT_FILE = 'DejaVuSans.ttf'")
    patch(root/'src/cad_recovery/native_annotation_export_v1.py',
          'height=d.height,width=d.width,rotation=float(d.rotation)',
          'height=d.height,width=float(d.width),rotation=float(d.rotation)')
    for version in (4, 5, 6):
        script = root/f'scripts/run_unified_candidate_v{version}.py'
        marker = f'from cad_recovery.unified_contract_v{version} import'
        patch(script, marker,
              'from cad_recovery.unified_linux_font_v2 import prepare as prepare_font\nprepare_font(ROOT)\n'+marker)
    patch(root/'src/cad_recovery/unified_service_pipeline_v1.py',
          '    "r=json.loads(Path(sys.argv[2]).read_text(\'utf8\'));"',
          '    "from cad_recovery.unified_linux_font_v2 import prepare;prepare(root);"\n    "r=json.loads(Path(sys.argv[2]).read_text(\'utf8\'));"')
    patch(root/'src/cad_recovery/unified_result_compat_v1.py',
          "'unified-cad/5.0', 'unified-cad/6.0'):",
          "'unified-cad/5.0', 'unified-cad/6.0', 'unified-cad/2.0-linux.1', 'unified-cad/3.0-linux.1'):")
    patch(root/'src/cad_recovery/retained_numerical_runtime_v1.py',
          '        stage.rename(target)',
          '        from .retained_cache_publish_linux_v1 import publish\n        publish(stage,target)')


def seal(root):
    """Executed in a fresh interpreter, with no inner metadata adapters active."""
    sys.path[:0] = [str(root/name) for name in ('src', 'scripts', 'runtime/algorithm-deps')]
    from cad_recovery import compact_runtime_v1
    from cad_recovery.unified_contract_v4 import resolve_profile as default_binding
    from cad_recovery.unified_contract_v5 import resolve_profile as compact_binding
    from cad_recovery.unified_contract_v6 import resolve_profile as defense_binding
    from cad_recovery.retained_numerical_runtime_v1 import config
    require(compact_runtime_v1._active is None, 'Outer metadata adapters activated')
    retained = config(root)
    profiles = [default_binding(), compact_binding(), defense_binding()]
    require(profiles[2]['definition']['postprocess']['components'], 'Recognition profile has no enabled components')
    for version, binding in zip((4, 5, 6), profiles):
        write(root/f'configs/unified-numerical-v{version}.json', binding)
    release = read(root/'configs/unified-release-v4.json')
    release['runtime_version'] = VERSION
    release['numerical'] = dict(path='configs/unified-numerical-v4.json', profile_name=profiles[0]['name'],
        schema_version=profiles[0]['schema_version'], profile_sha256=profiles[0]['sha256'])
    release['additional_numerical_profiles'] = [dict(path=f'configs/unified-numerical-v{version}.json',
        profile_name=binding['name'], schema_version=binding['schema_version'], profile_sha256=binding['sha256'])
        for version, binding in zip((5, 6), profiles[1:])]
    font = font_descriptor()
    release['host_prerequisites'] = dict(platform='linux', machine='x86_64', implementation='CPython',
        python='3.14.6', external_PostgreSQL='18.6', bundled_font=font,
        manual_runtime_archives_required=False, host_font_mount_required=False)
    release['service'].update(entrypoint='docker/unified_linux_service_v2.py',
        additional_numerical_execution='retained_C12_compact_or_explicit_source_recovery', defense_profile_opt_in=True)
    release['acceptance'].update(Web_integration_verified=False, release_integration_verified=False,
        quality_admitted=False, manual_CAD_verified=False,
        selection_decision='source_build_requires_independent_HTTP_worker_CAD_verification')
    release['source_build'] = dict(runtime=VERSION, private_parent_image_required=False,
        retained_archive_generated_from_source=True, font_substitution_explicit=True,
        original_platform_qualification_is_ancestry_only=True)
    write(root/'configs/unified-release-v4.json', release)
    dependencies = {dist.metadata['Name']: dist.version for dist in
                    importlib.metadata.distributions(path=[str(root/'runtime/algorithm-deps')])}
    records = files(root)
    env_rows = [{key: entry[key] for key in ('path', 'sha256', 'size_bytes')}
                for entry in records if entry['kind'] == 'environment']
    archive = dict(filename='source-built-linux-environment-v1',
        sha256=hashlib.sha256(encoded(env_rows)).hexdigest(), size_bytes=sum(e['size_bytes'] for e in env_rows))
    environment = dict(schema_version='unified-environment/1.0', dependencies=dependencies,
        font=font, files=env_rows, archive=archive, platform='linux/amd64')
    write(root/'configs/unified-environment-v1.json', environment)
    records = files(root)
    # Also retain selected evidence/fixture paths outside managed directories.
    source_inputs = read(root/'source-build-inputs.json')
    existing = {entry['path'] for entry in records}
    for entry in source_inputs['files']:
        path = root/entry['path']
        if entry['path'] not in existing and path.is_file() and entry['path'] not in (INDEX, TRUST, DISTRIBUTION):
            records.append(row(root, path))
    records.append(row(root, root/'source-build-inputs.json'))
    pinned = {entry['path']: entry['sha256'] for entry in records}
    for binding in profiles:
        for name, checksum in binding['code'].items():
            require(pinned.get(name) == checksum, 'Outer numerical code omitted: '+name)
    additional = {binding['name']: binding['sha256'] for binding in profiles[1:]}
    index = dict(schema_version='compact-runtime/1.0', producer='prepare_source_release_v1/1.0',
        dependencies=dependencies, font=font, files=sorted(records, key=lambda e:e['path']),
        unified_release=dict(runtime_version=VERSION, service_version='V36',
            numerical_profile_sha256=profiles[0]['sha256'], additional_numerical_profiles=additional,
            service_entrypoint='docker/unified_linux_service_v2.py'),
        policy=dict(strict_no_extra_managed_files=True, original_C12_retained_in_separate_root=True,
            platform_and_font_identity_regenerated=True, quality_admitted=False, Web_connected=True))
    write(root/INDEX, index)
    write(root/TRUST, ('"""Generated source-built Linux trust anchor."""\nINDEX_SHA256 = '+repr(sha(root/INDEX))+'\n').encode())
    distribution = dict(schema_version='unified-runtime-distribution/1.0', platform='linux/amd64',
        runtime_version=VERSION, index_sha256=sha(root/INDEX), trust_sha256=sha(root/TRUST),
        release_contract_sha256=sha(root/'configs/unified-release-v4.json'),
        release_contract_path='configs/unified-release-v4.json', numerical_configuration_path='configs/unified-numerical-v4.json',
        numerical_profile_sha256=profiles[0]['sha256'], additional_numerical_profiles=additional,
        archive=archive, archive_files=len(env_rows), publication_status='source_build',
        Web_connected=True, quality_admitted=False)
    write(root/DISTRIBUTION, distribution)
    require(compact_runtime_v1._active is None, 'Outer metadata construction activated old adapters')
    print(json.dumps(dict(stage='SEALED_NOT_YET_QUALIFIED', runtime=VERSION,
        index_sha256=distribution['index_sha256'], files=len(records),
        retained_C12=retained['bindings']['c12']['sha256'], additional_profiles=additional)), flush=True)


def main(source, output):
    source, output = source.resolve(), output.resolve()
    require(sys.platform == 'linux', 'Build inside the pinned public Linux Python image')
    require(source != output and not source.is_relative_to(output), 'Distinct source and output roots required')
    require((output/'runtime/algorithm-deps').is_dir(), 'Install requirements.runtime.lock into output/runtime/algorithm-deps first')
    require(not (output/INDEX).exists(), 'Output already contains a sealed runtime')
    font = font_descriptor()
    write(output/'runtime/font/Fonts'/font['file'], FONT.read_bytes())
    license_path = Path('/usr/share/doc/fonts-dejavu-core/copyright')
    require(license_path.is_file(), 'DejaVu redistribution copyright notice is required')
    write(output/'runtime/font/LICENSE-DejaVu.txt', license_path.read_bytes())
    os.environ['WINDIR'] = str(output/'runtime/font')
    with tempfile.TemporaryDirectory(prefix='cad-source-build-') as temporary:
        work = Path(temporary)
        stage, inner = work/'selected-source', work/'retained-linux'
        reconstruct(source, stage)
        run(stage/'scripts/build_unified_service_v1.py', '--output', inner, cwd=stage)
        copy_models(source, inner, read(inner/INDEX))
        shutil.copytree(output/'runtime/algorithm-deps', inner/'runtime/algorithm-deps', copy_function=shutil.copy2)
        write(inner/'runtime/font/Fonts'/font['file'], FONT.read_bytes())
        write(inner/'runtime/font/LICENSE-DejaVu.txt', license_path.read_bytes())
        inner_adapter(source, inner, work, font)
        inputs = current_sources(source, output)
        retain(inner, output)
        # Preserve current canonical model names, independent of host case rules.
        for model in read(source/'src/cad_recovery/data/ocr-models-v1.json')['models']:
            origin = source/'artifacts/models/ppocr-v5'/model['filename']
            require(sha(origin) == model['sha256'], 'Canonical tracked model changed')
            write(output/'artifacts/models/ppocr-v5'/model['filename'], origin.read_bytes())
        adapt_outer(output, inner)
        write(output/'source-build-inputs.json', dict(schema_version='portable-source-release-inputs/1.0',
            files=inputs, historical_recipe_sha256=sha(source/RECIPE),
            snapshot_manifest_sha256=sha(source/'docker/source-snapshots-v36/manifest.json'),
            font=font, runtime=VERSION, external_runtime_archive_used=False,
            private_parent_image_used=False, numerical_recognition_algorithms_edited=False))
        run(Path(__file__).resolve(), '--seal', output, cwd=output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    parser.add_argument('--seal', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seal:
        require(len(args.paths) == 1, 'One runtime root required')
        seal(args.paths[0])
    else:
        require(len(args.paths) == 2, 'Source and output roots required')
        main(*args.paths)
