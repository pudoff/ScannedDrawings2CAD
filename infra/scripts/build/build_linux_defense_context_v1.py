"""Prepare an explicit source overlay on the retained live 4.2 Linux image."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE_IMAGE = 'sha256:b8af70fa3fafa345dc5435f45dd02dfb8223062171ddfe13e6629a9c39e62b4e'
BASE_REFERENCE = 'scanned-drawings-to-cad:v36-4.2-local'
BASE_INDEX = '4107800354630c18b3f1e719d18bb481c1f5656c4239efc08eda63d0dc2cda63'
FILES = ('src/cad_recovery/unified_contract_v6.py', 'src/cad_recovery/unified_pipeline_v6.py',
         'src/cad_recovery/defense_postprocess_v1.py', 'scripts/run_unified_candidate_v6.py',
         'src/cad_recovery/unified_service_profile_v1.py', 'src/cad_recovery/unified_service_pipeline_v1.py',
         'src/cad_recovery/unified_release_runtime_v1.py', 'src/cad_recovery/unified_result_compat_v1.py',
         'src/cad_recovery/service_unified_v1/assets.py',
         'scripts/unified_runtime_probe_v1.py', 'docker/linux_defense_metadata_v1.py')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)+'\n').encode()


def checked(root, name):
    if '\\' in name or ':' in name or any(p in ('', '.', '..') for p in name.split('/')):
        raise ValueError('Unsafe source path')
    path = root/name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Source escaped checkout')
    for ancestor in (path, *path.parents):
        if ancestor == root:
            break
        if ancestor.is_symlink() or getattr(ancestor, 'is_junction', lambda: False)():
            raise ValueError('Linked source path')
    return path


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)


def replace(path, before, after):
    value = path.read_text('utf8')
    if value.count(before) != 1:
        raise ValueError('Platform adapter source differs: '+str(path)+' '+repr(before[:60]))
    path.write_text(value.replace(before, after), encoding='utf8', newline='\n')


def prepare(output, parent_index, extra_files=()):
    if sha(parent_index) != BASE_INDEX:
        raise ValueError('Current qualified Linux parent index differs')
    parent = json.loads(parent_index.read_text('utf8'))
    if parent['unified_release']['runtime_version'] != 'unified-runtime/4.2-large-feedback-linux.1':
        raise ValueError('Qualified Linux 4.2 parent required')
    output = output.absolute()
    if output.exists() or ROOT.resolve().is_relative_to(output.resolve()):
        raise ValueError('New non-ancestor context required')
    for path in (output, *output.parents):
        if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
            raise ValueError('Linked context destination')
    sys.path.insert(0, str(ROOT/'src'))
    from cad_recovery.demo_runtime_closure_v1 import static_closure
    closure, _ = static_closure(ROOT, ['scripts/run_unified_candidate_v6.py'])
    previous = {row['path'] for row in parent['files']}
    # Existing platform-specific sources stay in the qualified Linux parent.
    # Changed existing helpers require an explicit --extra-source argument.
    files = sorted(set(FILES) | set(extra_files) | (set(closure)-previous))
    overlay = output/'overlay'
    source_inputs = []
    for name in files:
        source = checked(ROOT, 'infra/scripts/build/linux_defense_metadata_v1.py' if name == 'docker/linux_defense_metadata_v1.py' else name)
        source_inputs.append(dict(path=name, sha256=sha(source)))
        write(overlay/name, source.read_bytes())
    write(overlay/'configs/defense-parent-index-v1.json', parent_index.read_bytes())
    runtime = overlay/'src/cad_recovery/unified_release_runtime_v1.py'
    replace(runtime, "os.name != 'nt'", "sys.platform != 'linux'")
    replace(runtime, "platform.machine() != 'AMD64'", "platform.machine() != 'x86_64'")
    replace(runtime, 'This pinned runtime requires Windows x64 CPython ', 'This pinned runtime requires Linux x86_64 CPython ')
    replace(runtime, 'Pinned Windows font differs: ', 'Pinned Linux font differs: ')
    replace(runtime, "    pg = root/'artifacts/service-postgres-v1/pgsql/bin/postgres.exe'\n    version = subprocess.run([str(pg), '--version'], cwd=pg.parent, env=child_environment(),\n                             check=True, capture_output=True, text=True, encoding='utf8').stdout.strip()",
            "    version = 'external PostgreSQL: require server_version_num 180006 in Linux entrypoint'\n    from .ocr_engine import _preflight\n    _preflight(root/'artifacts/models/ppocr-v5')\n    from .unified_linux_font_v2 import prepare as prepare_font\n    prepare_font(root)")
    replace(overlay/'scripts/unified_runtime_probe_v1.py',
            "roots = [ROOT/name for name in DEP_PATHS]+[ROOT/'src', ROOT/'scripts']",
            "roots = [ROOT/name for name in DEP_PATHS]+[ROOT/'src', ROOT/'scripts', ROOT/'docker']")
    script = overlay/'scripts/run_unified_candidate_v6.py'
    replace(script, 'from cad_recovery.unified_contract_v6 import',
            'from cad_recovery.unified_linux_font_v2 import prepare as prepare_font\nprepare_font(ROOT)\nfrom cad_recovery.unified_contract_v6 import')
    replace(overlay/'src/cad_recovery/unified_service_pipeline_v1.py',
            '    "r=json.loads(Path(sys.argv[2]).read_text(\'utf8\'));"',
            '    "from cad_recovery.unified_linux_font_v2 import prepare;prepare(root);"\n    "r=json.loads(Path(sys.argv[2]).read_text(\'utf8\'));"')
    replace(overlay/'src/cad_recovery/unified_result_compat_v1.py',
            "'unified-cad/5.0', 'unified-cad/6.0'):",
            "'unified-cad/5.0', 'unified-cad/6.0', 'unified-cad/2.0-linux.1', 'unified-cad/3.0-linux.1'):")
    names = sorted(p.relative_to(overlay).as_posix() for p in overlay.rglob('*') if p.is_file())
    receipt = dict(schema_version='linux-defense-overlay/1.0', base_image=BASE_IMAGE,
                   base_reference=BASE_REFERENCE, parent_index_sha256=BASE_INDEX,
                   source_inputs=source_inputs,
                   files=[dict(path=n, sha256=sha(overlay/n), size_bytes=(overlay/n).stat().st_size) for n in names],
                   retained_C12_archive_unchanged=True, admitted=False)
    write(overlay/'linux-defense-source-inputs-v1.json', encoded(receipt))
    write(output/'context-receipt.json', encoded(receipt))
    write(output/'Dockerfile.prep', ('FROM '+BASE_REFERENCE+'\nUSER root\nCOPY overlay/ /app/\nUSER cad\nWORKDIR /app\n').encode())
    write(output/'.dockerignore', b'**\n!overlay/\n!overlay/**\n!Dockerfile.prep\n')
    return dict(output=str(output), source_files=len(names), parent_index_sha256=BASE_INDEX, admitted=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent-index', type=Path, required=True)
    parser.add_argument('--extra-source', action='append', default=[])
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.parent_index, args.extra_source)))
