"""Run the retained display-only renderer with the installed, pinned packages."""
import argparse
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'src'))
from cad_recovery.unified_service_entry_v1 import bootstrap_paths
bootstrap_paths(ROOT)
from cad_recovery.unified_release_runtime_v1 import digest, load_distribution, require_python
from unified_runtime_probe_v1 import imported_files


def verified_imports(index):
    pinned = {row['path']: row for row in index['files']}
    names = set(imported_files()) | {'scripts/render_comparison_v2.py', 'scripts/render_unified_comparison_v1.py'}
    for name in sorted(names):
        row = pinned.get(name)
        if row is None or digest(ROOT/name) != row['sha256']:
            raise ValueError('Unpinned display renderer import: ' + name)
    from cad_recovery import compact_runtime_v1
    if compact_runtime_v1._active is not None:
        raise ValueError('Historical metadata adapters are not part of this display process')
    return len(names)


def main(argv=None):
    require_python()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    request, output = Path(args.request).resolve(), Path(args.output).resolve()
    if request.parent != output.parent or output.exists() or request.stat().st_size > 65536:
        raise ValueError('Invalid derived rendering request/output')
    before, index, contract = load_distribution(ROOT)
    if contract['service']['version'] != 'V36':
        raise ValueError('Display renderer requires the V36 installed service')
    verified_imports(index)
    module = runpy.run_path(str(ROOT/'scripts/render_comparison_v2.py'))
    result = module['render'](json.loads(request.read_text('utf-8')))
    count = verified_imports(index)
    after, _, _ = load_distribution(ROOT)
    if after != before:
        raise ValueError('Display runtime changed during rendering')
    result['display_runtime'] = dict(runtime_index_sha256=before['index_sha256'],
                                    imported_files_verified=count, isolated=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False)


if __name__ == '__main__':
    main()
