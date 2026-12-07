"""Build the V36 service package with a separately retained original C12 numerical runtime."""
import argparse
import json
from pathlib import Path
import sys

# -I deliberately removes the script directory; admit only this package's
# sibling builder, not a module from the working directory or PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_unified_runtime_v2 import build, encoded, sha, ROOT, INDEX, TRUST, CONTRACT, read, inside


def build_service(root, output, *, retained_archive=None):
    root = Path(root).resolve()
    contract = read(inside(root, CONTRACT))
    service = contract.get('service', {})
    if (service.get('version') != 'V36'
            or service.get('integration_state') != 'stage4_retained_C12_API_IO_guard'
            or service.get('Web_connected') is not True):
        raise ValueError('A pinned V36 Web integration contract is required before building.')
    build(root, output,retained_archive=retained_archive)
    output = Path(output).resolve()
    index = json.loads((output/INDEX).read_text('utf8'))
    index['producer'] = 'build_unified_service_v2/1.0'
    index['policy']['Web_connected'] = True
    index['unified_release']['service_entrypoint'] = 'scripts/start_profiles_v36.py'
    (output/INDEX).write_bytes(encoded(index))
    index_sha = sha(output/INDEX)
    (output/TRUST).write_bytes(('"""Generated V36 runtime trust; numerical identity remains separate."""\n'
                              'INDEX_SHA256 = '+repr(index_sha)+'\n').encode())
    path = output/'unified-runtime-distribution.json'
    distribution = json.loads(path.read_text('utf8'))
    distribution.update(index_sha256=index_sha, trust_sha256=sha(output/TRUST), Web_connected=True)
    path.write_bytes(encoded(distribution))
    from cad_recovery.unified_release_runtime_v1 import load_distribution, verify_source
    _, checked, _ = load_distribution(output)
    verify_source(output, checked)
    return dict(output=str(output),runtime_index_sha256=index_sha,
                numerical_profile_sha256=distribution['numerical_profile_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--retained-runtime-archive',type=Path)
    args=parser.parse_args()
    print(json.dumps(build_service(ROOT,args.output,retained_archive=args.retained_runtime_archive)))
