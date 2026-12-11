"""Prepare only five accepted service files over the exact current Linux image."""
import argparse, ast, hashlib, json
from pathlib import Path

BASE_IMAGE = 'scanned-drawings-to-cad@sha256:08460d557089d02c22115c4e92aca3f7ce3f6839196d459f77620a15d753f2b3'
BASE_INDEX = 'e8a2ed37fa8d2256478af0b5788b673c07c0096197d17b3e13efe5c6289dd982'
VERSION = 'unified-runtime/6.1-cv-diagnostics-linux.1'
FILES = ('src/cad_recovery/nested_cv_failure_v1.py', 'src/cad_recovery/unified_service_pipeline_v1.py',
         'src/cad_recovery/service_unified_v1/worker.py', 'src/cad_recovery/service_unified_v1/assets.py',
         'src/cad_recovery/service_unified_v1/api.py')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream: stream.write(data)
def bootstrap(path):
    tree = ast.parse(path.read_text('utf-8'))
    nodes = [n for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'BOOTSTRAP' for t in n.targets)]
    if len(nodes) != 1: raise ValueError('One numerical BOOTSTRAP required')
    return ast.literal_eval(nodes[0].value)

def main(source, parent, output):
    source, parent, output = source.resolve(), parent.resolve(), output.resolve()
    if output.exists(): raise ValueError('New context required')
    if sha(parent/'index.json') != BASE_INDEX: raise ValueError('Exact parent index required')
    rows = []
    for name in FILES:
        path = source/name
        if path.is_symlink(): raise ValueError('No linked source')
        data = path.read_bytes(); row = dict(path=name, source_sha256=hashlib.sha256(data).hexdigest())
        if name.endswith('/unified_service_pipeline_v1.py'):
            text = data.decode('utf-8').replace('\r\n', '\n')
            anchor = '    "r=json.loads(Path(sys.argv[2]).read_text(\'utf8\'));"'
            if text.count(anchor) != 1: raise ValueError('Linux font bootstrap anchor changed')
            data = text.replace(anchor,
                '    "from cad_recovery.unified_linux_font_v2 import prepare;prepare(root);"\n'+anchor).encode()
        target = output/'overlay'/name; write(target, data)
        rows.append(dict(row, sha256=sha(target), size_bytes=len(data)))
    if bootstrap(output/'overlay/src/cad_recovery/unified_service_pipeline_v1.py') != bootstrap(parent/'unified_service_pipeline_v1.py'):
        raise ValueError('Numerical/Linux font BOOTSTRAP changed')
    generator = Path(__file__).with_name('linux_cv_diagnostics_metadata_v1.py')
    manifest = dict(schema_version='linux-cv-diagnostics-source-inputs/1.0', base_image=BASE_IMAGE,
        parent_index_sha256=BASE_INDEX, runtime_version=VERSION, files=rows,
        metadata_generator_sha256=sha(generator), numerical_code_changed=False, retained_C12_archive_unchanged=True)
    write(output/'overlay/linux-cv-diagnostics-source-inputs-v1.json', encoded(manifest))
    write(output/'tools/linux_cv_diagnostics_metadata_v1.py', generator.read_bytes())
    write(output/'tools/parent-index.json', (parent/'index.json').read_bytes())
    health_path = source/'infra/scripts/container/defense_healthcheck.py'
    if not health_path.is_file():
        health_path = source/'docker/defense_healthcheck.py'
    health = health_path.read_text('utf-8').replace('\r\n', '\n')
    assignments = [node for node in ast.parse(health).body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'EXPECTED_RUNTIME' for target in node.targets)]
    if len(assignments) != 1: raise ValueError('One explicit healthcheck runtime assignment required')
    assignment = assignments[0]
    if (len(assignment.targets) != 1 or assignment.end_lineno != assignment.lineno
            or ast.literal_eval(assignment.value) not in ('unified-runtime/6.0-defense-linux.1', VERSION)):
        raise ValueError('Known parent or candidate healthcheck required')
    lines = health.splitlines(keepends=True)
    lines[assignment.lineno-1] = 'EXPECTED_RUNTIME = '+repr(VERSION)+'\n'
    write(output/'deployment/defense_healthcheck.py', ''.join(lines).encode())
    write(output/'Dockerfile', ('FROM '+BASE_IMAGE+'\nUSER root\nCOPY overlay/ /app/\nCOPY tools/ /build-tools/\n'
        'RUN python -I -S -B /build-tools/linux_cv_diagnostics_metadata_v1.py --output /service-error-metadata --install\n'
        'COPY deployment/defense_healthcheck.py /opt/cad/defense_healthcheck.py\nUSER cad\nWORKDIR /app\n').encode())
    write(output/'.dockerignore', b'**\n!Dockerfile\n!overlay/\n!overlay/**\n!tools/\n!tools/**\n!deployment/\n!deployment/**\n')
    write(output/'context-receipt.json', encoded(manifest))
    print(json.dumps(dict(context=str(output), runtime_files=len(rows), parent_index_sha256=BASE_INDEX,
                         numerical_BOOTSTRAP_exact=True, runtime_version=VERSION)))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'parent', 'output'): parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(); main(args.source, args.parent, args.output)
