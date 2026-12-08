"""One independent source-text candidate over an already completed C12 page."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--base-output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output-folder', type=Path, required=True)
    args = parser.parse_args()
    root = args.runtime_root.resolve()
    sys.path[:0] = [str(root/p) for p in ('runtime/algorithm-deps', 'artifacts/service-runtime-v1/deps',
                                        'artifacts/cv-skeleton-runtime-v1/deps', 'src')]
    # Keep every existing Linux implementation from the actual installed image.
    # Overlay only this explicitly enumerated new candidate dependency closure.
    import importlib.util
    import cad_recovery
    candidate = Path(__file__).resolve().parents[1]/'src/cad_recovery'
    for name in ('text_digital_edges_v1', 'native_text_publication_v1', 'digital_text_ruling_v1',
                 'nested_source_text_claims_v1', 'source_text_publication_v1'):
        full = 'cad_recovery.'+name
        spec = importlib.util.spec_from_file_location(full, candidate/(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module; setattr(cad_recovery, name, module); spec.loader.exec_module(module)
    import numpy as np
    from PIL import Image
    from cad_recovery.unified_linux_font_v2 import prepare as prepare_font
    prepare_font(root)
    from cad_recovery.native_annotation_inputs_v1 import load_inputs
    from cad_recovery.source_text_publication_v1 import publish_file, proposals
    from cad_recovery.text_publication_native_v1 import NativeRereader
    from cad_recovery.ocr_engine import LocalOCREngine
    from cad_recovery.dataset_layout_v1 import digest, read
    from cad_recovery.pipeline import write_json
    from cad_recovery.part_admission_v1 import object_sha

    start = time.perf_counter()
    args.output_folder.mkdir(parents=True, exist_ok=False)
    output = args.base_output.resolve(); private = output/'private/page-001'
    assert read(output.parent/'status.json') == {'ok': True}
    assert (output.parent/'sealed-result.json').is_file()
    report = read(output/'report.json')
    assert len(report['pages']) == 1 and report['source_sha256'] == digest(args.source)
    packet, protected, annotations, refs, _ = load_inputs(args.source_root, private/'experimental', output/'page-001-ocr.json')
    with Image.open(private/'native-cad-v5/geometry-base-ownership.png') as image:
        ownership = np.asarray(image).copy()
    metadata = read(private/'native-cad-v5/geometry-base-objects.json')
    before = proposals(packet, annotations, ownership, metadata)
    write_json(args.output_folder/'proposals.json', before)
    write_json(args.output_folder/'inputs.json', dict(source_sha256=digest(args.source),
               base_DXF_sha256=digest(output/'page-001.dxf'), base_report_sha256=digest(output/'report.json'),
               source_observations=refs, ownership_sha256=digest(private/'native-cad-v5/geometry-base-ownership.png'),
               geometry_metadata_sha256=digest(private/'native-cad-v5/geometry-base-objects.json'),
               candidate_module_sha256=digest(Path(__file__).resolve().parents[1]/'src/cad_recovery/source_text_publication_v1.py')))
    print('Bound working frame', packet['gray'].shape, 'OCR observations', len(annotations['lines']),
          'proposals', len(before['candidates']), flush=True)
    reader = None
    def native(line, box, working_sha):
        nonlocal reader
        if reader is None:
            engine = LocalOCREngine(root/'artifacts/models/ppocr-v5')
            reader = NativeRereader(args.source, args.output_folder/'native-reading', digest(args.source), packet,
                                   read(output/'input-adaptation.json'), read(output/'page-001-preprocessing.json'), engine)
        return reader(line, box, working_sha)
    try:
        result = publish_file(output/'page-001.dxf', args.output_folder/'candidate.dxf', packet,
                              annotations, ownership, metadata, protected, digest(args.source), native)
    finally:
        if reader is not None:
            reader.close()
    result['elapsed_seconds'] = time.perf_counter()-start
    result['base_profile_schema'] = report['processing_profile']['schema_version']
    write_json(args.output_folder/'result.json', result)
    lines = {r['id']: r for r in annotations['lines']}
    print(result['status'], 'queries', result['native_queries'],
          'published', [(r['ocr_line_id'], lines[r['ocr_line_id']]['raw']) for r in result['accepted']], flush=True)
    print('refused', result['refused'], flush=True)


if __name__ == '__main__':
    main()
