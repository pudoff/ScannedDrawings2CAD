"""Compose source text, crossing ARC recovery and source-owned axes in order."""
from copy import deepcopy
from pathlib import Path
import shutil

import ezdxf
import numpy as np
from PIL import Image

from .dataset_layout_v1 import digest, read
from .native_annotation_inputs_v1 import load_inputs
from .retained_numerical_runtime_v1 import cache_relative
from .source_text_publication_v1 import publish_file, MAXIMUM_PIXELS, MAXIMUM_TEXTS, MAXIMUM_ENTITIES
from .nested_source_text_claims_v1 import Incomplete
from .text_publication_native_v1 import NativeRereader
from .ocr_engine import LocalOCREngine
from .arc_crossing_recovery_v1 import propose as propose_arcs, apply_checked as apply_arcs
from .cad_axis_crossing_export_v1 import export as export_axes

ROOT = Path(__file__).resolve().parents[2]
POLICY = dict(version='defense-postprocess/1.0',
              components=['source_text_publication/1.0', 'arc_crossing_recovery/1.0', 'cad_axis_crossing/1.0'],
              execution_order=['text', 'arc', 'axes', 'compact'],
              text_native_source_suffixes=['.png', '.jpg', '.jpeg'],
              sealed_C12_child_unchanged=True, expected_values_are_inputs=False,
              quality_admitted=False, recognition_gain='measured_per_page')


def apply_page(source_dxf, target_dxf, packet_dir, source_path, profile_binding):
    source_dxf, target_dxf = Path(source_dxf).resolve(), Path(target_dxf).resolve()
    if source_dxf == target_dxf or target_dxf.exists():
        raise ValueError('New independent postprocess DXF required')
    if profile_binding['definition']['postprocess'] != POLICY:
        raise ValueError('Postprocess policy differs from the queued profile')
    if not Path(source_path).is_file() or not Path(packet_dir).is_dir():
        raise ValueError('Original source and C12 packet directory required')
    packet_dir, source_path = Path(packet_dir).resolve(), Path(source_path).resolve()
    base_output = packet_dir.parents[1]
    stem = packet_dir.name
    namespace = ROOT/cache_relative(ROOT)
    packet, protected, annotations, refs, _ = load_inputs(namespace, packet_dir/'experimental', base_output/(stem+'-ocr.json'))
    before, original_sha = digest(source_dxf), digest(source_path)
    target_dxf.parent.mkdir(parents=True, exist_ok=True)
    current = source_dxf
    components = []
    statistics = dict(visible_TEXT_added=0, whole_CENTER_added=0, ARC_pair_joins=0, annotation_pixels_transferred=0)
    text_target = target_dxf.parent/'text.dxf'
    reader = None
    def native(line, box, working_sha):
        nonlocal reader
        if reader is None:
            engine = LocalOCREngine(ROOT/'artifacts/models/ppocr-v5')
            reader = NativeRereader(source_path, target_dxf.parent/'native-reading', original_sha, packet,
                read(base_output/'input-adaptation.json'), read(base_output/(stem+'-preprocessing.json')), engine)
        return reader(line, box, working_sha)
    try:
        if source_path.suffix.lower() not in POLICY['text_native_source_suffixes']:
            text = dict(status='HOLD', reason='native_text_scope_single_raster_source', accepted=[])
        elif packet['gray'].size > MAXIMUM_PIXELS or len(annotations['lines']) > MAXIMUM_TEXTS:
            text = dict(status='HOLD', reason='text_working_frame_or_observation_budget', accepted=[])
        elif len(ezdxf.readfile(current).modelspace()) > MAXIMUM_ENTITIES:
            text = dict(status='HOLD', reason='text_CAD_entity_budget', accepted=[])
        else:
            with Image.open(packet_dir/'native-cad-v5/geometry-base-ownership.png') as image:
                ownership = np.asarray(image).copy()
            metadata = read(packet_dir/'native-cad-v5/geometry-base-objects.json')
            text = publish_file(current, text_target, packet, annotations, ownership, metadata,
                                protected, original_sha, native)
            if text['written']:
                current = text_target
                statistics['visible_TEXT_added'] = len(text['accepted'])
                statistics['annotation_pixels_transferred'] = text['glyph_pixels']
    except Incomplete as error:
        # This type also represents cancellation; only its two finite search
        # budget refusals are ordinary component holds. Unknown runtime errors
        # and cancellation must propagate to the supervising worker.
        if str(error) not in ('Source observation pair budget', 'Nested source group budget'):
            raise
        text = dict(status='HOLD', reason=str(error), accepted=[])
    except ValueError as error:
        text = dict(status='HOLD', reason=str(error), accepted=[])
    finally:
        if reader is not None:
            reader.close()
    components.append(dict(name='text', result=text))

    try:
        doc = ezdxf.readfile(current)
        proposal = propose_arcs(packet, annotations, doc)
        if proposal['operations']:
            receipt = apply_arcs(doc, packet['gray'], proposal)
            next_path = target_dxf.parent/'arcs.dxf'
            if next_path.exists():
                raise FileExistsError(next_path)
            doc.saveas(next_path)
            audit = ezdxf.readfile(next_path).audit()
            if audit.errors or audit.fixes:
                raise ValueError('Recovered ARC DXF requires repair')
            current = next_path
            statistics['ARC_pair_joins'] = len(receipt['ledger'])
            arc = dict(status='SOURCE_BOUND_ARC_PAIRS_RECOVERED', proposal=proposal, applied=receipt)
        else:
            arc = dict(status='NO_GAIN', proposal=proposal)
    except ValueError as error:
        arc = dict(status='HOLD', reason=str(error))
    components.append(dict(name='arc', result=arc))

    try:
        next_path = target_dxf.parent/'axes.dxf'
        axes = export_axes(current, next_path, packet['gray'], packet['roles'], packet['geometry'], annotations['heads'],
                           protected=protected)
        gain = len(axes['axis_crossing']['accepted'])
        axes['status'] = 'SOURCE_BOUND_AXES_RECOVERED' if gain else 'NO_GAIN'
        if gain:
            current = next_path
            statistics['whole_CENTER_added'] = gain
    except ValueError as error:
        axes = dict(status='HOLD', reason=str(error))
    components.append(dict(name='axes', result=axes))
    with current.open('rb') as incoming, target_dxf.open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    if digest(source_dxf) != before or digest(source_path) != original_sha or digest(target_dxf) != digest(current):
        raise ValueError('Source or candidate changed during postprocess')
    return dict(schema_version='defense-page-postprocess/1.0', policy=deepcopy(POLICY),
                profile_sha256=profile_binding['sha256'], source_sha256=original_sha,
                baseline_dxf_sha256=before, output_dxf_sha256=digest(target_dxf),
                components=components, statistics=statistics, source_observations=refs,
                recognition_gain=any(statistics[k] for k in ('visible_TEXT_added', 'whole_CENTER_added', 'ARC_pair_joins')),
                baseline_unchanged=True, status='SOURCE_BOUND_POSTPROCESS_COMPLETE')
