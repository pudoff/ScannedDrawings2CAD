"""Fresh source-only tight/context readings for bound dimension literals.

One native PNG preparation is shared by both readers. No prior prediction,
reference CAD, expected string, name, or confidence selects a reading.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from .dataset_layout_v1 import digest, read
from .grid_role_revision_v1 import sha
from .native_resolution_probe_v1 import registration
from .demo_input_v1 import _orientation_matrix
from .residual_text_publication_v1 import proposals
from .text_publication_native_v1 import NativeRereader
from .text_context_stability_v1 import ContextRereader, POLICY as CONTEXT_POLICY
from .ocr_engine import LocalOCREngine
from .pipeline import write_json


class SharedContextRereader(ContextRereader):
    """Use the frozen context algorithm on an already verified native page."""
    def __init__(self, owner, previous, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        for name in ('page', 'engine', 'source_sha', 'working_sha', 'matrix'):
            setattr(self, name, getattr(owner, name))
        self.queries = []
        self.previous = {r['ocr_line_id']: r for r in previous['decisions']}
        if (len(self.previous) != len(previous['decisions'])
                or previous['source_pixel_sha256'] != self.working_sha):
            raise ValueError('Previous source decisions differ')

    def close(self):
        # NativeRereader owns the page and closes it exactly once.
        write_json(self.folder/'native-queries.json', dict(policy=CONTEXT_POLICY,
            source_sha256=self.source_sha, working_source_sha256=self.working_sha,
            engine=self.engine.provenance, queries=self.queries, shared_native_page=True,
            reference_text_used_in_inference=False))


def collect(source, folder, packet, annotations, relations, adaptation, preprocessing, *,
            expected_source_sha256, expected_ocr_models, models):
    source, folder = Path(source), Path(folder)
    if digest(source) != expected_source_sha256 or adaptation['sha256'] != expected_source_sha256:
        raise ValueError('Original source identity differs')
    candidates, decisions, _ = proposals(packet, annotations, np.zeros_like(packet['gray'], bool))
    wanted = {i for r in relations['relations'] for i in r['ocr_line_ids']}
    selected = [r for r in candidates if r['line']['id'] in wanted]
    result = dict(schema_version='paired-dimension-fresh-evidence/1.0',
        source_pixel_sha256=sha(packet['gray']), source_sha256=expected_source_sha256,
        decisions=decisions, relation_ocr_ids=sorted(wanted), native_source_preparations=0,
        historical_predictions_used=False, source_CAD_used_in_inference=False,
        tight_queries=0, context_queries=0, confirmed_literals=0, unavailable_reason=None)
    if selected:
        # Registration refusal is an explicit unsupported frame, not permission
        # to select a historical crop or to fail an otherwise valid base DXF.
        try:
            registration(adaptation, preprocessing, packet['summary'],
                _orientation_matrix(adaptation['exif_orientation'], *adaptation['original_size_px']))
        except ValueError as error:
            result['unavailable_reason'] = str(error)
            for r in selected:
                r['decision']['reason'] = 'native_registration_unavailable'
        else:
            engine = LocalOCREngine(Path(models))
            actual = {r['filename']: r['sha256'] for r in engine.provenance['models']}
            expected = {r['filename']: r['sha256'] for r in expected_ocr_models}
            if actual != expected or not engine.provenance['offline']:
                raise ValueError('Native reader OCR models differ from the processing profile')
            owner = NativeRereader(source, folder/'tight', expected_source_sha256,
                packet, adaptation, preprocessing, engine)
            result['native_source_preparations'] = 1
            result['engine'] = engine.provenance
            context = None
            try:
                for item in selected:
                    decision = item['decision']
                    proof = owner(item['line'], decision['glyph_box_working_px'], result['source_pixel_sha256'])
                    decision.update(native_evidence=proof, promoted=proof['confirmed'], reason=proof['reason'])
                # Context decisions must not alias mutable final decisions.
                context = SharedContextRereader(owner, deepcopy(result), folder/'context')
                for item in selected:
                    decision = item['decision']
                    if not decision['promoted']:
                        continue
                    proof = context(item['line'], None, result['source_pixel_sha256'])
                    decision.update(native_evidence=proof, promoted=proof['confirmed'], reason=proof['reason'])
                result.update(tight_queries=len(owner.queries), context_queries=len(context.queries),
                    confirmed_literals=sum(r['promoted'] for r in decisions))
            finally:
                if context is not None:
                    context.close()
                owner.close()
            result['native_source_receipt'] = dict(path=str(owner.folder/'native-source'),
                metadata=owner.metadata, tight_queries_sha256=digest(owner.folder/'native-queries.json'),
                context_queries_sha256=digest(context.folder/'native-queries.json'))
    if digest(source) != expected_source_sha256:
        raise ValueError('Original source changed during native rereading')
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder/'evidence.json', result)
    return result
