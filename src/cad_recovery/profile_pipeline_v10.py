"""Activate source-bound annotation recovery for newly queued CAD drafts."""
from pathlib import Path
import os
from unittest.mock import patch

from . import profile_pipeline_v9 as previous
from .dataset_layout_v1 import digest, read
from .pipeline import write_json
from .profile_contract_v10 import HISTORICAL, resolve_profile, validate_binding, SCHEMA, SCHEMAS


def execute(request, progress):
    if digest(request['source']) != request['input_sha256']:
        raise ValueError('Source changed')
    with progress.phase('document_conversion'):
        run_profile(request['source'], request['output'], request['options'],
                    models=os.environ.get('CAD_DEMO_OCR_MODELS'), expected_binding=request['profile_binding'])


def run_profile(source, output, options, *, models=None, expected_binding=None):
    options = previous.ProcessingOptions.model_validate(options)
    binding = (validate_binding(options.profile, expected_binding) if expected_binding is not None
               else resolve_profile(options.profile))
    if binding['schema_version'] not in SCHEMAS:
        return previous.run_profile(source, output, options.model_dump(), models=models, expected_binding=binding)

    from . import native_cad_layers_candidate_v2 as stage
    from .native_dimension_recovery_v1 import export_recovered
    if binding['schema_version'] != HISTORICAL:
        from .native_dimension_recovery_v2 import recovery_pass
        decorate = None
        if binding['schema_version'] == SCHEMA:
            from .diameter_shelf_recovery_v1 import recover_shelves
            decorate = recover_shelves
        export_recovered = recovery_pass(models, decorate=decorate)
    baseline = stage.export_candidate

    def export(packet, annotations, target, *, protected=None, render=True):
        report = baseline(packet, annotations, target, protected=protected, render=False)
        return export_recovered(target, packet, annotations, report, render=render)

    with patch.object(stage, 'export_candidate', export):
        report = previous.run_profile(source, output, options.model_dump(), models=models,
                                      expected_binding=binding['core_binding'])
    output = Path(output)
    report['processing_profile'] = binding
    version = binding['schema_version'].split('/')[1]
    report['processing_execution']['interface_contract'] = f'CLI_and_worker_share_run_profile/{version}'
    report['parameters']['profile_version'] = version
    for page in report['pages']:
        prefix = f"page-{page['page_index']+1:03d}"
        annotation = read(output/f'{prefix}-native-annotations.json')
        recovery = annotation['arrow_dimension_recovery']
        exported = page['demo_export']
        exported.update(native_dimensions=annotation['native_dimension_count'],
                        automatic_dimensions=exported['automatic_dimensions']+recovery['recovered'],
                        visible_text_count=annotation['visible_text_count'],
                        review_text_count=annotation['native_text_count']+annotation['native_mtext_count']-
                        annotation['visible_text_count'],
                        arrow_dimension_recovery=recovery)
        coverage = page['search_completeness']
        coverage['profile_sha256'] = binding['sha256']
        write_json(output/page['artifacts']['search_completeness'], coverage)
        write_json(output/f'{prefix}-demo-export.json', exported)
        write_json(output/f'{prefix}-report.json', page)
    write_json(output/'profile-contract.json', binding)
    write_json(output/'report.json', report)
    write_json(output/'profile-artifacts.json', dict(
        schema_version=f'profile-artifacts/{version}', profile_sha256=binding['sha256'], source_sha256=report['source_sha256'],
        files=[dict(name=p.name, sha256=digest(p), size_bytes=p.stat().st_size)
               for p in sorted(output.iterdir()) if p.is_file() and p.name != 'profile-artifacts.json'
               and p.suffix in ('.json', '.png', '.dxf')]))
    return report
