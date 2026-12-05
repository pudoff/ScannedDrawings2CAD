"""Historical result reading must not depend on executing an old or current profile."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from cad_recovery.service_v1.storage import Storage as V1Storage
from cad_recovery.service_profiles_v9.storage import Storage
from cad_recovery.unified_result_compat_v1 import describe_report, load_result


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf8')


def records(*, schema='processing-profile/12.0', name='native_cad_layers_draft'):
    profile = dict(schema_version=schema, name=name, sha256='a'*64,
                   code={'frozen-old-code.py':'b'*64}, recorded_description='Исторический профиль')
    options = dict(profile=name, render_dpi=300)
    report = dict(schema_version='drawing-report/1.0', source_sha256='c'*64, status='needs_review',
                  page_count=1, pages=[dict(page_index=0)], processing_profile=profile,
                  processing_options=options)
    summary = {k:deepcopy(report[k]) for k in ('status','page_count','processing_profile','processing_options')}
    manifest = dict(schema_version='service-result/2.0', summary=summary, files=[])
    run = dict(status='completed', job_id='one', version=4, summary=deepcopy(summary),
               options={**deepcopy(options),'_profile_binding':deepcopy(profile)})
    return report, manifest, run


def sealed(tmp_path, *, version=2, report=None, manifest=None, run=None):
    if report is None:
        report, manifest, run = records()
    settings = SimpleNamespace(root=tmp_path.resolve(), max_output_bytes=1000000, max_output_files=100)
    files = Storage(settings)
    attempt = tmp_path/'attempt'
    output = attempt/'output'
    output.mkdir(parents=True)
    (output/'report.json').write_bytes(encode(report))
    (output/'page-001.dxf').write_bytes(b'0\nEOF\n')
    sealer = files if version == 2 else V1Storage(settings)
    run['manifest'] = sealer.seal(attempt, manifest['summary'])
    return files, run, output


@pytest.mark.parametrize('version', [1,2])
def test_historical_result_is_read_without_relabelling_or_modification(tmp_path, version):
    report, manifest, run = records()
    files, run, output = sealed(tmp_path, version=version, report=report, manifest=manifest, run=run)
    before = {p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    current = deepcopy(report['processing_profile'])
    current.update(name='native_cad_unified_draft', schema_version='unified-cad/1.0', sha256='d'*64)
    view = load_result(files, run, document=dict(id='one', input_sha256='c'*64), executable_profiles=[current])
    assert view['processing_profile'] == report['processing_profile']
    assert view['processing_profile']['schema_version'] == 'processing-profile/12.0'
    assert view['history_kind'] == 'historical_profile_result'
    assert view['versions']['numerical_profile_sha256'] is None  # "12" is not our C12.
    assert not view['new_run_policy']['recorded_profile_available']
    assert view['read_only'] and view['seal_verified']
    assert view['integrity_scope'] == ('nested_inventory' if version == 2 else 'manifest_and_public_report')
    assert {p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()} == before
    # Returned records cannot mutate caller-owned queue data.
    view['summary']['processing_profile']['name'] = 'changed'
    assert run['summary']['processing_profile']['name'] == 'native_cad_layers_draft'


def test_exact_installed_profile_is_available_but_never_authorizes_reexecution():
    report, manifest, run = records(schema='unified-cad/1.0', name='native_cad_unified_draft')
    report['processing_profile']['numerical_base_profile_sha256'] = 'e'*64
    manifest['summary']['processing_profile'] = deepcopy(report['processing_profile'])
    run['summary'] = deepcopy(manifest['summary'])
    run['options']['_profile_binding'] = deepcopy(report['processing_profile'])
    report['service_runtime_binding'] = dict(schema_version='unified-service-runtime/1.0', sha256='f'*64)
    installed = deepcopy(report['processing_profile'])
    view = describe_report(report,manifest,run,executable_profiles=[installed])
    assert view['new_run_policy'] == dict(recorded_profile_available=True, new_version_required=True,
                                         verified_worker_runtime_required=True, execution_authorized=False)
    assert view['versions']['result_metadata_schema'] == 'service-result/2.0'
    assert view['versions']['processing_profile_schema'] == 'unified-cad/1.0'
    assert view['versions']['numerical_profile_sha256'] == 'a'*64
    assert view['versions']['numerical_ancestor_sha256'] == 'e'*64
    assert view['versions']['recorded_runtime_fields']['service_runtime_binding']['sha256'] == 'f'*64
    assert not view['seal_verified']  # Pure JSON consistency is not disk verification.


@pytest.mark.parametrize('change', ['sha', 'code', 'same_name'])
def test_installed_profile_requires_whole_binding_match(change):
    report,manifest,run = records()
    installed = deepcopy(report['processing_profile'])
    if change == 'sha':
        installed['sha256'] = 'd'*64
    elif change == 'code':
        installed['code']['frozen-old-code.py'] = 'd'*64
    else:
        installed = dict(name=installed['name'], schema_version='future-profile/3.0', sha256='a'*64)
    view = describe_report(report,manifest,run,executable_profiles=[installed])
    assert not view['new_run_policy']['recorded_profile_available']
    assert view['processing_profile'] == report['processing_profile']


def test_future_unknown_profile_is_read_only_without_guessing_a_current_alias():
    report,manifest,run = records(schema='future-profile/42.0', name='some_future_profile')
    result = describe_report(report,manifest,run)
    assert result['processing_profile'] == report['processing_profile']
    assert result['history_kind'] == 'historical_profile_result'
    assert result['versions']['numerical_profile_sha256'] is None
    assert result['versions']['recorded_runtime_fields'] is None
    assert not result['new_run_policy']['recorded_profile_available']


def test_explicit_web_numerical_identity_is_separate_from_envelope():
    report,manifest,run = records(schema='processing-profile/web-c12/1.0', name='native_cad_c12_experimental')
    profile = report['processing_profile']
    profile['numerical_profile_sha256'] = 'd'*64
    manifest['summary']['processing_profile'] = deepcopy(profile)
    run['summary'] = deepcopy(manifest['summary'])
    run['options']['_profile_binding'] = deepcopy(profile)
    result = describe_report(report,manifest,run)
    assert result['processing_profile']['sha256'] == 'a'*64
    assert result['versions']['numerical_profile_sha256'] == 'd'*64


def test_unversioned_old_report_stays_unversioned(tmp_path):
    report = dict(source_sha256='c'*64, status='needs_review', page_count=1, pages=[])
    manifest = dict(schema_version='service-result/1.0', summary=dict(status='needs_review',page_count=1))
    run = dict(status='completed',options={})
    files,run,_ = sealed(tmp_path,version=1,report=report,manifest=manifest,run=run)
    result = load_result(files,run)
    assert result['history_kind'] == 'unversioned_result' and result['processing_profile'] is None
    assert not result['new_run_policy']['recorded_profile_available']
    assert result['versions']['processing_profile_schema'] is None
    assert result['consistency_checked'] == dict(SQL_summary=False,request_binding=False,document_source=False)


@pytest.mark.parametrize('fault', ['summary','binding','profile_name','processing_options','source','document','incomplete','metadata_schema'])
def test_inconsistent_old_records_are_rejected(fault):
    report,manifest,run = records()
    document = dict(id='one',input_sha256='c'*64)
    if fault == 'summary': run['summary']['page_count'] = 7
    elif fault == 'binding': run['options']['_profile_binding']['sha256'] = 'd'*64
    elif fault == 'profile_name': run['options']['profile'] = 'native_cad_unified_draft'
    elif fault == 'processing_options': report['processing_options']['render_dpi'] = 600
    elif fault == 'source': document['input_sha256'] = 'd'*64
    elif fault == 'document': document['id'] = 'another'
    elif fault == 'incomplete': run['status'] = 'running'
    elif fault == 'metadata_schema': manifest['schema_version'] = 'unknown-result/1.0'
    with pytest.raises(ValueError):
        describe_report(report,manifest,run,document=document)


def test_no_profile_can_be_invented_when_report_has_none():
    report,manifest,run = records()
    report.pop('processing_profile')
    with pytest.raises(ValueError,match='identities disagree'):
        describe_report(report,manifest,run)


@pytest.mark.parametrize('version', [1,2])
def test_sealed_report_mutation_is_rejected_even_for_old_v1(tmp_path,version):
    files,run,output = sealed(tmp_path,version=version)
    value = json.loads((output/'report.json').read_bytes())
    value['processing_profile']['name'] = 'native_cad_unified_draft'
    (output/'report.json').write_bytes(encode(value))
    with pytest.raises(ValueError):
        load_result(files,run)


def test_manifest_mutation_is_rejected(tmp_path):
    files,run,_ = sealed(tmp_path)
    path = files.path(run['manifest']['path'])
    path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError):
        load_result(files,run)


def test_oversized_report_does_not_get_read(tmp_path):
    files,run,_ = sealed(tmp_path)
    with pytest.raises(ValueError,match='size'):
        load_result(files,run,report_limit=20)


@pytest.mark.parametrize('extra', [b',"source_sha256":"'+b'd'*64+b'"', b',"invalid":NaN'])
def test_ambiguous_or_nonfinite_report_json_is_rejected(tmp_path,extra):
    report,manifest,run = records()
    settings = SimpleNamespace(root=tmp_path.resolve(),max_output_bytes=1000000,max_output_files=100)
    files = Storage(settings)
    attempt = tmp_path/'attempt'
    output = attempt/'output';output.mkdir(parents=True)
    (output/'report.json').write_bytes(encode(report)[:-1]+extra+b'}')
    run['manifest'] = files.seal(attempt,manifest['summary'])
    with pytest.raises(ValueError):
        load_result(files,run)


def test_selected_v2_records_direct_numerical_and_c12_ancestor():
    report, manifest, run = records(schema='unified-cad/2.0', name='native_cad_unified_draft')
    report['processing_profile']['numerical_base_profile_sha256'] = 'e'*64
    manifest['summary']['processing_profile'] = report['processing_profile']
    run['options']['_profile_binding'] = report['processing_profile']
    run['summary'] = deepcopy(manifest['summary'])
    view = describe_report(report, manifest, run)
    assert view['versions']['numerical_profile_sha256'] == report['processing_profile']['sha256']
    assert view['versions']['numerical_ancestor_sha256'] == 'e'*64
