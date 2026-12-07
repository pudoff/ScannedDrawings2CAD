"""Reject mixed release namespaces before any profile or child is selected."""
import pytest
from cad_recovery import unified_release_runtime_v1 as release
from cad_recovery import unified_service_entry_v1 as launch


@pytest.mark.parametrize('metadata,expected',[
    ({},(release.CONTRACT,release.NUMERICAL)),
    (dict(release_contract_path=release.CONTRACT,numerical_configuration_path=release.NUMERICAL),
     (release.CONTRACT,release.NUMERICAL)),
    (dict(release_contract_path=release.RETAINED_CONTRACT,numerical_configuration_path=release.RETAINED_NUMERICAL),
     (release.RETAINED_CONTRACT,release.RETAINED_NUMERICAL))])
def test_known_complete_pairs(metadata,expected):
    assert release.release_paths(metadata)==expected


@pytest.mark.parametrize('metadata',[
    dict(release_contract_path=release.RETAINED_CONTRACT),
    dict(numerical_configuration_path=release.RETAINED_NUMERICAL),
    dict(release_contract_path='../foreign.json'),
    dict(numerical_configuration_path='configs/foreign.json')])
def test_mixed_or_arbitrary_paths_fail(metadata):
    with pytest.raises(ValueError,match='mixed release'):release.release_paths(metadata)


@pytest.mark.parametrize('cache',['retained-numerical-v1','c12'])
def test_launcher_controls_cannot_write_into_retained_runtime(tmp_path,cache):
    with pytest.raises(ValueError,match='pinned runtime'):
        launch.control_root(tmp_path,{'CAD_SERVICE_LAUNCHER_ROOT':str(tmp_path/'artifacts'/cache/'control')})
