"""V36 service admission around the unchanged installed numerical contract."""
from pathlib import Path
from .unified_release_runtime_v1 import check, digest, load_distribution

ROOT = Path(__file__).resolve().parents[2]


def verify(root=None):
    root = Path(root or ROOT).resolve()
    if root != ROOT:
        raise ValueError('Service imports must belong to the requested runtime root')
    _, index, contract = load_distribution(root)
    if (contract['service']['version'] != 'V36'
            or contract['service']['integration_state'] not in ('M6_selected_C12','stage4_retained_C12_API_IO_guard')
            or not contract['service'].get('Web_connected')):
        raise ValueError('This package has no pinned V36 Web integration')
    verification = check(root)
    from unified_runtime_probe_v1 import imported_files
    imported = imported_files()
    pinned = {row['path'].casefold():row for row in index['files']}
    for name in imported:
        row = pinned.get(name.casefold())
        if row is None or digest(root/name) != row['sha256']:
            raise ValueError('Service import outside installed runtime: '+name)
    return dict(schema_version='unified-service-runtime/1.0', version='36.0',
        runtime_version=contract['runtime_version'], runtime_index_sha256=verification['runtime_index_sha256'],
        numerical_profile_sha256=verification['numerical_profile_sha256'],
        service_wired=True, quality_admitted=False, manual_CAD_verified=False,
        services_started=False, imported_files=imported, installed_verification=verification)
