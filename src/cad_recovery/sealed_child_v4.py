"""Attach the existing search coverage to the new CAD draft contract."""
from pathlib import Path
from types import SimpleNamespace

from .child_lifecycle_v1 import child_main as correlated_child
from .profile_contract_v10 import SCHEMAS
from .runtime_io_v1 import read_json
from .sealed_child_v1 import finalize as seal_result
from .sealed_child_v2 import add_coverage, finalize as finalize_previous
from .service_profiles_v9.storage import Storage


def child_main(path, operation):
    def execute(request, progress):
        operation(request, progress)
        if request.get('profile_binding', {}).get('schema_version') not in SCHEMAS:
            return finalize_previous(request, progress)

        def enriched(folder, summary):
            output = folder/'output'
            report = read_json(output/'report.json', limit=16*1024*1024)
            add_coverage(summary, report, output)
            files = Storage(SimpleNamespace(root=Path(request['_artifact_storage'])))
            return files.seal(folder, summary)

        return seal_result(request, progress, seal=enriched)

    return correlated_child(path, execute)
