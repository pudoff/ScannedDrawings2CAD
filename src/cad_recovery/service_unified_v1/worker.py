"""The retained supervised lease/budget engine executes the isolated M3 route."""
from pathlib import Path
from datetime import datetime, timezone
import time
from cad_recovery.dataset_layout_v1 import digest
from cad_recovery.unified_service_profile_v1 import ProcessingOptions, validate_binding, ProfileError
from cad_recovery.web_c12_upload_v1 import Storage
from cad_recovery.runtime_cache_v1 import reap_dead_attempts
from cad_recovery.worker_contract_v1 import identity_for_run
from cad_recovery.cv_failure_diagnostics_v1 import public_failure_code
from cad_recovery.worker_attempt_v1 import record_failure
from cad_recovery.worker_attempt_v4 import execute_attempt
from cad_recovery.lease_keeper_v2 import LeaseKeeper
from cad_recovery.runtime_worker_v1 import LeaseLost
from cad_recovery.runtime_io_v1 import atomic_json
from .queue import Queue


def publish_with_lease(repo, run, keeper, manifest, summary, deadline):
    """Transfer from service keepalive to the existing bounded SQL publisher.

    No filesystem work remains here. A false or uncertain renewal cannot revive
    an expired/cancelled owner. An uncertain COMMIT is handled only by Queue's
    exact readback policy and the retained v4 attempt engine.
    """
    if datetime.now(timezone.utc) >= deadline:
        return False
    try:
        keeper.stop()
    except LeaseLost:
        return False
    if not keeper.alive() or datetime.now(timezone.utc) >= deadline:
        return False
    try:
        owned = repo.heartbeat(run)
    except Exception:
        return False
    if not owned or datetime.now(timezone.utc) >= deadline:
        return False
    return repo.finish(run, manifest=manifest, summary=summary, deadline=deadline)


def process_once(settings, queue=None, storage=None, *, runner=None):
    repo, files = queue or Queue(settings), storage or Storage(settings)
    repo.bind_storage()
    run = repo.claim()
    if run is None:
        return False
    started = time.monotonic()
    identity = identity_for_run(run)
    keeper = None
    try:
        source = files.path(run['input_path'])
        if digest(source) != run['input_sha256']:
            raise ProfileError('input_integrity', 'Uploaded source differs')
        stored = dict(run['options'])
        binding = stored.pop('_profile_binding', None)
        options = ProcessingOptions.model_validate(stored)
        validate_binding(options.profile, binding)
        reap_dead_attempts(files, f"attempts/{run['id']}")
        folder = files.attempt(run)
        initial_renewals = []
        keeper = LeaseKeeper(lambda: repo.heartbeat(run), settings.lease_seconds,
            report=initial_renewals.append)
        keeper.start()
        # Persist only after the actual SQL watchdog is active: durable I/O can
        # itself take longer than a lease on a busy Windows disk.
        atomic_json(folder/'service-lease.json', dict(
            schema_version='unified-service-lease/1.0', identity=identity.record(),
            scope='actual SQL ownership through final v4 filesystem work',
            initial_renewal=initial_renewals[-1]))
        execute_attempt(identity=identity, folder=folder, files=files, limits=settings, started=started,
            request=dict(source=str(source), input_sha256=run['input_sha256'], output=str(folder/'output'),
                options=options.model_dump(), profile_binding=binding),
            script=runner or Path(__file__).resolve().parents[3]/'scripts/service_unified_v1.py',
            heartbeat=keeper.alive,
            publish=lambda manifest,summary,deadline:publish_with_lease(
                repo, run, keeper, manifest, summary, deadline))
    except Exception as error:
        if not (files.root/'worker-events'/identity.request_id/(identity.attempt_id+'.json')).exists():
            record_failure(files, identity, 'prepare', error)
        code = public_failure_code(error)
        if code != 'lease_lost_or_cancelled':
            repo.finish(run, error=dict(code=code, message='Processing stopped; private diagnostics retained'))
    finally:
        try:
            if keeper is not None:
                keeper.stop(strict=False)
        finally:
            repo.close_heartbeat(run)
    return True
