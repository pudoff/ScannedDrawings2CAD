"""Keep SQL ownership through frozen v4 final I/O without changing its code."""
import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cad_recovery.service_unified_v1 import worker
from cad_recovery.runtime_worker_v1 import LeaseLost
from test_unified_service_postgres_v1 import system


def publisher():
    repo = SimpleNamespace(heartbeat=Mock(return_value=True), finish=Mock(return_value=True))
    keeper = SimpleNamespace(stop=Mock(), alive=Mock(return_value=True))
    return repo, keeper, {'owner': 'same-owner'}, {'path': 'same-manifest'}, {'status': 'same-summary'}


def test_publisher_stops_keepalive_then_renews_and_passes_original_receipt_once():
    repo, keeper, run, manifest, summary = publisher()
    calls = []
    keeper.stop.side_effect = lambda: calls.append('stop')
    repo.heartbeat.side_effect = lambda r: calls.append('renew') or True
    repo.finish.side_effect = lambda r, **k: calls.append('finish') or True
    deadline = datetime.now(timezone.utc)+timedelta(seconds=30)
    assert worker.publish_with_lease(repo, run, keeper, manifest, summary, deadline)
    assert calls == ['stop', 'renew', 'finish']
    assert repo.finish.call_args.args[0] is run
    assert repo.finish.call_args.kwargs == dict(manifest=manifest, summary=summary, deadline=deadline)


@pytest.mark.parametrize('fault', ['expired_deadline', 'lost_during_stop', 'not_alive', 'false_renewal', 'failed_renewal'])
def test_unowned_or_expired_attempt_never_publishes_or_retries(fault):
    repo, keeper, run, manifest, summary = publisher()
    deadline = datetime.now(timezone.utc)+timedelta(seconds=30)
    if fault == 'expired_deadline': deadline = datetime.now(timezone.utc)-timedelta(seconds=1)
    if fault == 'lost_during_stop': keeper.stop.side_effect = LeaseLost()
    if fault == 'not_alive': keeper.alive.return_value = False
    if fault == 'false_renewal': repo.heartbeat.return_value = False
    if fault == 'failed_renewal': repo.heartbeat.side_effect = OSError('database unavailable')
    assert worker.publish_with_lease(repo, run, keeper, manifest, summary, deadline) is False
    repo.finish.assert_not_called()
    assert repo.heartbeat.call_count == (1 if fault in ('false_renewal', 'failed_renewal') else 0)


def test_deadline_expiring_during_final_renewal_never_reaches_publication(monkeypatch):
    repo, keeper, run, manifest, summary = publisher()
    before = datetime.now(timezone.utc)
    current = [before]
    monkeypatch.setattr(worker, 'datetime', SimpleNamespace(now=lambda zone: current[0]))
    def renew(r):
        current[0] = before+timedelta(seconds=2)
        return True
    repo.heartbeat.side_effect = renew
    assert worker.publish_with_lease(repo, run, keeper, manifest, summary, before+timedelta(seconds=1)) is False
    repo.finish.assert_not_called()


def test_unknown_commit_is_propagated_without_new_heartbeat_or_write():
    repo, keeper, run, manifest, summary = publisher()
    repo.finish.side_effect = OSError('unknown COMMIT outcome')
    with pytest.raises(OSError, match='unknown COMMIT'):
        worker.publish_with_lease(repo, run, keeper, manifest, summary, datetime.now(timezone.utc)+timedelta(seconds=30))
    assert repo.heartbeat.call_count == repo.finish.call_count == 1


@pytest.mark.skipif(not os.environ.get('CAD_M5_CONNECTION_FILE'), reason='requires owned M5 PostgreSQL cluster')
@pytest.mark.parametrize('cancel', [False, True])
def test_real_pg_and_frozen_v4_keep_lease_across_slow_final_io(system, monkeypatch, cancel):
    """Real SQL + real v4 engine; only the expensive numerical child is stubbed.

    A test-only six-second lease makes the demonstrated >lease final-write
    delay reproducible in eight seconds. Production keeps its ninety seconds.
    """
    from cad_recovery import worker_attempt_v4 as frozen
    from cad_recovery.service_unified_v1 import queue as queue_module
    from cad_recovery.service_v1.storage import write_json
    from cad_recovery.runtime_io_v1 import atomic_json
    from cad_recovery.web_c12_upload_v1 import Storage
    from cad_recovery.runtime_worker_v3 import BudgetError
    settings = replace(system.settings, lease_seconds=6, timeout_seconds=60)
    queue, files = queue_module.Queue(settings), Storage(settings)
    binding = dict(name='native_cad_unified_draft', schema_version='unified-cad/1.0', sha256='a'*64)
    monkeypatch.setattr(queue_module, 'resolve_profile', lambda name: binding)
    monkeypatch.setattr(worker, 'validate_binding', lambda name, value: binding if value == binding else pytest.fail('binding changed'))
    async def chunks():
        yield b'\x89PNG\r\n\x1a\ncontrolled source, no numerical execution'
    upload = asyncio.run(files.upload('lease-fixture.png', chunks()))
    created = queue.create(upload, {'profile': binding['name']})
    renewals, completions, computes, final_io = [], [], [], []
    original_heartbeat, original_finish = queue.heartbeat, queue.finish
    def heartbeat(run):
        value = original_heartbeat(run)
        renewals.append(dict(at=time.monotonic(), owned=value))
        return value
    def finish(run, **kwargs):
        if kwargs.get('error') is None:
            completions.append(kwargs)
        return original_finish(run, **kwargs)
    monkeypatch.setattr(queue, 'heartbeat', heartbeat)
    monkeypatch.setattr(queue, 'finish', finish)

    class FinalBudget:
        def __init__(self, started):
            self.started = started
        def check(self):
            if time.monotonic()-self.started > settings.timeout_seconds:
                raise BudgetError('processing_timeout')
        def finish(self, outcome):
            began = time.monotonic()
            if cancel:
                queue.cancel(upload['id'], 1)
                time.sleep(2.2)
            else:
                time.sleep(settings.lease_seconds+2)
            final_io.append(dict(seconds=time.monotonic()-began, outcome=outcome))

    def numerical_child(request, folder, artifact_files, limits, script, heartbeat, *, started, **kwargs):
        computes.append(dict(identity=request['_worker_identity'], started=time.monotonic()))
        assert heartbeat()
        output = folder/'output'
        output.mkdir()
        (output/'page-001.dxf').write_bytes(b'controlled immutable numerical output')
        summary = dict(status='needs_review', page_count=1, processing_profile=binding)
        write_json(output/'report.json', summary)
        manifest = artifact_files.seal(folder, summary)
        atomic_json(folder/'sealed-result.json', dict(schema_version='sealed-child/1.0',
            identity=request['_worker_identity'], manifest=manifest, summary=summary))
        return FinalBudget(started)
    monkeypatch.setattr(frozen, 'run_child', numerical_child)
    assert worker.execute_attempt is frozen.execute_attempt
    assert worker.process_once(settings, queue=queue, storage=files)
    row = queue.run(upload['id'], 1)
    assert len(computes) == row['attempts'] == 1
    assert len(final_io) == 1
    assert queue.claim() is None
    if cancel:
        assert row['status'] == 'failed' and row['error']['code'] == 'user_cancelled'
        assert not completions
    else:
        assert final_io[0]['seconds'] > settings.lease_seconds
        assert row['status'] == 'completed' and len(completions) == 1
        assert len(renewals) >= 5 and all(item['owned'] for item in renewals)
        assert row['manifest'] == completions[0]['manifest']
        files.manifest(row)
    service_receipt = files.root/('attempts/'+str(row['id'])+'/'+computes[0]['identity']['attempt_id']+'/service-lease.json')
    actual_lease = json.loads(service_receipt.read_text('utf-8'))
    assert actual_lease['initial_renewal']['initial_ownership_verified'] is True
    system.evidence.append(dict(check='real_PG_frozen_v4_final_IO_keepalive', cancelled=cancel,
        test_lease_seconds=settings.lease_seconds, production_lease_seconds_unchanged=90,
        final_io=final_io, numerical_child_calls=len(computes), publication_calls=len(completions),
        actual_SQL_renewals=len(renewals), attempts=row['attempts'], status=row['status'],
        frozen_engine_identity_retained=True))
