"""Recover a proven SQL rollback without re-running CV; observe uncertain COMMIT.

Only the opt-in C12 publication changes. Legacy paths, two-second statement
limits, owner/lease/deadline fences and the immutable child receipt stay intact.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from uuid import UUID

import psycopg
from psycopg.pq import TransactionStatus

from .service_profiles_v12.queue import publication_timeout
from .service_web_c12_v1.queue import Queue as Previous
from .web_c12_profile_v1 import NAME

LOG = logging.getLogger(__name__)
POLICY = dict(version='sealed-publication/1.0', maximum_write_attempts=2,
              statement_timeout_ms=2000, maximum_readbacks=1,
              retry_requires='UPDATE statement timeout and acknowledged rollback to IDLE',
              uncertain_commit='read exact durable receipt; never replay write',
              changes_geometry=False)


@dataclass(frozen=True)
class Outcome:
    accepted: bool = False
    error: Exception | None = None
    rollback_confirmed: bool = False
    stage: str = 'acknowledged'


class Queue(Previous):
    def _publish_once(self, run, manifest, summary, deadline):
        key = ('profile', str(run['id']), str(run['owner']))
        stage = 'connect'
        with self._lease_lock:
            connection = self._leases.get(key)
            try:
                if connection is None or connection.closed:
                    connection = self.connect_worker()
                    self._leases[key] = connection
                if connection.info.transaction_status != TransactionStatus.IDLE:
                    raise ValueError('Publication connection has an unfinished transaction')
                stage = 'begin'
                with connection.transaction():
                    if not publication_timeout(connection, deadline):
                        return Outcome(accepted=False)
                    stage = 'update'
                    changed = connection.execute("""UPDATE cad_service_v1.runs
                        SET status='completed',manifest=%s,summary=%s,error=NULL,
                            owner=NULL,lease_until=NULL,finished_at=clock_timestamp()
                        WHERE id=%s AND owner=%s AND status='running'
                            AND lease_until>clock_timestamp() AND clock_timestamp()<%s""",
                        (self.json(manifest), self.json(summary), run['id'], run['owner'], deadline)).rowcount
                    stage = 'commit'
                return Outcome(accepted=changed == 1)
            except Exception as error:
                # The transaction context must have received ROLLBACK's ACK.
                # A cancel during COMMIT, user cancellation or broken connection
                # cannot be treated as this safe retry case.
                primary = getattr(getattr(error, 'diag', None), 'message_primary', '') or ''
                rolled_back = (stage == 'update' and isinstance(error, psycopg.errors.QueryCanceled)
                               and 'statement timeout' in primary
                               and connection is not None and not connection.closed
                               and connection.info.transaction_status == TransactionStatus.IDLE)
                if not rolled_back:
                    self._leases.pop(key, None)
                    if connection is not None:
                        connection.close()
                return Outcome(error=error, rollback_confirmed=rolled_back, stage=stage)

    def _observe(self, run, manifest, summary, deadline):
        """One read-only lookup; no SELECT FOR UPDATE, renewal or completion write."""
        if datetime.now(timezone.utc) >= deadline:
            return False
        with self.connect_worker() as connection:
            with connection.transaction():
                connection.execute('SET TRANSACTION READ ONLY')
                if not publication_timeout(connection, deadline):
                    return False
                row = connection.execute("""SELECT id,job_id,version,status,manifest,summary,options
                    FROM cad_service_v1.runs WHERE id=%s""", (run['id'],)).fetchone()
                return bool(row and row['status'] == 'completed'
                            and str(row['id']) == str(run['id'])
                            and str(row['job_id']) == str(run['job_id'])
                            and row['version'] == run['version']
                            and row['options'] == run['options']
                            and row['manifest'] == manifest and row['summary'] == summary)

    def finish(self, run, *, manifest=None, summary=None, error=None, deadline=None):
        if error is not None or run.get('options', {}).get('profile') != NAME:
            return super().finish(run, manifest=manifest, summary=summary, error=error, deadline=deadline)
        if not isinstance(manifest, dict) or not isinstance(summary, dict) or not isinstance(deadline, datetime):
            raise ValueError('Completion requires manifest, summary and deadline')
        if deadline.tzinfo is None or deadline.utcoffset() is None:
            raise ValueError('Publication deadline must be timezone aware')
        identity = {key: str(UUID(str(run[key]))) for key in ('id', 'owner', 'job_id')}
        expected = f"attempts/{identity['id']}/{identity['owner']}/result-manifest.json"
        if manifest.get('path') != expected or not isinstance(manifest.get('sha256'), str) or len(manifest['sha256']) != 64:
            raise ValueError('Publication receipt belongs to a different attempt')
        if summary.get('processing_profile') != run['options'].get('_profile_binding'):
            raise ValueError('Publication profile differs from queued binding')
        states = []
        self.last_publication = dict(run_id=identity['id'], attempt_id=identity['owner'], states=states,
                                     write_attempts=0, readbacks=0)
        for attempt in range(POLICY['maximum_write_attempts']):
            if datetime.now(timezone.utc) >= deadline:
                states.append('deadline_expired')
                return False
            self.last_publication['write_attempts'] += 1
            outcome = self._publish_once(run, manifest, summary, deadline)
            if outcome.error is None and outcome.accepted:
                states.append('published')
                return True
            if outcome.rollback_confirmed:
                states.append('statement_timeout_rollback_confirmed')
                LOG.warning('Publication rollback confirmed: run=%s attempt=%s write=%d',
                            identity['id'], identity['owner'], attempt + 1)
                if attempt + 1 < POLICY['maximum_write_attempts']:
                    continue
            # False CAS may also mean an earlier exact receipt already committed.
            # An ambiguous COMMIT is NEVER a reason to issue a second UPDATE.
            self.last_publication['readbacks'] += 1
            try:
                observed = self._observe(run, manifest, summary, deadline)
            except Exception:
                states.append('readback_unavailable')
                if outcome.error is not None:
                    raise outcome.error
                raise
            if observed:
                states.append('durable_receipt_confirmed')
                LOG.warning('Exact durable publication observed: run=%s attempt=%s',
                            identity['id'], identity['owner'])
                return True
            states.append('uncertain' if outcome.error is not None else 'fenced')
            if outcome.error is not None:
                raise outcome.error
            return False
        raise AssertionError('Publication attempt bound exhausted unexpectedly')
