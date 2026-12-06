"""Profile-scoped claiming with the retained V35 publication state machine."""
from datetime import datetime, timezone
from uuid import UUID, uuid4

from cad_recovery.publication_queue_v1 import Queue as Previous, POLICY
from cad_recovery.unified_service_profile_v1 import NAME, NAMES, ProcessingOptions, resolve_profile


class Queue(Previous):
    @staticmethod
    def bound_options(options):
        parsed = ProcessingOptions.model_validate(options)
        return {**parsed.model_dump(), '_profile_binding': resolve_profile(parsed.profile)}

    def claim(self):
        # Older queued/running profiles belong to their exact retained worker.
        # Neither reclaim nor exhaustion marking touches them here.
        bindings = self.json({name: resolve_profile(name)['sha256'] for name in NAMES})
        with self.connect_worker() as connection:
            connection.execute("""UPDATE cad_service_v1.runs SET status='failed',owner=NULL,
                lease_until=NULL,finished_at=clock_timestamp(),error=%s
                WHERE status='running' AND lease_until<=clock_timestamp() AND attempts>=%s
                AND (%s::jsonb ->> (options->>'profile'))=options->'_profile_binding'->>'sha256'""",
                (self.json(dict(code='attempts_exhausted', message='Worker lease expired too many times')),
                 self.settings.max_attempts, bindings))
            row = connection.execute("""SELECT id FROM cad_service_v1.runs
                WHERE (status='queued' OR (status='running' AND lease_until<=clock_timestamp()))
                AND attempts<%s AND (%s::jsonb ->> (options->>'profile'))=options->'_profile_binding'->>'sha256'
                ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1""",
                (self.settings.max_attempts, bindings)).fetchone()
            if row is None:
                return None
            run = connection.execute("""UPDATE cad_service_v1.runs SET status='running',owner=%s,
                lease_until=clock_timestamp()+%s*interval '1 second',attempts=attempts+1,
                started_at=clock_timestamp() WHERE id=%s RETURNING *""",
                (uuid4(), self.settings.lease_seconds, row['id'])).fetchone()
            document = connection.execute('SELECT * FROM cad_service_v1.documents WHERE id=%s',
                                          (run['job_id'],)).fetchone()
            return {**document, **run}

    def cancel(self, job_id, version):
        with self.connect() as connection:
            row = connection.execute("""UPDATE cad_service_v1.runs SET status='failed',owner=NULL,
                lease_until=NULL,finished_at=clock_timestamp(),error=%s
                WHERE job_id=%s AND version=%s AND status IN ('queued','running') RETURNING *""",
                (self.json(dict(code='user_cancelled', message='Processing cancelled by the user')),
                 job_id, version)).fetchone()
            if row is None:
                row = connection.execute('SELECT * FROM cad_service_v1.runs WHERE job_id=%s AND version=%s',
                                         (job_id, version)).fetchone()
            if row is None:
                raise KeyError((job_id, version))
            return row

    def finish(self, run, *, manifest=None, summary=None, error=None, deadline=None):
        if error is not None:
            return super().finish(run, error=error)
        if run.get('options', {}).get('profile') not in NAMES:
            raise ValueError('This worker cannot publish an historical profile')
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
        # Same two-write / one-readback state machine as V35. Inherited SQL
        # methods use the original run/options verbatim; no profile relabelling.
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
                if attempt + 1 < POLICY['maximum_write_attempts']:
                    continue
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
                return True
            states.append('uncertain' if outcome.error is not None else 'fenced')
            if outcome.error is not None:
                raise outcome.error
            return False
        raise AssertionError('Publication attempt bound exhausted unexpectedly')
