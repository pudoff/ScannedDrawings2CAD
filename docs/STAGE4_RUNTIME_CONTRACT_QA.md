# Runtime contract QA checkpoint

The current worker already selects `runtime_progress_v4.Progress` through
`child_lifecycle_v1`. Ten targeted scenarios passed in normal mode and with -O:
sequential/nested accounting, original exception identity, foreign phase order,
entry/exit persistence failures and nesting/name budgets. Historical V1/V2/V3
still contain an optimization-dependent pop; the negative control reproduces
one leaked phase under -O. These older files and frozen C12 stay unchanged.
An AST finding or a preflight import is not proof of dynamic reachability.

Use `scripts/m7_database_rollback_v2.py` for new Windows QA rehearsals. It is an
opt-in synthetic test, separate from the installed production entrypoints.
Its 18 invariant checks evaluate explicitly, including publication and the
repeated editor request that were previously inside assert. Each child phase
inherits and reports its parent's normal/-O mode. The old V1 script remains
as historical evidence; it is not qualified for optimized invocation.

Run the portable source controls from the checkout, using the installed
package's interpreter:

```text
.unified-service/v36-api-output-guard/.venv/Scripts/python.exe -I -S -B tests/check_m7_qa_v2.py scripts/m7_database_rollback_v2.py
.unified-service/v36-api-output-guard/.venv/Scripts/python.exe -I -S -B -O tests/check_m7_qa_v2.py scripts/m7_database_rollback_v2.py
```

The full rehearsal accepts `--runtime`, `--legacy-source` and a new `--output`.
It creates its own PostgreSQL18.6 cluster, four QA databases and synthetic
DXF/editor history; no inference, training or production database is used.
Existing output paths are refused. It stops only its owned server and retains
the databases, matching dump/storage archives, phase reports and diagnostics.
Private local QA connection/pass files remain in that evidence directory;
they are not release assets. Do not copy QA data into an installed runtime.

Qualification: one fresh normal rehearsal46.81s/463.64MiB and one fresh -O
rehearsal45.85s/460.73MiB; both exit0. All nine phase modes were verified in
each run. Synthetic backup/restore, idempotent initialization, old readback,
preserved automatic artifacts, pre/post-upgrade editor revisions and profile
queue boundaries passed. Both owned clusters stopped with PID files removed.
The source controls also passed in both modes. Actual proof is retained in
`artifacts/stage4-runtime-contract-qa-v1.json` and the referenced development
evidence; no runtime source or numerical binding was changed.

The rehearsal confirms that directly restarting a legacy worker against a
queue containing new-profile jobs is unsafe: the old worker can claim them.
Rollback requires a matching retained database/storage snapshot and an
explicit queue policy; history-only reading does not authorize old workers
to execute new profiles. Other assertion/producer-consumer audits, large-page
feedback, scientific quality and the whole Stage4 acceptance remain open.
