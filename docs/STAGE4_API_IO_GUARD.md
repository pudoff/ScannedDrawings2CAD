# Windows API output guard candidate

This separate V36 candidate uses `unified-runtime/4.0-api-output-guard`.
The public library exporter refuses existing outputs, including dangling links,
and exclusively creates a new DXF. Partial failed writes remain for diagnosis;
retry with a new destination. Original inputs and prior outputs are retained.

The default/compact profile names remain the same. Their schemas are now4/5.
The original C12 numerical runtime, its original exporter and all numerical
bindings are retained in a separately verified capsule. Numerical algorithms,
models and recognition thresholds are unchanged. Existing scientific evidence
is not rebound to modified public source files. This is not new recognition,
engineering type, dimension accuracy or physical units acceptance.

Two offline assets are required. Neither is stored as a binary Git object:

| Asset | Bytes | SHA-256 |
|---|---:|---|
| `runtime-win-cp314-v31-20261125.zip` |342361833|`7e9e1027a3698986f67117714a6960f7bc81d78dcf7a8e48fde1f9cee9adb938`|
| `retained-c12-runtime-v1.zip` |281707955|`7c82942d4a17d7846b95cfe5e8e9b664f184d7c42c7536c647eca835cb78c561`|

Use the commands in [QUICKSTART](../QUICKSTART.md). Installation verifies both
assets, the complete installed index and actual dependency imports. It starts
no service or database. The retained cache uses a shorter directory key for
Windows DLL path compatibility; full hashes authenticate the complete archive
and every indexed source/environment file. Changed or partial caches fail
closed and are retained for diagnosis. Do not repair them by bypassing checks.

The new installation directory is `.unified-service/v36-api-output-guard`.
Keep `.unified-service/v36-compact` and `.unified-service/v36-c12` intact.
New installations have separate data. Before moving existing history, stop
the owning service, retain a matching PostgreSQL backup and full storage copy,
restore into an isolated new installation and verify documents, manifests,
downloads and editor revisions. No automatic migration or historical recompute
is performed. Explicit storage overrides must use the new retained workspace
and cannot overlap its indexed inputs. An explicit DSN remains externally
managed; the launcher never starts or stops that database.

Windows native TEMP imposes an additional startup constraint. The service
checks the prospective owned UUID/UUID scratch path before starting services
or a database, allowing at most240 UTF-16 code units for that directory.
Choose a shorter new installation directory if rejected. Scratch stays inside
the measured attempt; an external TEMP or linked path does not bypass budgets.
The cache uses `artifacts/c12/<16hex>` and full hashes remain authoritative.

Rollback: stop the new installation using its own interpreter and
`scripts/start_profiles_v36.py --stop`, then use the retained previous package's
own interpreter and entrypoint. The Git launcher selects the new source recipe
and refuses a mismatched old package rather than overwriting it. Do not delete
old packages, PostgreSQL data or process ownership records. Restore only a
matching database/storage pair when testing rollback of migrated data.

Qualification checkpoint: full Windows offline preflight and a fresh original
Star CLI conversion passed, including84 actual payload files and DXF audit0/0.
The existing Star DIMENSION text20 remains present; unitless CAD measurements
are not relabelled as millimetres. Actual existing/dangling symlink API guards
passed in Linux normal/-O using the unchanged public exporter. The full new
Linux service release is unqualified; the prior separately qualified Linux
release remains available. Web/worker/history/backup-restore and final local
delivery remain pending for this candidate. No GitHub push is authorized.
