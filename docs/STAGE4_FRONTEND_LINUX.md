# Linux frontend source release 4.1

This separate local release retains the qualified IO guard and original native
C12 while adding explicit application-template postconditions. The installed
Windows and final Linux source sets passed full preflight and normal/-O actual
ASGI HTTP/check_assets controls. All generated UI asset bytes match the preceding
IO release. No new CV/OCR/worker conversion or training was run for this UI-only
change: numerical code, profiles and native binary environment stay identical.
Scientific quality and the whole Stage4 acceptance remain open.

| Identity | SHA-256 |
|---|---|
| Local Linux image | `a340280d39716f0dcb596c54ad7251825f24afda435e1e77b7b97af0dfdf5880` |
| Linux source index, 8334 files | `8c6685f81c9367a23b46e5cee6f455ba56dfce5206bea3e00a5ccfc43b3e5b5a` |
| Native default | `0e4330d83addd3d4cccf85bbd05aade470d47e21bd2599aaf18f297c78ec188a` |
| Native compact | `d3f10c3a4d40f0a23ce4dec2349fd875c35ba17037cf97c6d2f277d1ee5bef2e` |
| Original native C12 | `ec6a9e5bf22419957cbf9fd9624bfeffcb8413be660eab703b93d583b813d2ae` |
| Retained Linux capsule | `3d882853a7ea95dd23d336115d5de8348e27b013655c5e992fb2728575a9abe6` |
| External Cambria TTC | `84e70ccc1664482f4a960442c7a166c91a1b2cf98ff88c33cb73f79403f66d7b` |

The image is local, not published to a registry. Set CAD_CAMBRIA_TTC to the exact
host font path and use `infra/compose/qualification/compose.api-frontend-guard.yaml` explicitly:

```text
python3 cli.py docker api-frontend-guard config --quiet
python3 cli.py docker api-frontend-guard up
python3 cli.py docker api-frontend-guard stop
```

This is a new Compose project with separate database/documents volumes and a
loopback-only Web port. The preceding IO image5b66d8f4… and
`infra/compose/qualification/compose.api-output-guard.yaml` are retained, as are earlier installations.
Do not delete old volumes, replace existing history with empty storage or start
an older worker against new-profile queued jobs. Use a matching retained
database/storage snapshot and an explicit queue policy for rollback.

Reproduction uses `infra/scripts/build/build_linux_frontend_guard_context_v1.py` with the
original local native base898e3aa3…, the exact Linux capsule and its JSON
configuration. Build Dockerfile.prep with --network none --pull=false; run
`docker/linux_frontend_guard_metadata_v1.py --output /out` in that prepared
image, with the pinned font read-only; add only its generated payload as the
final layer. Verify the base layer prefix, full source/index, unchanged6999
native environment records, unchanged numerical profiles and actual imports
before use. The full command drivers and source-delta proofs remain in
ProjectPractice44Labs/artifacts/stage4-runtime-contract-audit-v1.

The Windows side uses a new `.unified-service/v36-api-frontend-guard` directory,
index `b94e64ab4cf3e4405751d41c642f9c778806b8567f6f57555b535e63d6babda9`
(10240 files), with the preceding607/5e3 numerical profiles and original Windows
C12 capsule unchanged. Both earlier development launchers remain available;
existing user history is not migrated automatically. The source admission
receipt is `artifacts/stage4-frontend-full-source-admission-v1.json`.
