# Linux API output guard

This document retains the qualified4.0 IO checkpoint. Reproduce it from the
matching source generation (main7c7c687c or its retained source snapshot).
The current4.1 source uses the [frontend release](STAGE4_FRONTEND_LINUX.md)
and its separate context builder; cross-generation source roots are rejected.

This separate V36 runtime uses the qualified native Linux C12, with the public
IO boundary in a new outer source root. The outer process does not activate
historical profile adapters. Only the original retained numerical child does.
No numerical source, model, threshold or historical qualification is rebound.

| Identity | SHA-256 |
|---|---|
| Local image | `5b66d8f49d73f63faba4ff0936999219c0a68e63fa26ddfb6a6fce277ce9e456` |
| Source index, 8332 files | `b8db3ef6eb4d7f9bf54d0e718884f7cb5e4e0009dfbdb8ba329603724670780c` |
| Default, schema4 | `0e4330d83addd3d4cccf85bbd05aade470d47e21bd2599aaf18f297c78ec188a` |
| Compact, schema5 | `d3f10c3a4d40f0a23ce4dec2349fd875c35ba17037cf97c6d2f277d1ee5bef2e` |
| Original native C12 | `ec6a9e5bf22419957cbf9fd9624bfeffcb8413be660eab703b93d583b813d2ae` |
| Retained Linux capsule, 277486311 bytes | `3d882853a7ea95dd23d336115d5de8348e27b013655c5e992fb2728575a9abe6` |
| External Cambria TTC | `84e70ccc1664482f4a960442c7a166c91a1b2cf98ff88c33cb73f79403f66d7b` |

The capsule contains 8312 original indexed files, three original trust records
and exactly one original binding.code dependency absent from that old index.
The additional dependency has its own explicit size/SHA inventory; missing,
duplicate, conflicting, unbound or changed entries fail verification, including
source-only checks. The original index and bindings stay unchanged. Cache
publication uses native renameat2 with RENAME_NOREPLACE; unsupported systems
fail closed. Existing or incomplete caches remain for diagnosis.

The image is local and is not published to a registry. Obtain the exact local
image, PostgreSQL18.6 image and external font from the release owner. The
Linux capsule differs from the Windows ZIP with the same filename. Keep them
in separate asset directories. No download or dependency installation occurs.

For source reproduction, `docker/build_linux_io_guard_context_v2.py` accepts
`--output`, `--retained-runtime-archive` and `--retained-runtime-configuration`.
The original base must be local tag `cad-v36-compact-stage4:linux-v2`, ID
`sha256:898e3aa3613dbb2ff6a2fa1c50241d009cb8aabec825f7ec66d2f6c620f92fd1`.
Build Dockerfile.prep offline with `--network none --pull=false`, execute
`docker/linux_io_guard_metadata_v2.py --output /out` inside that image with the
pinned font mounted, then add only its generated payload as the final layer.
Verify the original layer prefix, full source index and actual profile hashes
before use. The original QA context, commands and receipts are retained in
ProjectPractice44Labs/artifacts/stage4-api-output-guard-v1.

Set CAD_CAMBRIA_TTC to the exact host font path, then use:

```text
docker compose -f compose.api-output-guard.yaml config --quiet
docker compose -f compose.api-output-guard.yaml up -d
docker compose -f compose.api-output-guard.yaml stop
```

This explicit Compose project uses separate database/documents volumes and
publishes Web only on 127.0.0.1:8000. Existing Compose projects and their volumes
remain available. Do not remove old volumes or switch an existing history to
empty storage. Restore only a matching database/storage pair into a separate
installation, then verify recorded manifests and downloads before adoption.

Qualification: full native preflight, one small default CLI and one compact Web
conversion; default79 exact private-C12 files/DXF283 entities; compact75
unchanged files/203 sealed files/DXF11 entities; both audit0 errors/0 fixes.
Independent pixel XOR0, seven native entities and all native blocks preserved.
Distinct QA pg_dump/restore, restart/history and actual old-image DXF/report
downloads passed. The old runtime reports the new profile as historical and
unavailable for execution. All QA services stopped; data and failures retained.
Native cache race controls9 and supplemental inventory controls5 passed in
normal mode and with -O. These are IO and delivery checks on a synthetic fixture;
recognition quality, physical units and the whole Stage4 scope remain open.
