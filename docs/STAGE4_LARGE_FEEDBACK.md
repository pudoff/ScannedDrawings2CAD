# Large PNG feedback: exact one-bit temporary storage

This component changes only the large-PNG feedback raster allocation in
`cad_editor_learning_v1.page_ink`. The original decoder, Otsu calculation,
feature math, role/training protocol and small-image path remain unchanged.
No CV/OCR/worker conversion or model training was run for this component.

The fixed real D01 PNG is14058 by9946 (139820868pixels), SHA256
`c5c10a6a7d976eeef4c1671e55a0fc7c1978fe8fe57da8761a3f82faa3d7925c`.
The original native helper reproduced ENOSPC:139820868 gray bytes exceeded
its128MiB tmpfs. This was a direct helper failure, not a measured HTTP503.

The replacement authenticates two complete bounded PNG strip passes. The first
computes the unchanged histogram/threshold; the second authenticates the same
source SHA and metadata and writes the exact `gray <= threshold` mask, one bit
per pixel, with little bit order and zero row padding. Random queries return the
same uint8 zero/one values. D01 uses17485068 temporary bytes. Source limits
(600MP/32768px/50MiB),128MiB tmpfs,3GiB memory and CPU1 are unchanged.
ENOSPC/EDQUOT/EFBIG become explicit `RasterUnavailable`; integrity failures,
truncation and other I/O failures remain errors. Cleanup preserves primary errors.

36 checks passed in normal Python and the same36 with `-O`.
The real source's packed whole-mask SHA256 is
`aff465bde7525e07487fb39b801b9810c61b33ac777679853522d9f5dc0b3b36`.
Threshold130,8192 sampled pixels and a real nonempty21-value vector are exactly
equal to the original Windows gray-spool implementation. Native Linux normal/-O
preserve the same whole mask and samples with a real128MiB tmpfs. Its vector is
exactly equal to the original extractor within Linux. The original and new
Linux geometric log1p scalar both differ from Windows by1.1102230246251565e-16;
no tolerance replaces the exact same-platform comparison. The native original
math reference used an explicitly declared RAM gray spool, not a claim that the
old temporary-file allocation fits. New installed Windows source also passed.

The authoritative historical-geometry/HTTP test is `native-revision-v5`, using
`cad_recovery.service_unified_v1.api.create_web_app` in the actual final native
image, without source overlays. Its existing production universal-newline
adapter was required before reading the immutable Windows CRLF DXF. Explicit
preconditions checked38797entities,434 eligible unconfirmed LINEs and all38797
entities in the initial HTTP response. The first existing LINE (handle99,
THIN_GEOMETRY_DRAFT) had nonempty native139MP features. A QA role edit toCAD_THIN
survived actual PUT/idempotentPUT/revisedGET/DXF/feedbackZIP/registry/SQL. The
original coordinates/vector and all other entity type/layer/geometry fields
were preserved; the count stayed38797. No synthetic entity was added. Native
source, overview, original/corrected DXF and mappings were checked byte for byte.

While actual saved-revision labels were extracted, a different document GET
completed in0.04560s and progressGET in0.01094s. Peak1034424320bytes stayed within
3GiB; CPU1 and tmpfs128MiB were unchanged. No training runs, model activation or
user database mutation occurred. Owned QA containers were stopped; evidence and
volumes were retained. This QA role edit is not expert engineering-role truth,
trained-model acceptance or a new recognized whole-object quality result.

Correction to earlier evidence: native-revision-v3/v4 directly installed editor
routes, omitting the production newline adapter. Their historical CRLF DXF
parsed to zero entities, making the original-entity preservation loop vacuous;
those receipts remain as history and do not establish preservation of the full
DXF. Their configured64-LINE cap was mistakenly described as64 rejected LINEs,
although the recorded inspected count was0. That negative quality claim is
withdrawn. The correct production-factory v5 result above supersedes it.
`qa-admission-withdrawal-v1.json`, `historical_DXF_QA_parser_vacuity_v1.json` and
`corrected-production-factory-admission-v1.json` record the correction.

Development evidence lives in `artifacts/stage4-large-feedback-v1`: fixed
protocol/design, original errno, windows-legacy-v3/windows-packed-v3,
linux-packed-v4/linux-packed-O-v4,36-case JUnit reports and native-revision-v5.
The full source index and import checks are technical package admission, not
whole-stage8.1/scientific acceptance. All470/475 Windows and472/477 Linux bound
numerical code files were verified unchanged; both feedback files are excluded.
Original C12 capsules, previous packages/launchers and user history are retained.
The documentation/QA correction changes only metadata; its old indexed bytes
and source commits are retained for rollback. No GitHub push is performed.
