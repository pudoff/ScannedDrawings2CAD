# Large PNG feedback: exact one-bit temporary storage

This component changes only the large-PNG feedback raster allocation in
`cad_editor_learning_v1.page_ink`. The original decoder, Otsu calculation,
feature vectors, role protocol, training threshold and small-image path remain
unchanged. No CV/OCR conversion or model training is part of this qualification.

The original native Linux helper failed on the fixed real D01 PNG
(14058 by9946,139820868pixels, SHA256
`c5c10a6a7d976eeef4c1671e55a0fc7c1978fe8fe57da8761a3f82faa3d7925c`):
its139820868-byte gray temporary file exceeded the existing128MiB `/tmp`.
The direct helper reproduced ENOSPC; an HTTP503 was not measured.

The replacement authenticates two complete bounded PNG strip passes. The first
computes the unchanged histogram/threshold; the second authenticates the same
source SHA and metadata and writes the exact `gray <= threshold` mask, one bit
per pixel, with little bit order and zero row padding. Random queries return the
same uint8 zero/one values. D01 uses17485068 temporary bytes. Source limits
(600MP/32768px/50MiB),128MiB tmpfs,3GiB memory and CPU1 are unchanged.
ENOSPC/EDQUOT/EFBIG become explicit `RasterUnavailable`; integrity failures,
truncation and other I/O failures remain errors. The context owns and closes
its spool and preserves a primary failure if cleanup also fails.

Component checks:36 cases passed in normal Python and the same36 with `-O`.
The real source's entire packed mask SHA is
`aff465bde7525e07487fb39b801b9810c61b33ac777679853522d9f5dc0b3b36`;
threshold130,8192 sampled pixels and a real nonempty21-value feature vector
are exactly equal to the original Windows gray-spool implementation.
Native Linux normal/`-O` preserve the same whole mask and all sample bytes under
the actual128MiB tmpfs. The vector is exactly equal to the unchanged original
extractor **within Linux**. Its geometric `log1p` scalar at index16 differs from
Windows by1.1102230246251565e-16, identically in the original and new code.
No tolerance was substituted for the exact same-platform comparison.
The native original reference uses an explicitly declared RAM gray spool
under3GiB solely to compare unchanged math; the delivered new helper uses a real
temporary file. Native measured cgroup peaks, including that reference, are
279748608/279916544bytes. This does not claim the original disk allocation fits.

Receipts live in the development checkout's
`artifacts/stage4-large-feedback-v1`: protocol/design, baseline errno,
`windows-legacy-v3`, `windows-packed-v3`, `linux-packed-v4`,
`linux-packed-O-v4` and two36-case JUnit reports. Failed harness attempts and
cross-platform exact-comparison failures are retained and explained in
`native-reference-extension-before-retry-v1.json`.

This is component evidence only. Actual revision/coordinate/label persistence,
continued independent document requests and full release admission are still
required. No whole-stage8.1 or engineering-quality acceptance is claimed.
The installed4.1 packages, runtime indices, original C12 capsule and prior
source/history remain unchanged until a separately qualified release delivery.


Owned native PostgreSQL/real HTTP transport check also passed (`native-revision-v3`).
The immutable historical D01 DXF (38797entities, SHA a1f5c5d…) and its real
2000by1414 overview were imported into a new QA database, without conversion.
Actual `source_context` selected139820868-pixel original feedback and inverted
its historical overview chain. GET/PUT/idempotentPUT/revisedGET/DXF/feedbackZIP/
registry passed; native source/overview/original/corrected DXF and mappings match.
An independent document GET completed in0.02355s before large label extraction
finished; progressGET0.00845s, cgroup peak644231168bytes, CPU1/3GiB/tmp128MiB.
No training runs, model activation or user data mutation occurred; own containers
were stopped and volumes/evidence retained.

The fixed first64 unconfirmed existing LINE controls had no nonempty native-source
feature. That negative result is retained; no broader search or threshold tuning
was attempted. A separately declared QA LINE was added on the already measured
real pixel stroke, mapped through the actual source chain. Its saved coordinates,
confirmation, role and extracted vector survived HTTP/ZIP/SQL. Every old entity's
type/layer/geometry fields stayed unchanged; the count increased by exactly this
one control. This is synthetic label transport on a real scan, **not** recognized
engineering geometry, expert truth or validation of training quality. The existing
LINE/native-support limitation remains open. Initial owned-volume permission
failure and the64-LINE negative attempt are preserved separately.
