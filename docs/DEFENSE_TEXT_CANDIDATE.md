# Source text publication candidate, 8 December 2026

This candidate adds visible editable TEXT from existing, unchanged OCR observations.
It combines digital margin ruling, unique nested claim, and separately certified
polygon boundary contact proofs, then requires one exact original-resolution OCR confirmation. It is a
postprocess over the completed, un-compacted C12 result. It does not change the
retained numerical runtime, the source OCR bank, geometry, fonts, or raw strings.

## Integration boundary

`cad_recovery.source_text_publication_v1.publish_file` takes:

- An immutable, completed C12 DXF and a **new** candidate output path.
- The `packet`, `annotations`, and head `protected` mask from
  `native_annotation_inputs_v1.load_inputs` on the same C12 page.
- `native-cad-v5/geometry-base-ownership.png` and
  `native-cad-v5/geometry-base-objects.json` from that page.
- The actual uploaded source SHA256 and a `NativeRereader` callback initialized
  with that source, C12 input adaptation, and page preprocessing.

The callback is invoked at most once for each independently qualified proposal.
The existing digital mechanism uses the whole-glyph bounding box plus two working
pixels; nested claims use the integer enclosure of the original OCR polygon.
The unchanged native reader adds its original one-source-pixel halo. A refusal
never selects another crop, threshold, model, or reading. Exact Unicode equality
is stricter than the reader's normalized literal test.

`prepare` does not mutate CAD. It checks whole source components, original roles,
head protection, geometry ownership, foreign OCR polygons, and actual visible CAD
bounds. `apply` only changes the existing TEXT layer/provenance and partitions its
own source SOLIDs into preserved residual and hidden source archive. The saved
result is independently reopened and compared against the entire original graph,
including tables, blocks, styles, and unrelated annotations. No expected values,
file names, target coordinates, or reference DXF enter the recognizer.

The component is bounded to 4,000,000 working pixels, 256 OCR observations,
100,000 modelspace entities, and the unchanged nested pair/source-query budgets.
Out-of-scope input must retain the baseline and report a component hold. A
`NO_GAIN` return creates no candidate DXF. Other failures must not replace the
baseline. The caller integrates successful outputs **before** residual compaction,
updates public annotation visibility/counts and source ownership counts from the
returned mask statistics, and publishes a new runtime/profile identity.

## Current-source evidence

Two complete fresh conversions used the actual installed Linux image
`sha256:b8af70fa3fafa345dc5435f45dd02dfb8223062171ddfe13e6629a9c39e62b4e`.
The retained runtime volume was read-only; a separate host QA directory overlaid
the storage path only inside disposable containers. Live services and history
were not modified. The candidate then processed the completed C12 DXFs.

| Source SHA prefix | Observed addition | Visible TEXT | Own pixels archived | Foreign entitydb objects exact |
|---|---|---:|---:|---:|
| `00d52e50491c8d2f` | `360`, `(290±0,5)` | 12 → 14 | 1,158 | 20,332 |
| `3588cac419b6711b` | `Колесо зубчатое` | 8 → 9 | 1,718 | 35,586 |

Both outputs have source partition XOR0, unchanged raw/layout/font, and DXF
audit0/0. Three other source rereadings on the second sheet were refused; foreign
CAD/OCR ownership also rejected proposals before OCR. Existing fragments stay
hidden. The evaluation strings in this table are not inference inputs.

The initial old ruling mechanism could not admit the current working-resolution
`(290±0,5)`: rasterization included 40 component pixels, although their centres
were outside or exactly on the continuous lower polygon edge. A new mechanism
was specified before code and OCR in `qa/boundary-design-v1/design-before-code.json`.
Exact rational half-plane tests prove the centre relation; each unit pixel cell
intersects at most half its area with the original polygon. The total intersection
is 9.9393796455 pixel units out of an 11,853-pixel source component.

A single witness quadrilateral shifted exactly two working pixels outward lets
the **unchanged** digital-stroke test certify the same separate straight ruling,
including full source-cell agreement, common slope, original 20% margin/60% span,
parallelism, centre residual, and uninterrupted source continuation guards. The
original OCR polygon, all role/ownership guards, and whole-glyph consume mask
remain unchanged. The new proposal uses the same fixed whole-glyph crop rule and
exact native source confirmation. Its additional 833 glyph pixels are the only
newly consumed source cells. The partial ruling is untouched.

The final first-sheet pass reused the existing `360` native receipt only after
exact source/working/raw/polygon/crop matching. It made two new one-shot source
queries: `(290±0,5)` agreed; a different existing observation `(2×45)` disagreed
with the native reading `(2×45°)` and stayed hidden. No reading was corrected.
The second fixed sheet's candidate list, original bank and baseline plan are
exactly the same after the boundary extension; it needed no new OCR.

Evidence lives in the development repository under
`artifacts/stage4-defense-text-v1/qa/{ruling,nested}-current-v1` and
`{ruling,nested}-eval-v1`. The final first-sheet two-text candidate is
`boundary-eval-v1/candidate.dxf`; its `result.json` includes the complete saved
graph readback. The nested `result.json` likewise includes its readback.
`scripts/check_source_text_publication_v1.py` reproduces the candidate
pass over a newly completed C12 output, using the actual Linux implementation
for all existing modules and only six explicitly added candidate modules.

The first ruling QA used the product sources for existing modules. Eleven of
twelve direct dependencies were byte-identical to Linux; the remaining
`snapshot` difference was `width=d.width` versus `width=float(d.width)`. The later
QA bootstrap overlays only candidate modules. A failed initial font-bootstrap
attempt occurred before source/OCR/CAD operations. Earlier container mount and
missing-test-dependency setup failures likewise did not count as numerical runs.

Validation: 85 inherited predicate/claim tests, 21 new integration tests, and 12
boundary predicate tests pass (118 total). The two final QA candidates contain
three new visible TEXT objects. They are not a new Web release or NanoCAD acceptance.
Runtime/profile manifests, Web delivery,
compaction integration, and final CAD checks belong to the combined release.
