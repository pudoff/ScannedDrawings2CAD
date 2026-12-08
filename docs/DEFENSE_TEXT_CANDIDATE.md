# Source text publication candidate, 8 December 2026

This candidate adds visible editable TEXT from existing, unchanged OCR observations.
It combines the previously tested digital margin ruling and unique nested claim
proofs, then requires one exact original-resolution OCR confirmation. It is a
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
| `00d52e50491c8d2f` | `360` | 12 → 13 | 325 | 20,499 |
| `3588cac419b6711b` | `Колесо зубчатое` | 8 → 9 | 1,718 | 35,586 |

Both outputs have source partition XOR0, unchanged raw/layout/font, and DXF
audit0/0. Three other source rereadings on the second sheet were refused; foreign
CAD/OCR ownership also rejected proposals before OCR. Existing fragments stay
hidden. The evaluation strings in this table are not inference inputs.

The current working-resolution `(290±0,5)` observation still stays hidden. Its
partial component touches the rasterized OCR polygon, but fewer than three pixel
centres lie inside the continuous quadrilateral. The historical long-margin
ruling proof therefore does not apply; its thresholds were not weakened.

Evidence lives in the development repository under
`artifacts/stage4-defense-text-v1/qa/{ruling,nested}-current-v1` and
`{ruling,nested}-eval-v1`. The ruling output has an additional independent
`independent-readback-v2.json`; the nested `result.json` includes its complete
readback. `scripts/check_source_text_publication_v1.py` reproduces the candidate
pass over a newly completed C12 output, using the actual Linux implementation
for all existing modules and only five explicitly added candidate modules.

The first ruling QA used the product sources for existing modules. Eleven of
twelve direct dependencies were byte-identical to Linux; the remaining
`snapshot` difference was `width=d.width` versus `width=float(d.width)`. The later
QA bootstrap overlays only candidate modules. A failed initial font-bootstrap
attempt occurred before source/OCR/CAD operations. Earlier container mount and
missing-test-dependency setup failures likewise did not count as numerical runs.

Validation: 85 inherited predicate/claim tests and 21 new integration tests pass.
The two QA candidates are not a new Web release, NanoCAD acceptance, or a claim
that the third text target is delivered. Runtime/profile manifests, Web delivery,
compaction integration, and final CAD checks belong to the combined release.
