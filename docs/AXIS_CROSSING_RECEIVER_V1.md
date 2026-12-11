# Crossing axis receiver — 8 December 2026

This bounded receiver adds whole native CENTER LINE drafts using already
exported source LINE intervals. It fixes a source-assembly failure at crossings:
the fixed model of a clean measured LINE is used without refitting unrelated
junction fragments into that line. The unchanged v4 ink-pattern measurement
still checks every dash, gap, period, phase and the native A-aligned endpoints.
It does not estimate an axis from a filename, target coordinate or expected DXF.

Ambiguous contact fragments remain separate. Only existing visible source LINE
owners are transferred; off/frozen archives, ARC, CIRCLE, TEXT, DIMENSION and
residual HATCH/SOLID entities remain untouched. Existing whole CENTER objects
are neither recomputed nor consumed. A close aligned source beyond an endpoint
vetoes an ambiguous partial-axis claim. This is a conservative veto, not an
increase to the geometric acceptance tolerance (max 2 px / p95 1.25 px).

## Interface

`cad_axis_crossing_v1.apply(assembly, gray, roles, geometry, heads, ...)` returns
the bound assembly plus an `axis_crossing` audit. Incomplete searches publish no
provisional axes. `cad_axis_crossing_export_v1.export(source, target, gray,
roles, geometry, heads, ...)` reads an existing unitless DXF and writes a new
path with a `.axes.json` receipt. The source file is never overwritten.

The standalone script takes `--page-packet` (directory containing
`experimental/gray.png`, `roles.png`, `geometry.json`, `heads.json`),
`--source-dxf` and `--output-dxf`.

## Bounded evidence

The current Star packet comes from Web job
691f8f90-9578-48f7-ade6-a39b3cc87093, run
b20321d4-fdf8-4851-9fe5-d0019bff3296. The current public compact DXF SHA is
6ecec5712706e10904a67fc9e6035334cbb11d00f01d91a0729b0bd095ee0273.
The local receiver adds two whole CENTER LINE objects (lengths 840 and 780
working pixels), replacing 20 existing LINE fragments. Their visible dashes
have source-cell maximum distances 0.893 and 0.543 pixels. The previous
diagonal CENTER, DIMENSION20 and all 2,363 unrelated modelspace entity tags
survive exact readback. Source edge ownership is exact, audit 0/0.

The preselected negative Bolts packet is historical source341 at
`artifacts/stage4-coherent-source341-full-v2/c2f022ddcd67b6ad/output/private/page-001`.
It adds no axes; 17,074 entity tags survive unchanged. This check is not a new
Web conversion. Eight focused tests cover rotated source patterns, foreign
contact ownership, irregular gaps, text protection, source binding, a bounded
incomplete search and idempotence.

Evidence DXFs and receipts are outside the worktree in
`artifacts/stage4-defense-axes-v1/qa/{star,bolts}`. These local results require
fresh worker integration and final CAD inspection before being counted as
delivered product improvements. The receiver deliberately does not relax the
pattern test to fill missing or merged dashes.
