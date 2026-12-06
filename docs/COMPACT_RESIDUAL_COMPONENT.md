# Compact residual ink component

`cad_recovery.compact_residual_v3` converts a complete existing C12 DXF report without repeating OCR. It writes a new working DXF and an unchanged diagnostic copy of each original DXF into a new directory:

```powershell
python -B -m cad_recovery.compact_residual_v3 --report path/to/report.json --output new-output
```

The caller must supply the complete original report and its relative DXF files. Existing destinations are refused. This CLI is separate from the Web worker; no default profile is changed by this component commit.

The working drawing contains one selectable filled HATCH per four-connected residual ink component and layer. Disjoint-interior rectangle paths preserve empty cells and narrow bridges without native CAD ambiguity from touching island contours. Background connectivity is eight. Original SOURCE_INK/ANNOTATION_SOURCE_REVIEW archives remain in the separate diagnostic DXF. Native entities, useful SOLID arrowheads and dimension blocks are retained exactly in exported DXF tags. Residual HATCH is unrecognised ink, not recognised engineering hatching.

Qualification on 2026-12-07 used 14 retained C12 sources / 15 pages: 91,157 residual SOLID became 27,956 HATCH, all layer cell masks exact after DXF readback, native tags/blocks unchanged, audit errors/fixes zero. Native NanoCAD 26 checked all 27,956 areas and 45 single-object selections. D02/D03/D09 were saved and reopened with exact masks, zero audit errors/fixes and native PDF inspection. The retained editor service decoder described all15 pages; the largest1116-vertex HATCH passed move/save/reopen/inverse-restore without changing other entities. Three tests include all512 small masks and a570MP sparse hollow canvas.

Prior contour versions failed the native D03 area check and are not this implementation. Qualification artifacts, exact source snapshot, SHA protocol, native receipts and limitations are retained in the development repository at `artifacts/stage4-compact-residual-v3`; detailed report: `docs/stage4-2-4-compact-residual-2026-12-07.md` there.

This changes representation of already-issued bounded working pixels. It does not repair input reduction, recover grayscale, improve OCR/type/role recognition, or establish physical dimensions. Web delivery still requires an explicitly pinned additional profile, runtime inventories/seals, fresh worker/download/editor verification and rollback checks. The immutable C12 ancestor and current default must remain available.
