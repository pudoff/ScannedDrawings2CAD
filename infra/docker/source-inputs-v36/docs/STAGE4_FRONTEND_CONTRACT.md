# Frontend producer contract component

This source candidate validates two inherited application JavaScript
postconditions explicitly before the unified UI transformation. Missing or
duplicated runtime-status declarations/context calls fail in normal mode and
with -O. Historical `web_tables_api_v3` and its numerical bindings remain
unchanged. Its table JavaScript producer is replaced in the current route;
its app producer still participates in HTTP and check_assets generation.

The new pure validator returns the same valid text. Windows and native Linux
component checks compared the installed baseline with the source candidate,
normal and -O, through actual ASGI HTTP routes and check_assets. Every generated
asset remained byte-identical to its platform's baseline. The application
JavaScript SHA is `199693898d3acd5189834b8f8806c2a18a0bb1ccc8f34d5243b09eefdee5bbaa`
in the checked Windows runs. Four missing/duplicate mutations were rejected
by the pure helper, preflight asset generator and actual HTTP route in both
modes. Wrong types were rejected and later valid output stayed unchanged.
The replaced legacy tables producer was instrumented to fail if called;
both current HTTP and check_assets routes successfully used the current asset.

Portable controls are in `tests/check_frontend_contract_v1.py`, accepting
`--source`, `--runtime` and `--controls`. Use the pinned runtime interpreter
with -I -S -B, and repeat with -O. SQL dependencies are in-memory test doubles;
no database, model, conversion or training runs. Native Linux used read-only
overlays of only the two candidate Python files, not a relabelled release.

This qualified source component proof is distinct from full installed-release
admission. The
Windows/Linux full source recipe and index must include the new helper and
changed UI adapter before delivery. Their numerical code sets exclude these
files, so numerical profiles and original C12 must retain their exact bytes.
Verify the changed-index scope and actual imports/HTTP paths; preserve existing
installations and data. Do not repeat C12/model conversion for a UI-only source
change. The current installed IO release and its history remain available.
