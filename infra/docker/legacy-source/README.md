# Frozen Web V32 source files

These two files are copied byte-for-byte from commit
`9101a94576e3b2dc3a5efe0960418f1fab7b6067`, which produced the current
`runtime/compact/index.json`. Their SHA-256 values match that release index.
Later V36 changes in the main source tree changed these shared modules.

`infra/scripts/build/prepare_runtime.py` uses a snapshot only when the main source file
does not match the selected V32 index, and still requires the exact indexed
SHA-256. A changed snapshot is rejected. The generated Linux index records
which snapshots were used. No integrity check is skipped or re-pinned.

This keeps the temporary V32 source build independent of locally saved Docker
images, Windows runtime archives and Git history on the customer's machine.
All three OCR models are already tracked in Git. Python dependencies and Linux
system packages are downloaded during the Docker build.
