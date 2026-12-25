# R441 dependency-state manifest

- Snapshot: `SNAPSHOT.log`, timestamp `2026-12-25T04:03:17Z`, label `SNAPSHOT`.
- Scope: read-only inspection on the card box; no card artifact, build, graded run, or interpretation.
- Graded provenance: `DRY-LOG-EXCERPT.log` quotes the R431, R433, R434, and R435 `DRY.log` headers and one command per run. All four logs name `<HOME>/.venvs/mlx-rocm-p13/bin/python`; their `generate_md5` is `4ad7ae0aa223e98f799cccc0f0149a0f`.
- Card state: `/var/tmp/r309-python` exists. The snapshot records both that dependency tree and the venv site-packages tree because their `generate.py` digests differ.
- Raw output: paths and the card hostname were scrubbed to `<HOME>` and `<CARD_BOX>`; no source file was edited.
- Files: `SNAPSHOT.log` and `DRY-LOG-EXCERPT.log`; `MD5SUMS` covers both payload files.
