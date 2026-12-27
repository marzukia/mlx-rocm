# R449 pre-flight DRY smoke

- Start: `2026-12-25T05:01:54Z`.
- Done: `2026-12-25T05:03:18Z`.
- Elapsed: 84 s; this stopped smoke counts as machine time spent.
- Resolved command and all three `PYTHONPATH` existence checks are in `resolved-command.txt`; every entry exists.
- Loaded library: `/var/tmp/r446-main/python/mlx/lib/libmlx.so`, MD5 `7561f76800808802b65e8e639e4d7b42`.
- Dry probe MD5: `3402730291c7d2233cb266a74b4b503c`; dry driver MD5: `56b4e192a3aa83166cd248312d27cc7d`.
- Capture lines: 1, matching the DRY record. Actual captured-node records: 0 under the stricter grep; `analysis.txt` preserves both counts.
- Smoke result: rc=134 after `hipHostMalloc` reported `operation not permitted when stream is capturing`.
- Scope: no graded face ran in this DRY and no attempt 4 was started.
- Process note: this DRY ran after attempt 3 because the amendment arrived after that attempt had finished; it is not backdated as a pre-attempt-3 gate.
- Evidence: `smoke.log`, `capture-lines.txt`, `analysis.txt`, `resolved-command.txt`, and the dot trace are preserved in this directory.
