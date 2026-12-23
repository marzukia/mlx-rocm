# R263v2 release-toggle evidence bank

- Purpose: preserve the four stopped v2 attempt directories ordered by RULING-4389, with the screening analysis kept separate from any v3 verdict.
- Source artifacts: `/var/tmp/r263v2-runs-20261223-s1`, `/var/tmp/r263v2-runs-20261223-s1-attempt2`, `/var/tmp/r263v2-runs-20261223-s2-attempt2`, and `/var/tmp/r263v2-runs-20261223-s2-attempt3` on the measurement box. Raw originals remain there.
- Contents: result JSON, logs, session logs, run plans, dry-run records, available analysis files, and per-process payload files. `ATTEMPT-LEDGER.json` and `SCREENING.md` are the reconciliation surfaces.
- Scrub: content-only home-path neutralization to `<HOME>`; git authorship is untouched. `scrub-manifest.json` records original MD5, banked MD5, and replacement count for every copied artifact.
- Probe witnesses: `EXECUTED-MD5.txt` extracts the probe MD5 from each executed log line; `probe-record-md5s` preserves the lane's recorded MD5 table.
- Gate outcome: SCREENING ONLY. V1 and V2 fail; no cause is named. The available contrast is not a pooled or process-level v3 result.
- Next ordered work: one clean v3 round with one probe build, an in-region counter, an outside-region memory read, and a dry run first. No resume without Cloudy's order.
- Scans: `path-scan.json` and `line-wrap.json` report zero hits. `FILE-COUNT.txt` and `MD5SUMS` provide count and digest coverage; `MD5SUMS` excludes itself.
