# R445 COPES-CHECK 4445 manifest

- Addendum: `evidence/p13-1218/r442-copes-check-4441/RULING-4495.md`, section `RULING-4497`; that bank's `MD5SUMS` is refreshed after the addendum.
- Current-build evidence: `R445-EVIDENCE.log` records the four graded arms, 44 repetitions, library digest, completion/validity fields, allocation-failure counts, and peak-memory pair. No new run was performed.
- Body write: `BODY-EDIT.json` records the exact old and new crash bullets, before/after byte counts, REST return code, verification result, and the externally merged PR state with unchanged head.
- Control: `scripts/proof_bank_digest_check.py` is the durable digest check; `PROOF-BANK-CONTROL.log` records its positive and stale-bank negative results.
- Count-only checks: `LEAK-COUNT.txt` records the repeated PR-head detector counts and line-wrap return code without restating the pattern set.
- Scope: one PR-body edit plus record-branch ruling and control files. No card artifact, build, new graded run, verdict, percentage, gate, anchor, or PR head move.
- Payload hashes: `MD5SUMS` covers the evidence, body metadata, leak count, and proof-control log; the root control script's digest is recorded in `CONTROL-SCRIPT-MD5.txt`.
