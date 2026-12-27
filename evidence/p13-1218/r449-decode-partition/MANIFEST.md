# R449 decode-partition bank

- Scope: timing-only, environment-gated decode-partition instrument on the current library; no product-source edit, no vLLM touch, no anchor or gate change.
- Source: merged main `5708a0027ab31b2afe987d608d0153f8447451f5`; required library MD5 `7561f76800808802b65e8e639e4d7b42`.
- Instrument: `scripts/r449_decode_probe.py`, MD5 `c48a40544d670424da01c5332619b56f`; driver `scripts/r449_run.sh`, final staged MD5 `1f9da028334c3560e294dc8dacf6e829`.
- Attempts: `attempts/1-pythonpath` stopped after 3 s; `attempts/2-capture-absent` stopped after 5 s; `attempts/3-gate-failure` stopped after 33 s. Total card time across the three stopped attempts is 41 s. The later DRY smoke stopped after 84 s, bringing total recorded card time to 125 s.
- Attempt 3 outcome: five Phi4 repetitions completed; Mistral rep00 failed op coverage, and the derived Phi4 battery-reproduction gate also failed. The two-face partition is incomplete and no fourth attempt was started.
- Pre-flight deviation: the reviewer amendment arrived at `2026-12-25T04:59:54Z`, after attempt 3 had finished at `2026-12-25T04:59:52Z`. The required pre-flight DRY therefore could not have preceded that attempt's graded faces; this is recorded rather than backdated. The later DRY is under `preflight/`; it resolved the correct library but aborted with `capture_lines=1`, zero actual captured-node records, and rc=134.
- Raw originals: preserved on Neon under `/var/tmp/r449-output-attempt1`, `/var/tmp/r449-output-attempt2`, and `/var/tmp/r449-output`. Tracked copies are content-scrubbed; numeric results and digests are unchanged.
- Verification: `MD5SUMS` returned 78 OK and 0 FAILED after the ruling corrections; nine JSON files parsed; seven per-run digests validated after the scrub regime; line-wrap returned 0; identifier hits were zero.
- Hashes: `MD5SUMS` covers every payload file except this manifest and `MD5SUMS` itself.
