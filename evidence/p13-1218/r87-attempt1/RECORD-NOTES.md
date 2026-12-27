# R87 profiled FIX and REFERENCE attempt record

STATUS: R87_PROFILED_LEGS_COMPLETE after a zero-card analyzer timestamp correction. Both profiler gates pass. Read (iii) fires: reference attention is at most 10 ms per rep and attention is confirmed target one. Read (i) does not fire; the board is not settled. No build, PR change, decode, answer-key, precision, anchor, or vLLM change is claimed.

The first runner reached the outer timeout because its cleanup killed the timeout wrapper without terminating the reference server. The server was terminated manually, and the same attempt was analyzed without another card run. session.env records runner_timeout=1 and the actual elapsed time. The original runner and corrected launcher snapshots are preserved.

The first analyzer used epoch client timestamps against monotonic profiler timestamps, producing reference coverage zero. The corrected analyzer converts epoch values to the monotonic basis and preserves the original analyze-manual.log, analyze-corrected.log, and analyze-final.log. The final results and terminal use median per-rep kernel durations and launch counts. No percentage or wall sentence is published.

FILE-COUNT.txt records the final tracked file count. MANIFEST.md and EVIDENCE-MANIFEST.md carry post-scrub digests; SCRUB-PRE.md preserves pre-scrub digests.

Cloudy's 2026-12-20 R87 ruling accepted the REFERENCE leg, voided the FIX table on normalisation, and ordered a file-only correction. r87_correct.py preserves the original artifacts as results-original.json and terminal-original.md, writes kernel-table.json with all 53 exact kernel names, and writes the corrected results.json and terminal.md. The correction uses 12 FIX prefill passes and 10 REFERENCE passes, keeps Cloudy's figures beside the old table and the tracked CSV re-read, and records read (iii) as FIRED with attention target one. The 32.27 ms prize is a ceiling against Cloudy's stated 21.95 ms requirement, not a wall-saving promise.

Machine time is preserved in kernel-table.json and terminal.md: session START=2026-12-20T09:23:00Z, DONE=2026-12-20T09:28:04Z, total=304 s, cap=180 s, runner_timeout=1. The four per-leg record windows are listed there. FIX profiled and REFERENCE profiled are the inflated profiled legs; their walls are not graded walls.
