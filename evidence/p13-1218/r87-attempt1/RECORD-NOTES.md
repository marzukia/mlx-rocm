# R87 profiled FIX and REFERENCE attempt record

STATUS: R87_PROFILED_LEGS_COMPLETE after a zero-card analyzer timestamp correction. Both profiler gates pass. Read (iii) fires: reference attention is at most 10 ms per rep and attention is confirmed target one. Read (i) does not fire; the board is not settled. No build, PR change, decode, answer-key, precision, anchor, or vLLM change is claimed.

The first runner reached the outer timeout because its cleanup killed the timeout wrapper without terminating the reference server. The server was terminated manually, and the same attempt was analyzed without another card run. session.env records runner_timeout=1 and the actual elapsed time. The original runner and corrected launcher snapshots are preserved.

The first analyzer used epoch client timestamps against monotonic profiler timestamps, producing reference coverage zero. The corrected analyzer converts epoch values to the monotonic basis and preserves the original analyze-manual.log, analyze-corrected.log, and analyze-final.log. The final results and terminal use median per-rep kernel durations and launch counts. No percentage or wall sentence is published.

FILE-COUNT.txt records the final tracked file count. MANIFEST.md and EVIDENCE-MANIFEST.md carry post-scrub digests; SCRUB-PRE.md preserves pre-scrub digests.
