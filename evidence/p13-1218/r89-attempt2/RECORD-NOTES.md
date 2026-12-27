# R89 attempt 2 record

STATUS: R89_DIGEST_MOVED. The corrected no-build A/B ran from 2026-12-20T09:52:01Z to 2026-12-20T09:52:29Z, 28 seconds. The preflight stamped profiler MD5 132cb6a860aa84f0457251da97f6aa73 and binary-aware installed-package grep count 1. All four runs returned rc=0. The phi4 shape control passed, and both profiled profiler gates passed with coverage inside 85-100 percent.

The alternative unprofiled arm moved logits. The first status pass called the attempt R89_PARTIAL because it treated that identity mismatch as a generic error. The status logic was corrected without changing any measurement: a lone logits mismatch now produces R89_DIGEST_MOVED. The original pre-status-fix analyzer, results, and terminal are preserved beside the corrected files. The alternative arm is slower, no speed sentence is published, and the build question remains OPEN.

METHOD: unprofiled runs supply wall and identity grading; profiled runs supply direct kernel attribution. R90 remains contingent and is not ordered. No build, PR change, decode, answer-key change, precision move, anchor change, or vLLM touch is claimed.

SCRUB: SCRUB-PRE.md preserves pre-scrub digests. Content-only path and identifier scrub replaced host and user paths and renamed trace directories to gpu. Git authorship is unchanged. analyze-scrub.log records the post-scrub analyzer reproduction; analyze-format.log records the post-format reproduction.
