# R89 attempt 1 record

STATUS: R89_PARTIAL. The first no-build A/B ran from 2026-12-20T09:50:32Z to 2026-12-20T09:51:01Z, 29 seconds, with all four runs at rc=0 and the phi4 shape control inside 152.4-157.8 ms. The alternative unprofiled arm moved logits. The profiler gate failed because the first preflight printed the resolved profiler path but not its MD5; the package grep also searched text without the binary flag and printed zero. The original session, results, logs, traces, and analyzer are preserved in this bank.

METHOD: unprofiled runs supply wall and identity grading; profiled runs supply direct kernel attribution. No wall subtraction is used for attention attribution. The first attempt is not used for a speed sentence.

SCRUB: SCRUB-PRE.md preserves pre-scrub digests. Content-only path and identifier scrub replaced host and user paths and renamed trace directories to gpu. Git authorship is unchanged. analyze-scrub.log records the post-scrub analyzer reproduction; analyze-format.log records the post-format reproduction.
