# R166 provenance
PRODUCT_BRANCH: candidate/r166-host-allocation at d0535f545fc6d311cd8778e28666f9fc1322a501; parent=573233c96e954578636116f867351707b407f989; product.diff is the one-line change at restored line 697.
CANDIDATE_WHEEL: library MD5=c2fca377f178d8e453b35ba7d07487ff; built in attempt 1 with build rc=0 and reused in attempt 2.
PR_WHEEL: source head=ff7bb2589018cc079e375d65d5d44e89dc19fffc; library MD5=637ff91e27b1ed966bec41335bd6e674; unchanged.
ATTEMPT1: raw session preserved under attempt1/; build succeeded, then BrokenPipeError stopped the launcher before any arm; session rc=1, failed=1, ran_count=0, not_run_count=6.
ATTEMPT2: raw session preserved under attempt2/; build_reused=true; six arms completed in 42 s with rc=0, failed=0, cap_stopped=0; original build log is retained in attempt2/logs/build.log.
ANALYSIS: scripts/r166_analyze.py recomputes output pins, contract lines, evictions, rep counts, pooled medians, three-sigma bands, reads (a)-(c), and anchor-normalized context from the raw attempt-2 JSON and logs.
RAW_COPY: attempt1/ and attempt2/ are copies of /tmp/r166-raw/attempt1 and /tmp/r166-raw/attempt2; content-only scrub does not alter the original raw copies.
SCRUB: content-only path and identifier neutralization; git authorship untouched; product branch and raw source commits remain unchanged.
SCOPE: decode=FROZEN; build=ONE_BUILD_REUSED; label=CANDIDATE_DENOMINATOR_NOT_YET_GRADED; PR=NONE; merge=NONE; vLLM=UNTOUCHED; anchor=NONE.
