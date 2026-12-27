# R75 confirmation terminal

STATUS: NO_DEATH_IN_THIS_ARM. Session 2026-12-20T05:17:16Z to 05:17:21Z, rc=0, cap 120 s. The arm completed two mistral reps without an allocation failure, so there is no failure-time inventory to print.

DRY-RUN: active_bytes=4077395976, cache_bytes=7816, peak_bytes=4077395976, card_total_bytes=17095983104, packed_model_file_bytes=4077395968, allocation_classes_under_test=[117440512, 8830976].

PROCESS INVENTORY: malloc_failures=0, cache_reclaimed_bytes=1379722808, active_cache_peak=15412675584, dequant_cache_bytes_peak=8707375104. Rep 0 non_cache_active_bytes=4700349208 with arithmetic residual 2004951272; rep 1 non_cache_active_bytes=4834620256 with arithmetic residual 1870680224. Residuals are unattributed arithmetic, not mechanism claims.

PRE-REGISTERED READ: the full-width dequant cache is the largest recorded component at 8707375104 B, so the staging/packed route is the defect-fix candidate. This arm did not reproduce a death and does not claim one.

ZERO-CARD TABLES: zero-card-table.md lists 25 failing reps with NOT_RECORDED failure-time fields. peak-table.md lists 32 mistral/llama31 peak rows with byte components and unattributed residuals.

No PR, answer-key change, precision move, anchor change, or vLLM touch. R72 remains on hold.
