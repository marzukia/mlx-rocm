# R453a build attempt 1

STATUS: STOPPED_AT_FIRST_FAILED_GATE; NO_SCORE_GATE; NO_STAGE_2.

- Round clock started at `2026-12-25T07:00:50Z`. Build started at `07:00:52Z` and failed at `07:02:32Z`: 100 s build time, 102 s round time. The GPU lock was released after the attempt.
- `build_rc=1`; ROCm configuration, symbol, and dependency gates passed; import gate failed because the build did not produce a new wheel. The recorded wheel remained `7561f76800808802b65e8e639e4d7b42`.
- Compiler errors: `qmm.hip:4317:22` and `qmm.hip:4329:22`, `no template named 'qmm_wmma_dense_row_reuse_kernel' in namespace 'mlx::core::rocm'`.
- Provenance finding: `/var/tmp/r453-candidate` was based on merged main `5708a002`, but the copied qmm file came from the record branch's later history. The record branch's qmm contains row-reuse code absent from merged main. The failed attempt therefore did not test the intended main-plus-R453 source.
- The R453 diff remains applied in the record worktree. No retry was started without a new Cloudy order. Raw logs and stamps are under `buildlog/`.
