# R40f comparability note

- R40e seven-face battery: MLX_ROCM_R159=1; MLX_ROCM_QMM_PATH_TRACE=1; DEFAULT_ROUTE was not printed by the driver.
- R40e clean-cache and identity arms: MLX_ROCM_R159=1; MLX_ROCM_QMM_PATH_TRACE=1; DEFAULT_ROUTE was not printed by the driver.
- R40e phi4 paired arms: MLX_ROCM_R159 was absent; MLX_ROCM_QMM_PATH_TRACE was absent; FA_PROFILE was absent.
- R40f stage 1 default-route plus trace-on arms (not factory default): MLX_ROCM_R159 was absent; MLX_ROCM_QMM_PATH_TRACE=1; DEFAULT_ROUTE=yes.
- R40f stage 2 PR-wheel and R159-wheel arms: MLX_ROCM_R159=1; MLX_ROCM_QMM_PATH_TRACE=1; DEFAULT_ROUTE=no.
- TRACE_FLAG_IN_R40E: yes for the R40e battery, clean-cache, and identity arms; no for the R40e phi4 paired arms. Evidence is scripts/r40e_driver.sh in the R40e bank.
- SESSION_LABELS: R40e flag-on battery=149.4292 ms reference; R40f stage 2 PR rerun=154.495634 ms; R40f stage 1 default-route plus trace-on=152.852202 ms. These are per-session values and are not averaged.
- SHIPPING_STATE: STRUCK. Stage 1 is DEFAULT-ROUTE PLUS TRACE-ON, not factory default, because the trace flag is present and has per-call host cost.
- COMPARABILITY: R40f stage 1 and R40e battery share the trace flag but not the route variable. R40f stage 2 and R40e battery share both flags. R40f stage 2 and R40e phi4 paired arms differ in the trace flag.
- TRACE_COST: yes, from the code. The traced branches call std::getenv and std::fprintf(stderr, ...) on each reached call, so the trace has per-call host formatting and print cost. PR references: mlx/backend/rocm/quantized/qmm.hip:4014-4020 and :4198-4200. R159 references: the same file at :4014-4020 and :4205-4210.
