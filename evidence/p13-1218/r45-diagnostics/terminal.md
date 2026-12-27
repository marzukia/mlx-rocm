# R45 diagnostics terminal

- Production selector read: <AGENT_HOME>/projects/mlx-rocm-dev/evidence/p13-1218/r45-diagnostics/production-selector-read.md.
- M-419 algorithm read and prediction: <AGENT_HOME>/projects/mlx-rocm-dev/evidence/p13-1218/r45-diagnostics/m419-algorithm-read.md.
- Production 978 cold and warm records both use pipe. Cold is pin_first plus pipe; warm is pipe. Prediction: the graded 978 board face equals BF16 pipe, not true-quantized arithmetic.
- QMV screen: C18_QMV_SCREEN_DIGEST_ONLY_NEVER_GRADED; 10 reps, rc=0, median 1878.2355315 ms per 8 tokens. Speed is SCREEN_ONLY_NEVER_GRADED. QMV is the most accurate 419 path measured but is slow in this screen.
- M-419 prediction: 419 can ride the same dequant/pipe family as mapped lengths when given the same mapped algorithm-selection policy and algorithm bucket.
- Operator card prepared: <AGENT_HOME>/projects/mlx-rocm-dev/evidence/p13-1218/r45-diagnostics/op-card.md. No engine route change or merge was made.
