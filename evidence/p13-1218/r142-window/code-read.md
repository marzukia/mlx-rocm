# R142 code read after the strict-sweep failure

STATUS: STRICT_SWEEP_FAIL; LATER_GATES=NOT_RUN; NO_FURTHER_BUILD.
SOURCE: `mlx/backend/rocm/flash_attention_wmma.hip` at head `43715b5d398c0ab8ce8a7e56c8889bd81ec47854`, lines 374-378, 416-421, and 458.
FINDING: `scale_reg` is assigned only under `if (lane == r_local)` inside the `r_local` loop. After that loop, only lane 15 owns the current scale for row 15. The rescale reads `scale_reg` for every lane below `WT`, so lanes 0-14 use stale or uninitialized ownership state. This is a concrete per-lane ownership suspect, not a proven cause.
PREDICTION: broadcast `scale_old` to every lane before the rescale with no other change. If this ownership defect is the remaining cause, all eight launched cases become bitwise equal to flag0. If the same eight flag1 digests persist, scale ownership is falsified and the next discriminating site is the P-to-bf16 conversion at line 458.
CONTROL: the R142 window-growth build retained batch=4 and measured 18,944 B dynamic smem, 3 blocks/CU, and 101 registers at D=128. Its eight launched flag1 digests are byte-identical to R138, so the window growth did not change the failed outputs.
