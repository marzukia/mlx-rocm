# R144 code read after the strict-sweep failure

STATUS: SCALE_OWNERSHIP_FALSIFIED; STRICT_SWEEP_FAIL; FLAG_OFF_INVARIANT_PASS; ROW_PROFILE=NOT_RUN; WALLS=NOT_RUN; NO_FURTHER_BUILD.
SOURCE: `mlx/backend/rocm/flash_attention_wmma.hip` at head `89b39a4b1fb1fa91523c153d5bbca00fe922ff36`, lines 449-462.
FINDING: the online-softmax probabilities remain float32 in `S_global`; the P-to-`T` conversion at line 462 rounds them to bf16 or fp16 before the WMMA P@V path. This is the next named site, not a proven cause.
PREDICTION: use a float32 P staging path for P@V with no other change. If P rounding is the remaining cause, all eight launched cases become bitwise equal to flag0. If the same eight flag1 digests persist, P rounding is falsified and no third patch is started until a new named site with a prediction lands.
CONTROL: R144 passed the R124 flag-off invariant 11/11. Its eight launched flag1 digests are byte-identical to R142, so the scale broadcast did not change the failed outputs. The per-row array increased measured D=128 registers from 101 to 117 while blocks/CU stayed at 3; no wall sessions were run.
