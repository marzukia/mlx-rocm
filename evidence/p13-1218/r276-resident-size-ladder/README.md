# R276 resident-size ladder bank

Attempt 1 is preserved under `attempt1/`. The run used the frozen driver-A path and shipping wheel `2c9dfd4e5611b5defd39e3d745d4c95d`, with four resident rungs and two fresh measured processes per rung. The 150 MB, 1 GB, and active-small rungs completed. Both 4 GB processes stopped at the first repetition with HBM allocation failures; no graded arm was retried to improve the number.

The original finalizer output is retained under `attempt1/finalizer-attempt1/`. A finalizer-only correction normalized `phase=` holder labels and was re-run against the preserved raw attempt. The corrected bank reports clear holder lists and an empty post-teardown holder list; the overall status remains `INSTRUMENT_FINDING` because the 4 GB arms are incomplete.
