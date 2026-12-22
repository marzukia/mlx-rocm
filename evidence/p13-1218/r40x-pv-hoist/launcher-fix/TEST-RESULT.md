# R40x INERT_FLAG launcher fix

STATUS=PASS
BOARD_WHEEL_READS_FLAG=False
BOARD_ACTUAL_MLX_ROCM_VARS={}
BOARD_ASSERTION=INERT_FLAG
TEST=INERT_LAUNCHER_TEST_PASS
GPU_RERUN=NONE
The board launcher now exports `MLX_ROCM_PV_HOIST` only when the wheel binary contains the flag. An unread flag is not exported; the capability-derived `INERT_FLAG` label remains intact.
