# R257a zero-card witness

Status: PASS. The probe dry-run path returned rc=0 for all three modes and produced no measured repetition wall.

- max-bytes-1: R115-KNOB-AT-LOAD name=MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES value=1 so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; DRY_RUN_OK.
- default: R115-KNOB-AT-LOAD name=MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES value=2147483648 so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; DRY_RUN_OK.
- baseline: R115-KNOB-AT-LOAD name=NONE value=ABSENT so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; DRY_RUN_OK.

Raw logs and payload files are preserved under witness/.
