# C18 path gate

- The dequant-disabled arm did not reach fused WMMA at either ordered shape. At 420 its measured path_counts are qmm:QMV=1277. At 978 they are qmm:PREFILL-SELECT=125 and qmm:QMV=1277.
- qmm.hip:3851-3852 returns false for Mrun == 419. The 978 nearest-M map selects DEQUANT before the dequant-disabled fallback. The source contains no implemented MLX_ROCM_QMM_PREFILL_PATH override; the only occurrence is a comment at qmm.hip:3842.
- The old-engine 420 arm does contain qmm:WMMA=125 and is labelled OLD_ENGINE_FUSED_WMMA. The old-engine 978 arm is bit-identical to corrected pipe and is labelled OLD_ENGINE_PIPE_IDENTICAL_TO_CORRECTED.
- Therefore the dequant-disabled arrays are not silently relabelled as true WMMA. No pre-registered branch is selected without Cloudy's path-gate ruling.
