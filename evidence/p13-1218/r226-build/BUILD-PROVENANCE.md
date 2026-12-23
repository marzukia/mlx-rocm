# R226 build provenance

STATUS=BUILD_RC_0; INITIAL_CONFIG_PROBE=FAIL_PROBE_DEFECT; CONFIG_EVIDENCE=PASS; SYMBOL_GATE=PASS; IMPORT_GATE=PASS.
SOURCE_HEAD=2f2c54d39ae192bbc8ff24b4ff139d7c4735b7cc; GRADED_BASE=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
PRODUCT_DIFF=only the four staging-fold files under mlx/; the R226 amendments remove the scalar broadcast branch and restore explicit ownership/layout guards in indexing.hip and gpu/primitives.cpp.
BUILD_START=2026-12-23T04:04:30Z; BUILD_DONE=2026-12-23T04:07:29Z; BUILD_ELAPSED_S=179; BUILD_CAP_S=240; BUILD_RC=0.
WHEEL_MD5=3b0ffd5facc3c8dd12d51cdd3dae4aa6; CORE_MD5=446b2524e095173b0aa5e4412bebf499.
CONFIG_PROBE_NOTE=The initial probe searched for lowercase rocwmma only in the log. The log contains ROCm backend using HIP architectures gfx1201, and the CMake cache contains MLX_BUILD_ROCM=ON and rocwmma_DIR=/opt/rocm/lib/cmake/rocwmma. config-probe-correction.txt preserves that evidence; no second build was run.
SYMBOL_SCAN=see symbol-scan.txt; the import gate passed. RAW_EVIDENCE=build.log, build-output.txt, r226-session.env, symbol-scan.txt, config-probe-correction.txt; local paths are scrubbed to <HOME>, <MODEL>, and lane placeholders.
