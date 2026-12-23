# R223 build provenance

STATUS=BUILD_PASS; INITIAL_CONFIG_PROBE=FAIL_PROBE_DEFECT; CONFIG_EVIDENCE=PASS; IMPORT_GATE=PASS.
SOURCE_HEAD=9bcd79309c8541fdd4470a69b4ad29e56f9c9ad7; GRADED_BASE=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
PRODUCT_DIFF=only the four staging-fold files listed in BASE-CLAUSE.txt; no record-lineage files are in the product diff.
BUILD_START=2026-12-23T03:35:22Z; BUILD_DONE=2026-12-23T03:38:19Z; ELAPSED_S=177; BUILD_RC=0.
WHEEL_MD5=ed48865eed411d0577653b0c938ad3f1; CORE_MD5=446b2524e095173b0aa5e4412bebf499.
CONFIG_PROBE_NOTE=The first session recorded config_gate=FAIL because the probe searched lowercase rocwmma. The build log contains ROCm WMMA support: ON and the CMake cache contains rocwmma_DIR=/opt/rocm/lib/cmake/rocwmma. No second build was run.
SYMBOL_SCAN=see symbol-scan.txt for the undefined-symbol output from libmlx and the core extension. IMPORT_GATE=PASS.
RAW_EVIDENCE=build.log, symbol-scan.txt, r223-session.env; local paths are scrubbed to <HOME> and <MODEL>.
