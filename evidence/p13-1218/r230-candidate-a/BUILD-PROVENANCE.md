# R230 build provenance

STATUS=BUILD_RC_0; CONFIG_GATE=PASS; SYMBOL_GATE=PASS; IMPORT_GATE=PASS.
BUILD_SOURCE_HEAD=25fb6c5091e9fed0d2beae8a1b774bba15e55cca; GRADED_BASE=ff7bb2589018cc079e375d65d5d44e89dc19fffc; BUILD_START=2026-12-23T04:48:15Z; BUILD_DONE=2026-12-23T04:51:13Z; BUILD_ELAPSED_S=178; BUILD_CAP_S=240.
CANDIDATE_WHEEL_MD5=2c9dfd4e5611b5defd39e3d745d4c95d; CORE_MD5=446b2524e095173b0aa5e4412bebf499; CONTROL_WHEEL_MD5=637ff91e27b1ed966bec41335bd6e674; CONTROL_SOURCE_HEAD=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
BASE_CLAUSE=git diff ff7bb258..25fb6c50 -- mlx/ python/ names only mlx/backend/rocm/flash_attention_wmma.hip, 42 inserted and 27 deleted lines. The launch bound remains 256; the R228 launch-bound change is not carried.
PROBE_REPO_HEAD=17b7e4953e37187595d783d51704f4fb879998e1; the correction commit restores the R70 flag and NOT_RUN probe file item and its manifests without rebuilding the product wheel. The driver records source_head as the wheel build head and repo_head as the probe repository head.
RAW_EVIDENCE=build-evidence/build.log, build-evidence/build-driver-output.txt, build-evidence/r230-session.env, build-evidence/symbol-scan.txt; local paths are scrubbed to placeholders.
