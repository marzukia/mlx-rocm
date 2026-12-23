# R228 build provenance

STATUS=BUILD_RC_0; CONFIG_GATE=PASS; SYMBOL_GATE=PASS; IMPORT_GATE=PASS.
SOURCE_HEAD=37e2076cb0947f9a67c52fdf196bcda62aea7f23; GRADED_BASE=ff7bb2589018cc079e375d65d5d44e89dc19fffc; BUILD_START=2026-12-23T04:26:48Z; BUILD_DONE=2026-12-23T04:29:47Z; BUILD_ELAPSED_S=179; BUILD_CAP_S=240.
WHEEL_MD5=82d33f114b1b6928af8b227ecdf72675; CORE_MD5=446b2524e095173b0aa5e4412bebf499.
BASE_CLAUSE=git diff ff7bb258..37e2076c -- mlx/ python/ names only mlx/backend/rocm/flash_attention_wmma.hip, two inserted and two deleted lines: the launch bound and its diagnostic print. Tile shape, local share, and predicates are unchanged.
CONTROL_WHEEL_MD5=637ff91e27b1ed966bec41335bd6e674; CONTROL_SOURCE_HEAD=ff7bb2589018cc079e375d65d5d44e89dc19fffc; control package and source were verified before the runs.
RAW_EVIDENCE=build/build.log, build/build-output.txt, build/r228-session.env, build/symbol-scan.txt; local paths are scrubbed to <HOME> and lane placeholders.
