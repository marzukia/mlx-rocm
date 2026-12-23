# R217 build provenance

STATUS=BANKED_BEFORE_RUNS; RUNS=0; SOURCE_HEAD=a470bfae9d747b15f415fa924d25a000145c0111; BUILD_RC=0; CONFIG_GATE=PASS; DECODE=FROZEN; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.
PRODUCT_DELTA=versus graded base ff7bb2589018cc079e375d65d5d44e89dc19fffc, only mlx/backend/rocm/flash_attention_wmma.hip changed: 289 insertions and 5 deletions; attention file 989 lines versus 705. The pre-build line is preserved in provenance/r217-product-delta.txt.
CONFIGURATION_PROOF=backend=ROCm; amdgpu_architecture=gfx1201; prefix_path=/opt/rocm; wmma_dependency_path=/opt/rocm/lib/cmake/rocwmma; MLX_BUILD_ROCM=ON; ROCm WMMA support=ON; rocwmma_DIR=/opt/rocm/lib/cmake/rocwmma. The build script checked the log and cache and returned config_gate=PASS.
FULL_BUILD=start_iso=2026-12-23T01:52:34Z; done_iso=2026-12-23T01:55:32Z; elapsed_s=178; build_rc=0; wheel_md5=6745bf2ec487bb0b5974ef5f97c49e7e; durable_md5=6745bf2ec487bb0b5974ef5f97c49e7e; durable_path=<HOME>/mlx-rocm/evidence/r217-1218/libmlx.so.
COMPILE_PROBE=start_iso=2026-12-23T01:52:10Z; done_iso=2026-12-23T01:52:18Z; elapsed_s=8; rc=0; object_exists=yes; object_md5=eb5c0685bc1d3c9aa960c92208b6c206; object_bytes=779112. Raw log and session record are preserved.
DRIVER=scripts/r217-driver.py uses the runtime R217_WHEEL_MD5 and R217_SOURCE_HEAD, parses calibration and grid fields, converts device counter units with the printed tick size, and applies the 1.0 ms inflation ceiling and union-based reads. The separate no-op floor arm runs before the three model runs.
NEXT=floor arm, flag-off control, instrument-on candidate, second instrument-on pass; hard card stop=120 s; first failed gate stops with actual elapsed.
