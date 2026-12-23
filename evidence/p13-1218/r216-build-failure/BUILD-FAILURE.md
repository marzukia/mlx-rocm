# R216 CPU-backend build failure

STATUS=BUILD_GATE_FAIL; SOURCE_HEAD=1037c6c69aa538fbcaba01d0a0957637db5e1456; FULL_BUILDS_STARTED=1; RUNS=0; SECOND_BUILD=NOT_STARTED; DECODE=FROZEN; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.
PRODUCT_DELTA=versus graded base ff7bb2589018cc079e375d65d5d44e89dc19fffc, only mlx/backend/rocm/flash_attention_wmma.hip changed: 220 insertions and 1 deletion; attention file 924 lines versus 705. The exact pre-build line is preserved in provenance/r216-product-delta.txt.
PROBES=attempt 1 failed rc=1 in 2 s with missing __device__ qualifiers; attempt 2 failed rc=1 in 6 s with /tmp disk quota; attempt 3 passed rc=0 in 8 s with TMPDIR=<HOME>/tmp-r29. Raw logs and session records are preserved for all three attempts.
FULL_BUILD=start_iso=2026-12-23T01:21:11Z; done_iso=2026-12-23T01:22:33Z; elapsed_s=82; build_rc=0; wheel_md5=8ac550760c767ed507ef1be42ae98c96; durable_md5=8ac550760c767ed507ef1be42ae98c96. The matching MD5 does not make the artifact valid.
ARTIFACT_GATE=FAIL; MLX_BUILD_ROCM=OFF; the build compiled the CPU backend. Stub generation reported ImportError: /var/tmp/r216-lane/python/src/../mlx/core.cpython-314-x86_64-linux-gnu.so: undefined symbol: _ZN3mlx4core25decode_arena_freeze_floorEv. No arm was launched.
ROOT_CAUSE=the build script omitted the ROCm CMake arguments used by the proven R214 build: MLX_BUILD_ROCM=ON, CMAKE_HIP_ARCHITECTURES=gfx1201, CMAKE_PREFIX_PATH=/opt/rocm, and rocwmma_DIR=/opt/rocm/lib/cmake/rocwmma.
NEXT=Cloudy corrective ROCm build order required. No second build or run was started silently.
