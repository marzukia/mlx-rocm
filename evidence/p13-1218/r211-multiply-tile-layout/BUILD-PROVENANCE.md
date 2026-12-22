# R211 build provenance

SOURCE_HEAD=365d619a43232a0c2a8a7cce4b16f5a42967ab61; PRODUCT_DELTA=MLX_ROCM_MULTIPLY_TILE_LAYOUT=1 selects a 16-row, one-wave WMMA multiply layout without split or combine; CODE_INSERTIONS=31; CODE_DELETIONS=4.
COMPILE_ONLY_PROBE=start_iso=2026-12-22T23:05:38Z; done_iso=2026-12-22T23:06:32Z; elapsed_s=54; rc=0; form=COMPILE_ONLY_NO_INSTALL_NO_WHEEL; raw=provenance/r211-probe.log and provenance/r211-probe-session.env.
FULL_BUILD=start_iso=2026-12-22T23:06:43.230001645Z; done_iso=2026-12-22T23:09:37.000000000Z; elapsed_s=173.770; elapsed_basis=log_birth_to_libmlx_mtime; rc=0; rc_basis=durable_copy_branch_and_complete_install_log; raw=provenance/r211-full-build.log and provenance/r211-full-build-session.env.
POST_BUILD_RECORD=the first shell command hit an awk quoting error after the build and durable copy; no second build was started; the recovered session file records this explicitly.
WHEEL_MD5=71df8114c1af4156d33a484fdc84d2e6; DURABLE_COPY_MD5=71df8114c1af4156d33a484fdc84d2e6; DURABLE_COPY=<HOME>/mlx-rocm/evidence/r211-1218/libmlx.so; raw=provenance/r211-wheel.env.
BUILD_COMMAND=setup.py build_ext --inplace --build-temp /var/tmp/r211-full-build-365d619a with CMAKE_ARGS=-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma and TMPDIR=/var/tmp/r211-full-tmp.
SCOPE=one full build; no PR move; no merge; no anchor change; no board relabel; decode=FROZEN; vLLM=UNTOUCHED.
