# T34XX DECODE-GAP L3c (helium): d89-EQUIVALENT REBUILD LEG (A2-named state) - LEG-0: STATE RECOVERY + FIX DROP-IN + BUILD #1 STARTED

2026-11-30 ~06:35Z. Inline leg (op order 11-30: 'FOR MLX-ROCM WORK INLINE. DO NOT DELEGATE UNLESS TOLD'; CLOUDY 06:1xZ override of the WAVE-22 sequencing: the wave is the review control, not a gate). Continuation of the L3b terminal (2d0a8de) what-is-owed path 1: the d89-equivalent rebuild carrying the A2-named state, so G1 can pass, then the G3 + INSTR faces on the stream arm. Box helium, GPU[0] lane, gpu.lock.0 taken 06:14:54Z (the per-card binding; legacy lock left at the 04:52:56Z L3b release state).

## 1. The A2-named state (verified, not assumed)

The L3b forensics named the rebuild class: kqfg A/B definition kquant_file_gemm.hip := ed585d1d + W3.1.1 mmq.hip := 3883b4f5 + the 11-21 toolchain state. Verified on the box:

- ed585d1d = the git blob of vendor/.../quantized/kquant_file_gemm.hip, COMMITTED at the lane-tree HEAD 9a25a92 (T3388 xquant butterfly fix) - the A2-named kqfg state is the committed lane state, re-verified by hash in the build tree.
- 3883b4f5 = the MD5 prefix of the W3.1.1 mmq.hip file state (the w311b pre-manifest + w311e build-manifest both record `3883b4f5d386fc4c3a047756bc4e8a8b  ./vendor/.../mmq/mmq.hip`); it is the SURVIVING WORKING-TREE state of the lane tree (uncommitted, 13+ days stable - the w311 rebuild waves of 11-27 ran from it).
- The lane tree (mlx-rocm-dev) working state = the d89-lineage base: the d89 lib itself was identified on the box at stepA-forensics-tmp/libmlx.so md5 d89fe540 (the record path, untouched by this leg); the stepA/w311/A2 forensics all ran from the lane-tree lineage, never from the 2add222 clean-git base (l3-tree) that carried the [t4r] prewarm tree-state delta the L3b fault is artifact-anchored to.

## 2. The build tree (fresh, dedicated)

- /home/andryo/l3c-tree = rsync copy of the lane-tree working state (source + .git + lane-local files; excluded: gs/ 7.8G scratch, build/ 4.8G artifacts, venv72, stamp/stage/wheel artifact dirs, host-build, py314host, kgtest). 290M.
- The streaming fix drop-in (from the L3b banked commit aab450b on l3-tree): qmm.hip hunk applied CLEAN (git apply --check OK) + the new qmv_rows_msg_kernel.hip (502 lines; the stat bar read 175 = the scale, the file is 502 lines). The rows_msg region delta vs the 2add222 pre-fix base = 74 lines = the T3388 M=4 dp4a-class port block (opt-in MLX_ROCM_M4DP4A, DEFAULT OFF - the default dispatch is byte-identical when unset); the fix hunk contexts are untouched by it.
- Committed in-tree: 7232c5f 't34XX-L3c: A2-named-state base + streaming fix drop-in' (franky). Anchors re-verified post-commit: kqfg ed585d1d, mmq 3883b4f5, use_stream x3 + LAUNCH_QMV_ROWS_MSG_S x5 in qmm.hip.

## 3. The build env (container + gap 9)

- Container mlx72l3c: image l3c-env:0616z = docker commit of mlx72l3 (the t3674 build container = the proven mlx72 env with the 8 root-caused L3b ledger gaps closed: cmake 3.28.3, BLAS dev set, git, the 8 ROCm apt packages, mlx.pc.in, the flag name, the /tmp/hipblas-shim + CCCL tree byte-identical mirrors, the lapack headers). l3c-tree mounted at /work; results dir bind-mounted at /results.
- GAP 9 (NEW on this leg, env-class): rocrand. The lane-tree vendor CMakeLists.txt (tracked-modified = the lane deviation; the w311b backup is literally named rocm-CMakeLists...deviance.bak) reaches find_package(hiprand) -> find_dependency(rocrand); the t3674 l3-tree build used the untracked .upstream CMakeLists copy and never hit the dependency. Closed: apt rocrand + rocrand-dev 4.2.0.70200-43~24.04 (the ROCm 7.2 series, matching the set). The three containers (mlx72 proven / mlx72l3 / mlx72l3c) all carried an IDENTICAL /opt/rocm/lib/cmake set without rocrand - recorded.
- The bld0 invocation verbatim (L3b card): cmake -S vendor/mlx-rocm-upstream -B build/a0ctl -DCMAKE_PREFIX_PATH=/opt/rocm -DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DBLA_VENDOR=OpenBLAS -DBUILD_SHARED_LIBS=ON -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_PYTHON_BINDINGS=OFF && make -C build/a0ctl mlx -j12.

## 4. Status at leg-0 commit

- BUILD #1 running since ~06:35Z (16% at +30s, 60 compiler processes, 12 jobs). L3b reference: build #10 took 14m39s from a cold build dir.
- Next (per the CLOUDY order): G1 canary on the rebuilt wheel - template wheel stepA-forensics-tmp/wheel.whl (md5 4e1249696e94a81057485f52d85e71bf) unpacked to stage-new + libmlx.so swapped (python-zipfile pattern, the box has no unzip) + core 10c1b831 banked; S arm (STREAM=1) + N arm (no stream env) on the L1b OFFICIAL invocation verbatim (l3-g1n.sh recipe of record: gauntlet-vehicle-venv, h27b-bench env, p4096 prompt, Qwen3.8-27B-4bit, ref-alltoks-scopepass.txt); G1 = 272fc82b 3/3 + prewarm e5e5802d + ZERO S0 fault. If clean -> G3 + INSTR faces on the stream arm vs the same-session d89 control (the 42.16 t/s face) = the K1 inputs (wall >180us OR t/s <45 = the streaming leg voids -> launch-batching next; otherwise the e2e fix number lands). If the S0 fault recurs -> cell 4 of the 2x2: the clean d89-equivalent state + stream env lands the exoneration or the defect, MEASURED not claimed.
- One build slot per leg (the K1 tail binds); no second build on the streaming design in this leg.
