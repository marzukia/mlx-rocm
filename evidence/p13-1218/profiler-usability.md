# Bundled ROCm profiler usability finding

Profiler path: `<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3`. The version banner reports version 1.3.2, git revision 2b22ab0195cc1461cd9abf3b969e9dd7c10af350, and ROCm 7.14.0. No `rocprofv3` was on the default PATH; the bundled binary was found under the guest models tree.

The first tiny-tensor attempt (`profiler-zero-a1`) returned rc=1 with `LLVM ERROR: IO failure on output stream: Disk quota exceeded`. The retry (`profiler-zero-a2`) set `TMPDIR` to the root filesystem and returned rc=0 with `ZERO_WORK_OK`. Its kernel trace contains two `KERNEL_DISPATCH` rows for the one-element copy and add kernels; the agent-info CSV identifies gfx1201. The failed and successful logs and CSVs are preserved beside this report.

The earlier Round 24 zero-row terminal is not a profiler unsupported-device result. Its session log shows HSA initialization and the profiler opening kernel and agent CSVs. The preserved Round 24 kernel CSV has 19,815 `KERNEL_DISPATCH` rows, and the offline correction selected 17,040 rows inside steady reps. The zero-row result came from the analyzer/path failure, not from the tool rejecting this GPU.

Conclusion: the bundled `rocprofv3` is usable on this GPU when `TMPDIR` is on the root filesystem. Kernel-level occupancy is available without an engine change and can displace the sampled-timer build. The tmpfs quota is an output-path defect, not a profiler capability limit.
