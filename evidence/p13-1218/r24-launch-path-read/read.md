# R24 host-to-device launch-path read — no card

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; COVERAGE_GAP_CONFIRMED; AWAIT_CLOUDY_RULING.

PROVENANCE: source head 4b7792718429bc4ef74401b2fe5d59f95b37df39; R23 instrumented wheel f5acd7b076798706937a038f888a0219; banked R6 steady rep 2 contains exactly 1888 kernel rows. R23 recorded eval_count=3045 and launch_count=95 in each instrumented rep. No new GPU run was performed.

RECONCILIATION: the exact trace-row partition is 95 compiled-JIT rows + 1666 direct eager-kernel rows + 125 hipBLASLt/Tensile rows + 2 HIP runtime copy/fill rows = 1888. The R23 launch stamp covers 95 rows, leaving 1793 rows outside its counter. The compiled-JIT family is 64 contiguous plus 31 strided CV2 rows, matching the stamp count; aggregate counter ownership remains a caveat, not independent proof.

PATH 1 — compiled JIT through the eager wrapper: 95 rows. `compiled.cpp:960-1013` calls `launch_module_kernel`; `jit_module.h:121-145` takes the eager `encoder.launch_kernel` branch; `device.h:445-489` is the stamped wrapper. This is the only trace family whose count matches the R23 stamp exactly.

PATH 2 — direct eager kernel-node launches: 1666 rows. `device.h:74-92` takes the immediate branch and `device.cpp:550-563` calls `hipLaunchKernel` without calling `launch_kernel`. The banked rows are copy kernels 528 (`copy/copy_contiguous.hip:83-90`, `copy/copy_general_input.hip:100,134-135`, `copy/copy_general.hip:88-89`), qmv 256 (`quantized/qmm.hip:4805`, kernel at `:3610`), rms_norm 193 (`rms_norm.hip:294-300`), binary elementwise 192 (`binary.hip:244-293`), slice update 191 (`indexing.hip:1317-1324`), rope 191 (`rope.hip:573-574`), attention 97 raw rows (31 fused WMMA at `flash_attention_wmma.hip:1137-1204`, 64 decode at `scaled_dot_product_attention.hip:321-327`, and 2 logsumexp at `logsumexp.hip:172-185`; the earlier class rollup placed those 2 logsumexp rows in other), gather 9 (`indexing.hip:682`), arg-reduce 4 (`arg_reduce.hip:317-328`), packed dequant 3 (`affine_quantize.hip:221-232`), and gemv 2 (`gemms/gemv.hip:539-550`).

PATH 3 — hipBLASLt/Tensile GEMM: 125 Cijk rows. `matmul.cpp:214-274` selects the hipBLASLt route; `gemms/hipblaslt_gemm.cpp:1640-1695` enters `hipblaslt_gemm_epilogue` and its stream callback. This path needs its own explicit stamp site in the corrected instrument rather than being inferred from the aggregate counter.

PATH 4 — HIP runtime copy/fill: 2 `__amd_rocclr_copyBuffer` rows. The copy/fill entry is `copy.hip:101-111` or the corresponding HIP copy API. These rows are outside the three-site 98% model but are required for exact 100% coverage.

MINIMUM STAMP SET FOR >=98%: use the existing `CommandEncoder::launch_kernel`, the eager `CommandEncoder::add_kernel_node_raw` branch, and `hipblaslt_gemm_epilogue` entry. Their trace-attributed coverage is `95 + 1666 + 125 = 1886` of 1888 rows, or 99.8940678%. No device sync is required; the stamps remain host timestamps and atomics. Add the copy/fill wrapper or HIP copy API for the remaining 2 rows to reach 100%.

GRAPH-MODE NOTE: `add_module_kernel_node` is the graph-only module branch in this source and is not required for the banked eager pass. It becomes a required stamp site if graph mode is later in scope. The corrected ruler must record per-site counts so the 95-count ownership is proven rather than inferred.

CAVEAT: the trace partition and source paths are exact; the R23 aggregate counter does not independently prove which call site produced each of its 95 calls. The proposed corrected instrument must publish per-path counters and a same-population launch count before any dispatch-pool price is computed.

NEXT: Cloudy may authorize one corrected ruler run of about 2 minutes after reviewing this read. R25 remains queued behind R24 with no card. No build, member verdict, anchor percentage, or PR is proposed by this read.
