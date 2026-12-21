# R21 dispatch/non-kernel read

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; AWAIT_CLOUDY_RULING. Source kernel head 4b7792718429bc4ef74401b2fe5d59f95b37df39; record head a1aab33295f9689002fe5650cadca122d2b2820e.

## Source map

- `mlx/transforms.cpp:266` is the eval-loop dispatch entry to `gpu::eval`; `mlx/transforms.cpp:364` is the public eval boundary.
- `mlx/backend/rocm/eval.cpp:56-100` is the per-op wrapper: it obtains the command encoder, binds the device, calls `arr.primitive().eval_gpu`, registers temporaries, and commits or maybe-commits.
- `mlx/backend/rocm/device.cpp:43-52` makes `use_hip_graphs()` permanently false on this path. The comment names decode capture/replay and the prefill WMMA path as separate from this graph path, so a prefill graph-replay member is not supported by this source.
- `mlx/backend/rocm/device.h:444-489` is the eager `CommandEncoder::launch_kernel` wrapper. `mlx/backend/rocm/device.cpp:778-805` is the maybe-commit boundary and `mlx/backend/rocm/device.cpp:951` is the commit boundary.
- `mlx/backend/rocm/jit_module.h:35-70` is the `KernelArgs` argument-marshalling storage; `mlx/backend/rocm/jit_module.h:121-145` is the module launch wrapper. `mlx/backend/rocm/worker.cpp:38-58` is the completion-callback path.
- `mlx/backend/rocm/matmul.cpp:1067-1093` is the GEMM per-op wrapper; `mlx/backend/rocm/scaled_dot_product_attention.cpp:186-256` is the attention per-op wrapper and WMMA route selection.

## Banked counts

- Ours, R6 steady rows: wall mean 150.619562 ms, kernel mean 130.723671 ms, non-kernel mean 19.895890 ms. Trace rows are 1887, 1888, 1894, 1888, 1894; mean 1890.2 and median 1888. Mean class launches are attention 95, dense GEMM 125, matvec 256, dequant 3, other 1411.2.
- Reference R146 `profiled-a`: wall 92.868463 ms, kernel 86.540178 ms, non-kernel 6.328285 ms, total 1155 launches per pass. The non-kernel gap is 13.567605 ms and the mean trace-row excess is 735.2 operations per pass.
- R20b split=2 profile rows: control 1898 trace rows versus candidate 1931, with attention 95 versus 126 and other 1419 versus 1421. Split=4 profile rows: control 1900 versus candidate 1931, with attention 95 versus 126 and other 1421 versus 1421. These profiled rows are counts only; their non-kernel times are not used as the ruler because profiler regimes differ.
- R17's ordered approximate count was 1886 and its approximate excess was 731. The raw row values above are retained separately rather than replacing that history.

## Ruler

- No prefill-shape per-call floor is present in the record. P11.2's 11.77 us/call is decode-shaped. R17's `731*11.77/1000 = 8.603870 ms` is therefore context, not a valid prefill ruler for this member.
- The cheapest proposed ruler is 1-2 minutes of card at the existing phi4 prefill shape, timing host dispatch intervals around `gpu::eval` and `CommandEncoder::launch_kernel` and reporting the per-call distribution. Cloudy authorization is required before a lever is chosen on it.

## Structural member

- Name: excess-dispatch batching into the existing per-layer command chain, removing excess host dispatch calls without assuming a new kernel or changing output.
- The absolute non-kernel pool is 19.895890 ms; the reference-gap ceiling is 13.567605 ms. These are ceilings, not predicted savings. No build is proposed before the prefill ruler exists.

## Queue

- R22 remains queued behind R21 with no card. Its attention instruction/fragment-form price must use banked FLOPs and launch counts only and must omit block-count scaling.
