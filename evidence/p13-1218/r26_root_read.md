# ROUND 26 CPU root read

Source tree: `d3b26d9`. No GPU session or card time was used for this read. Faulting class: M=16384, N=977, K=3072, dt=14 (bfloat16), batch=1, path=pipe, algorithm `54c20100000000000000000000000000`.

The engine layer path starts with packed quantized weights. `mlx/backend/rocm/quantized/qmm.hip:3951` selects the dequant-GEMM path. On a cache hit, `qmm.hip:4226-4231` assigns the existing dequant weight and sets `cache_hit=true`; on a miss, `qmm.hip:4245` allocates with `mlx::core::rocm::malloc_async(w_dequant.nbytes(), enc)` and dequantizes at `qmm.hip:4247-4252`. The call then goes through `dequant_rocblas_gemm` at `qmm.hip:4361`, whose hipBLASLt route is at `qmm.hip:1429` and `qmm.hip:1544`. The backend passes the workspace pointer and stream to `hipblasLtMatmul` at `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1276-1292`.

The replay instead allocates fresh dense tensors with `mx.zeros` at `evidence/p13-1218/r26_replay.py:70-71`, calls `mx.matmul` at line 84, and performs one `mx.eval(outputs)` at line 85 with no per-call synchronization. The comparison for the faulting class is:

- Allocation site and ownership: engine uses the quantized-source dequant cache or `malloc_async` ownership at `qmm.hip:4226-4245`; replay uses fresh MLX `mx.zeros` allocations at `r26_replay.py:70-71`, with no quantized source, scales, biases, or dequant-cache entry.
- Requested bytes: engine uses `w_dequant.nbytes()` at `qmm.hip:4245`; replay B `[3072,16384]` bf16 requests 100,663,296 bytes, the same full-width byte count. Replay A `[977,3072]` requests 6,002,688 bytes and output `[977,16384]` requests 32,014,336 bytes.
- Batch: both are 1, from the banked engine decision and the replay shape list.
- Workspace: both banked decision logs report `ws_needed=0`, `ws_granted=0`, `ws_ptr=null`; the backend allocation branch is at `hipblaslt_gemm.cpp:1165-1174`.
- Algorithm id: both name `54c20100000000000000000000000000`.
- Stream state: the engine passes its QMM launch stream through `dequant_rocblas_gemm` to hipBLASLt; the replay uses the MLX default stream and one end-of-rep `mx.eval`, with no per-call sync.

Discriminating prediction: if allocation site and ownership are the discriminator, allocating the faulting B tensor through the same cached dequant allocation path, with the same 100,663,296 requested bytes and source-lifetime ownership, makes the M=16384 fault disappear; repeating a fresh `mx.zeros` allocation leaves the fault possible.

Dense-read assumption: for the accepted phi4-mini q8full state, the fp8 branch is gated to 4-bit weights at `qmm.hip:4182-4210`, so this state uses the cached dequant-plus-GEMM route shown above. The replay's dense bfloat16 full-width weights match that cached read and do not reproduce a packed-weight read. Other faces can select packed WMMA or QMV paths, so this assumption is not generalized to them.
