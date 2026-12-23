# R239 fp16 witness proof

PRECONDITION=PASS; REBUILD=NONE; FACE=llama31-8b; DT=2_HIP_R_16F.

The engine switch remains `MLX_ROCM_DEQUANT_F32_PIN=0` at `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:394`. Cloudy RULING 4349 established that the INJECT-POINT print is guarded to f32/bf16 at lines 1296-1302 and cannot fire on this dt=2 face; its absence is not a stop cause. The pipe build consults the switch at line 1150.

Witness A uses the binary's existing `[gemm-decide] ... path=pipe algo=<hex>` lines. The driver counts distinct hexes and launch counts per arm and requires the pin-on and pin-off sets to differ for read (a). Witness B requires pin-on arms to reproduce 61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5 and pin-off to land on 0cf157f224c2d57bc7c9d1d42c989d8881e752404ab25983bc83d26b9057dda6. A pin-on mismatch fails the arm; identical state digests are evaluated as read (c), INERT_ON_FP16_FACE, rather than hidden.

Every arm also records the count and values of steady walls greater than twice that arm's own median, plus the outlier-cut median when the count is non-zero. No new debug print or rebuild is used.
