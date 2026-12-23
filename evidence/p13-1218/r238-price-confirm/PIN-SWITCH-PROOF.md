# R238 pin-state witness proof

PRECONDITION=PASS; REBUILD=NONE; FACE=phi4-mini; LLAMA31_RUN=NONE.

The reused engine source names `MLX_ROCM_DEQUANT_F32_PIN=0` at `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:394`, reads it at line 405, and prints `[pin-debug] INJECT-POINT ... enabled=0|1` at lines 1296-1302 for f32/bf16. The candidate library MD5 remains 2c9dfd4e5611b5defd39e3d745d4c95d and contains the switch and debug strings. Cloudy's R237 source finding establishes that phi4-mini uses dt=14 bf16, so the print is reachable on this face; llama31's dt=2 face is not run.

Every R238 arm sets `MLX_ROCM_DEQUANT_F32_PIN_DEBUG=1`. Pin-on uses the configured default and must print a matching enabled value plus at least one `[pin-debug] APPLIED` line. Pin-off uses `0`, must print a matching enabled value, and must print zero APPLIED lines. The two pin-off arms must also produce the same logits digest. A missing witness fails the arm; a pin-on banked-logits move fails the arm; a pin-off digest difference stops the session as `DETERMINISM_FAIL`.
