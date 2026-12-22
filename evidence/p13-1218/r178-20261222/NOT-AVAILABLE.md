# Packed QMV above decode band

STATUS=NOT_AVAILABLE

SCOPE=aligned packed QMV route only; this does not assert that WMMA or dequant GEMM is unavailable.

PREDICATE can_use_batched_qmv requires K in 64/128/256, M<=4, and N>=512 at mlx/backend/rocm/quantized/qmm.hip:700-720.

PREDICATE should_use_alignment_qmv_noshared_path requires packed K/bits compatibility, M<=8, N>=1024, and aligned pointers at mlx/backend/rocm/quantized/qmm.hip:732-786.

RESULT prefill M=512/977/978 is above both decode bands; aligned packed QMV=NOT_AVAILABLE for those rows.

DRIVER_MD5=08942605c9836af948566aa2f9deb02e
