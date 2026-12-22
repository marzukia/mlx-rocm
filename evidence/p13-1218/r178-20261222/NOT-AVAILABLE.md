# Packed QMV above decode band

STATUS=NOT_AVAILABLE
DRIVER_MD5=08942605c9836af948566aa2f9deb02e

SCOPE=tracked affine q8 prefill rows M=512/977/978; this does not assert that WMMA, tiled QMV, warp QMV, or dequant GEMM is unavailable in source.

PREDICATE should_use_tiny_k_qmv_path requires K in 64/128/256, M<=4, and N>=512 at mlx/backend/rocm/quantized/qmm.hip:700-720.

PREDICATE should_use_alignment_qmv_noshared_path requires packed K/bits compatibility, M<=8, N>=1024, and aligned pointers at mlx/backend/rocm/quantized/qmm.hip:732-786.

PREDICATE qmv_wide requires M<=8 at mlx/backend/rocm/quantized/qmm.hip:4103-4110 and :4789-4823.

RESULT aligned packed QMV above the decode band=NOT_AVAILABLE for those rows; the tracked prefill multiply rows are Cijk_ dequant/GEMM. Other source-capable packed routes are explicitly labelled NOT_SELECTED in DISPATCH-LIST.csv.
