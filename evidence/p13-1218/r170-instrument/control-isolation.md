# R171 control-path isolation

STATUS: RE_CUT_BEHIND_FLAG; SOURCE_BASE=c5b1ae9^ (a01cc27); RE_CUT_COMMITS=c5b1ae9 and 728c64d.

FINDING: c5b1ae9 changed the shared `qmm_wmma_dense_kernel` template at `mlx/backend/rocm/quantized/qmm_wmma_kernel.hip:43-50`, added the `w_unpacked` parameter, and put both arms through a `ROW_REUSE` branch at :90-150. The flag-off arm therefore executed a modified kernel even though its decode branch looked unchanged. 728c64d changed only the host array construction at `mlx/backend/rocm/quantized/qmm.hip:4220`; it did not restore isolation.

RE_CUT: the original `qmm_wmma_dense_kernel` is preserved verbatim. The candidate has a separate `qmm_wmma_dense_row_reuse_kernel` at :173-178. The original host `launch` lambda at `mlx/backend/rocm/quantized/qmm.hip:4232-4260` is preserved verbatim and uses the original grid. The candidate-only `launch_row_reuse` lambda at :4261-4290 uses the new kernel and `reuse_grid.x=1`. `by_bias` at :4291-4302 selects the candidate only when `MLX_ROCM_QMM_ROW_REUSE=1`; flag-off uses the original launch.

ADMISSION TEST: the re-cut wheel must reproduce the flag-off wall range named for that wheel, stream 3cb65cad26f0a517, and logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 in unprofiled-vs-unprofiled mode before the candidate is scored. The candidate is judged separately.
