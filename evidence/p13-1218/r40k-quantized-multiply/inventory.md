# R40k quantized-multiply rate-gap read

Scope: banked numbers and source only. No card, build, GPU run, PR, or merge. PR tip presence was measured with `git grep -c` at `ff7bb258` over `mlx/`. The pinned route is the PR default route, not the restored flag route.

## Closed or absent members

- Fused unpack: `MLX_ROCM_QMM_FUSED_UNPACK=0` and `fused_unpack_env=0` hits at the PR tip. The symbol is absent from the shipping tree, so this is a port, not a switch. Status is `CLOSED_NOT_BIT_EXACT` under `evidence/p13-1218/cope-1221a-adopted/r153-exactness-addendum.json`: `ROUTE_FUSED_UNPACK`, `EXACTNESS_BLOCKED`, wheel `0.32.3.dev20261221+226039ca`, matching 8-token and 512-token streams, moved logits `a4610e96484f` versus control `db90f0326f0b`, and `CONTEXT_ONLY` wall with no percentage. A bit-exact re-author and a port to the PR base are required before pricing.
- WMMA row-reuse: `launch_row_reuse=0`, `MLX_ROCM_QMM_ROW_REUSE=0`, and `qmm_wmma_dense_row_reuse_kernel=0` hits at the PR tip. The R174 route verdict closes the WMMA row-reuse line at `evidence/p13-1218/r174-r3/route-verdict.md`.
- QMV speed route: `qmv_wide_kernel=4` hits at the PR tip. R174 records 256 generated-token launches as profiled context, not wall. The prior R45 ruling closes QMV as a speed route and parks it as an accuracy-only curiosity at `evidence/p13-1218/r45-witness/cloudy-ruling.txt`.
- Selection symbols: `qmm_prefill_use_wmma=2` hits at the PR tip. This is selection machinery, not an independent compute member, and no separate lever is claimed for it.

## Remaining members, ranked by banked millisecond bound

1. Dense CIJK GEMM and its hipBLASLt route. BASIS_STRUCK_PENDING_R40L; reference bank: evidence/p13-1218/r87-attempt1/kernel-table.json; R40k ruling: matrix class AT PARITY with no banked headroom.
   - Presence: `hipblaslt_gemm=58`, `w_dequant=24`, and `dequant_cache=115` hits at the PR tip. The route is at `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:527` and the QMM dequant-to-dense path at `mlx/backend/rocm/quantized/qmm.hip:4272-4555`.
   - Work on the pinned route: full-width dequantized weights feed the dense CIJK GEMM. This is the active control path; the read removes no work by itself.
   - Exactness declaration: the control reproduces stream `3cb65cad26f0a517` and logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`. The R153 candidate is `EXACTNESS_BLOCKED_C13`; C13 requires bit-exactness for any candidate.
   - Measured bound: R153/R165 banks control matrix time at `66.14220333333331 ms/pass`, quote a `22.36 ms` excess, and give a legal target of `43.782203333333314 ms/pass`. The R153 candidate at `445.986554 ms/pass` is context only because it is exactness-blocked.
   - Falsifiable prediction: a legal packed-row build must preserve the control stream and logits, retain staging launches at 24 and dense Cijk launches at 0, and reach at most `43.782203333333314 ms/pass`. A result above that target, a pin move, or a return of the full-width mechanism falsifies the prediction.

2. Dequant-to-full-width step.
   - Presence: `affine_dequantize_packed_kernel=2`, `dequantize_packed_kernel=4`, `w_dequant=24`, and `dequant_cache=115` hits at the PR tip. The scalar packed decoder is at `mlx/backend/rocm/quantized/dequant_packed_kernel.hip:6-42`; full-width allocation and cache handling are at `mlx/backend/rocm/quantized/qmm.hip:4343-4418`.
   - Work on the pinned route: the decoder writes full-width `T` outputs and the cache materializes the dequantized weight. This is the live step feeding the dense CIJK route. A packed-row re-author must remove or bypass it without changing arithmetic width or pin behavior.
   - Exactness declaration: the control pins are valid; every candidate must reproduce them. R153 records the full-width resident-byte reduction from `6,272,581,632` to `0` as a mechanism pass, not a matrix win.
   - Measured bound: R174 records 129 `affine_dequantize_packed_kernel` launches with profiled durations of `48.415645 ms` control and `47.105275 ms` candidate, with Cloudy's `+5.5%` instrument overhead named. These are profiled context, not wall figures.
   - Falsifiable prediction: a bit-exact packed-row re-author must preserve the control stream and logits, remove the full-width materialization, reduce the profiled dequant duration below `48.415645 ms`, and keep the dense matrix target at or below `43.782203333333314 ms/pass`. A remaining `w_dequant` allocation, a pin move, or no duration reduction falsifies the prediction.

## Blocked but not ranked as a shipping lever

`qmm_wmma_dense_kernel=3` hits at the PR tip, with the dense fused kernel at `mlx/backend/rocm/quantized/qmm_wmma_kernel.hip:44-150`. R153 measures `445.986554 ms/pass`, but the route is `CLOSED_NOT_BIT_EXACT` and R174 finds the graded shape off the fused/WMMA route. It cannot be priced until the required bit-exact re-author and PR-base port exist.

Result: not every member is closed or absent. Two members remain unpriced and are ranked above. No card, build, GPU run, PR, or merge is authorized by this read.
