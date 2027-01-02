# Structural path map — runs 4978/4979 review

## Verdict and provenance

**Verdict: SOURCE MAP; CAUSALITY UNJUDGED.** This is a read-only source review, not a new benchmark, a self-graded pass, or a silent retry.

- Base record: `432cc9044bdefa070d8c3e0bfe7e51997b6e6b12`. Hosted GitHub and `/srv/fleetwork/mlx-rocm.git` `ls-remote` both resolve the record and the comparison refs.
- Candidate: `c3b59f3e41380f4197f0df079bae2b6d766290e2`; rollback: `def837d62b47c7724a214c6cce86abdec73148cd`. Their merge-base with the record is `98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a`; neither comparison commit is an ancestor of the record. The reviewed C++ blobs are identical at all three commits. Only `harness/f32_logits.py` has a different blob at the candidate.
- Reference checkout was verified with `ssh -o BatchMode=yes andryo@100.78.68.72`: head `9ad28c31f576d14d681ab4880dea4d61ad112af1`, origin `https://github.com/ggml-org/llama.cpp`.
- Runs 4978 and 4979 remain `VOID-WITH-RERUN`: both ended on `budget-tokens`, with no cards or gates. The approved continuation is the operator's no-token-limit order (`msgId 1588756648669749281`), banked at the base record. Requested scope is `token_budget=null`, `memory_max=12G`; this review did not execute that run.
- The auto-attached fleet memory view was not used as performance evidence. The full `MAPPING.md` was not read. Only filtered `MAPPING.csv` rows and bounded source excerpts were used.

## Measurement basis — no denominator mixing

No new performance figure was measured in this review. The following are banked figures only; none is a same-harness candidate/rollback A/B.

| Leg and regime | Figure | Denominator / basis | Same-harness basis |
|---|---|---|---|
| Reference Llama-3.2-3B anchor, RX 9070 XT, `-ngl 99`, f10ff3b build, 8 threads, prompt 1021, `gen_n=475` | `decode_tok_s=190.5 tok/s`; `eval_ms=2493.577 ms` | Pin row fields `gen_n=475` and `eval_ms=2493.577`; stored, not recomputed | Reference pin only; no our-arm leg and no ratio computed |
| Reference Qwen3.5-4B MTP anchor, same card, HIP f10ff3b, local MTP-carrying Q4_K_M convert, prompt 1005, `gen_n=256` | `decode_tok_s=137.86 tok/s`; `eval_ms=1849.74 ms` | 255 decode tokens (`gen_n=256` less one), consistent with `harness/run.py:552`; not a new measurement | Reference MTP pin only; not an our-arm leg |
| Reference attention mapping row, `ggml/src/ggml-cuda/fattn-mma-f16.cuh:1846`, grid `7680x4x1` | `gpu_ms=5.885873 ms`; `pooled_gpu_ms=52.727069 ms` | CSV `value_basis=MEDIAN_PER_STEADY_PASS`; `raw_launch_count=288`; not a tok/s denominator | Reference mapping row only; candidate and our arms are absent |

Our harness itself uses `decode_tokens = gen_tokens - 1` for ordinary decode (`harness/run.py:476-483`) and hard-codes `255.0 / dw` for the 256-token MTP leg (`harness/run.py:539-553`). The pin figures above are not silently substituted into those denominators.

## Side-by-side path map

`measured` below means a cited source or banked row, not a new measurement. `inferred` is a mechanism hypothesis; `unjudged` means the reviewed evidence cannot assign decode impact.

| Path | Our record/candidate/rollback source | Reference source | Structural difference, mechanism, and status | One discriminating test and expected outcomes |
|---|---|---|---|---|
| Attention dispatch and staging | `mlx/backend/rocm/scaled_dot_product_attention.hip:249-260,318-329`; `mlx/backend/rocm/flash_attention_wmma.hip:110-146,963-1055,1115-1148` | `ggml/src/ggml-cuda/fattn-mma-f16.cuh:1844-1846,1929-1941,2102-2116,2176-2178` | Our vector kernel handles supported head dims and `qL<=4`, with grid `(H,qL,B)` and a 1024-thread block. The WMMA path defaults to 64x64 tiles, DW=128, global S/V scratch, explicit fences/syncs, and occupancy printing. The reference uses template launch bounds, computed shared-memory stages, and `launch_fattn`. **Status:** source structure measured; relative performance inferred; decode impact unjudged. | Same-harness trace at fixed model/prompt/kL for qL=1, D=128, comparing the vector and WMMA/retile paths. If attention is causal, attention kernel ms and decode wall move together. If only launch/occupancy changes, host gaps or occupancy change without the same kernel-time effect. If neither changes, this attention lever is rejected. |
| RMSNorm | `mlx/backend/rocm/rms_norm.hip:39-112,231-307` | `ggml/src/ggml-cuda/norm.cu:100-179` | Our row kernel uses 256 threads, four reads, warp/block reductions, and several barriers; packed and strided dispatch avoid a contiguous copy. The reference exposes vector load/store helpers and fused multiply/add/scale template options. **Status:** source structure measured; performance inferred; our deficit unjudged. The mapping's our small-op rows point to a separate pricing file, not this source review. | Trace the same RMSNorm row counts and compare kernel ms and per-step wall. A vector/fused path that lowers both supports the gap; no change rejects RMSNorm as the primary lever. |
| RoPE | `mlx/backend/rocm/rope.hip:212-298,349-367,469-589` | `ggml/src/ggml-cuda/rope.cu:125-189` | Our default path uses the general grid and per-element `sincosf`/`exp2f`; the separate 1D single-token path is behind `MLX_ROCM_ROPE_1D`. The reference `rope_neox` has fused view/set-rows indexing and row-based position handling. **Status:** source structure measured; performance inferred; decode impact unjudged. Exact reference launch occupancy was not reviewed. | At single-token decode, compare the default general path with the existing `MLX_ROCM_ROPE_1D=1` path under the same harness. Lower kernel ms and decode wall support the tiling hypothesis; no improvement rejects it. Check the source-noted codegen divergence separately rather than calling a performance pass. |
| Unary / gated small-op | `mlx/backend/rocm/unary.hip:128-240`; `mlx/backend/rocm/device/unary_ops.hpp:405-421` (Sigmoid example only) | `ggml/src/ggml-cuda/unary.cu:322-343` | Our contiguous unary path uses 256 threads, `N_READS=4`, a 65535-block cap, and a separate strided kernel. The reference gated kernel uses 64-bit indexing and a fixed gated-op launch. **Status:** source structure measured; relative performance inferred; decode impact unjudged. Exact our-SiLU codegen cannot tell because the common unary functor path was not reviewed. | Trace the same contiguous gated/unary element count after identifying the exact our-SiLU functor. If launch/vectorization is causal, kernel ms falls with the alternate path; if memory-bound time is unchanged, launch overhead is not the cause. |
| Final projection | Record/rollback `harness/f32_logits.py:101-166`; candidate diff at `c3b59f3e:harness/f32_logits.py:137-153`; backend mechanics `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:120-184,289-330` | Reference final-projection source was not in the requested review set; mapping matrix rows are pointers only | Record/rollback retain `mx.quantized_matmul` for packed word output. Candidate replaces that branch with cached f32 weights and `mx.matmul`. This is an operator/math change on the vocab projection, not just a staging tweak. The hipBLASLt file preallocates workspace and has a fallback, but its use by a specific projection call is not established by the reviewed call graph. **Status:** candidate delta measured; performance effect inferred; causal decode impact unjudged. | Run record/rollback and candidate with the same model, prompt, flags, and harness. If the projection is causal, candidate projection kernel ms and decode wall change while rollback remains the control; equal wall refutes the lever. Check exactness separately. |
| Memory staging and allocation | `mlx/backend/rocm/allocator.cpp:489-617,714-840`; `mlx/backend/rocm/flash_attention_wmma.hip:188-203,1016-1055`; `mlx/backend/rocm/rms_norm.hip:231-267` | Reference shared-memory staging `ggml/src/ggml-cuda/fattn-mma-f16.cuh:2102-2116`; reference allocator source not reviewed | Our allocator has a decode arena, rounded-size cache reuse, unified/async allocation choices, reclamation, and graph-deferred frees. Attention also allocates global S/V scratch. The reference excerpt computes shared-memory staging but does not establish an allocator comparison. **Status:** source structure measured; staging impact inferred; measured deficit unjudged. | With the existing `MLX_PURE_DEBUG=1` instrumentation, compare allocation misses, reclamation, deferred frees, and host gaps on the same decode. If staging is causal, those events track decode wall; if cache hits dominate and no capture events occur, staging is not the cause. |
| Launch and occupancy | `mlx/backend/rocm/scaled_dot_product_attention.hip:318-329`; `mlx/backend/rocm/flash_attention_wmma.hip:1010-1015,1115-1148`; `mlx/backend/rocm/rms_norm.hip:287-307`; `mlx/backend/rocm/unary.hip:158-176` | `ggml/src/ggml-cuda/fattn-mma-f16.cuh:1844-1846,2176-2178`; `ggml/src/ggml-cuda/unary.cu:339-343` | Our code queries occupancy and prints the result but does not show that the query changes the launch. The reference computes launch bounds and passes them through its launch helper. **Status:** source structure measured; occupancy impact inferred; no occupancy measurement in the reviewed mapping. | Record blocks/CU, registers, shared bytes, and kernel ms for the same shape. Low occupancy with register/shared pressure and a slower kernel supports the hypothesis; adequate occupancy with unchanged kernel ms rejects it. |
| Graph or capture behavior | `mlx/backend/rocm/allocator.cpp:33,489-617,714-840`; `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:120-184`; `harness/run.py:859-940` | Reference MTP pin notes `graphs reused`; reference graph implementation was not reviewed | Our allocator explicitly handles capture and deferred frees, and hipBLASLt preallocates workspace to avoid capture invalidation. `run.py` kernel tracing is separate from the untraced speed gate and is not graph-capture evidence. **Status:** source structure measured; actual capture behavior unjudged because no reviewed run log establishes success, replay count, or overhead. | Run identical fixed-shape decode with capture enabled and disabled while logging capture status, deferred bytes, and wall time. A capture failure or replay overhead that tracks the deficit supports the hypothesis; successful capture with equal wall rejects it. |

## Expected decode-impact ranking

This is a qualitative test order, not a measured attribution. Hardware is not used as an explanation for the candidate/rollback deficit.

1. **Final projection / packed-word path** — highest expected impact because it is the only reviewed candidate-vs-rollback source delta and the vocab projection runs per token. **Inferred; unjudged causally.**
2. **Attention dispatch and staging** — long-K decode work, global scratch, and synchronization make this the next lever. **Inferred; unjudged causally.**
3. **Small-op family (RMSNorm, RoPE, unary)** — repeated per-layer launches can add up, but the reviewed mapping has no same-harness our-arm comparison. **Inferred; unjudged causally.**
4. **Memory staging and allocation** — cache misses, reclamation, and deferred frees can add host latency. **Inferred.**
5. **Launch and occupancy** — fixed blocks and launch bounds can limit kernel throughput. **Inferred.**
6. **Graph or capture behavior** — capture/replay can add overhead or fail, but no reviewed run log measures it. **Unjudged.**

## Cannot tell / not reviewed

- No our-arm attention rows for the reviewed attention files are present in the filtered `MAPPING.csv`; its our small-op rows point to `evidence/p13-1218/r170-family-pricing/KERNEL-PRICING.csv`, which was not used as a substitute for source.
- The exact our-SiLU functor in the common unary path, reference launch configurations beyond the cited excerpts, reference allocator, reference graph implementation, and the projection-to-hipBLASLt call graph were not reviewed. Their details **cannot tell**.
- No same-harness candidate/rollback decode figure is present in the reviewed pins or mapping rows. The magnitude and causal share of the deficit therefore **cannot tell** from this card.
- No regression follow-up, PR comment, merge, deploy, CI wait, or polling loop was performed. PR #23 remains unchanged.

## Gates

No Python file changed. The card and run-record update are Markdown-only.

- `ruff check`: **NOT RUN** — no changed Python files; current container.
- `ruff format --check`: **NOT RUN** — no changed Python files; current container.
- Targeted tests: **NOT RUN** — no changed Python files and no benchmark/build/model load in this read-only job; current container.
