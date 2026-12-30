# R4917 clean decode rerun card

Operator msgId 1587641186498384064 (inclusion only when decode improves). Owner: Jimmy (single owner, self-dispatch, no duplicate launch). wall_timeout=null, token_budget=null, memory_max=12G.

## Question

Does the minimal route-selection change improve decode without regressing prefill or exactness?

## Base and controls

- Hosted record head resolved by ls-remote: candidate/r242-repeat-control = 90fd0add75ac1c8a879e4569e7379cd1f1dfe5f6. Mirror-only 33b4a1e5 not used.
- Rollback to 90fd0add; only the qmm.hip hunk from mirror-only 8e9e38af rebuilt (23 insertions, 2 deletions; no debug print, no other mirror-only commits carried). Candidate commit 471177ee.
- No anchor, gate, answer-key, precision, hardware, board, merge, deploy, database, remote-history or vLLM change.
- Wheels built on marzuki-neon (gfx1201) from source, same CMAKE_ARGS recipe as the pinned wheel: Release, MLX_BUILD_ROCM=ON, CMAKE_HIP_ARCHITECTURES=gfx1201, MLX_BUILD_PYTHON_BINDINGS=ON, prefix /opt/rocm.
- Base wheel md5 3dfcee8147d9c16d4cf533d6f638110e (90fd0add). Candidate wheel md5 f5149819d61834f4af3eb3b02855d1c1 (471177ee). Candidate carries the MLX_ROCM_DECODE_SMALL_N string; base does not.
- Device line: Device(gpu, 0); gfx1201 (AMD Radeon RX 9070 XT) cus=32 warp=32 lds=64KB.
- Python env identical to the pinned venv package set (transformers 5.27.1, numpy 2.5.5, tokenizers 0.23.3, safetensors 0.8.0, huggingface_hub 2.8.0, mlx-lm 0.32.2). Clean env: all MLX_ROCM_* / MLX_HIPBLASLT_* opt-outs unset; HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, ROCR_VISIBLE_DEVICES=0.
- Note (disclosed deviation from the banked-pin regime): the banked board (window A) was produced with MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=2147483648, MLX_ROCM_LAYOUT_FUSED_STAGING=1 and MLX_ROCM_QMM_PATH_TRACE=1 (r242 configuration_deviation). This rerun used the default env. The base arm therefore sits above the banked pin; the candidate-vs-base paired comparison is the controlled result.

## Arm protocol

- Two rounds per arm, arm order rotated (base r1, cand r1, base r2, cand r2), GPU lock held, one process per face.
- Per face per round: window-A probe (10 reps of 1-token identity run + output gate: 8-token stream, tokens, M=1 logits hash) and the seven-face decode battery (10 reps: paired prefill + 511-token generation; steady = reps 1-9, cold rep excluded).
- 14 processes per arm per harness. All runs GPU (CPU-arm numbers void).

## Decode (window A, leg=decode, regime=1-token identity run wall, units=ms, steady median, candidate vs base)

| face | base r1 | base r2 | cand r1 | cand r2 | cand-base % |
|---|---|---|---|---|---|
| llama32-3b | 121.63 | 123.48 | 123.59 | 122.68 | +0.475 |
| phi4-mini | 147.87 | 149.29 | 151.65 | 150.68 | +1.737 |
| mistral-7b | 265.92 | 271.75 | 271.87 | 273.38 | +1.409 |
| llama31-8b | 246.31 | 251.80 | 251.52 | 251.09 | +0.902 |
| gemma-4-e4b | 180.10 | 179.70 | 185.49 | 185.56 | +3.127 |
| qwen35-4b | 267.12 | 269.61 | 258.07 | 269.56 | -1.695 |
| nemotron-e4b | 180.18 | 181.03 | 184.05 | 185.60 | +2.340 |

## Decode (battery, leg=decode, regime=511-token generation rep wall, units=ms, steady median, candidate vs base)

| face | base ms | cand ms | cand-base % |
|---|---|---|---|
| llama32-3b | 3441.48 | 3436.62 | -0.141 |
| phi4-mini | 5721.59 | 5720.74 | -0.015 |
| mistral-7b | 5608.86 | 5600.18 | -0.155 |
| llama31-8b | 5907.73 | 5895.88 | -0.200 |
| gemma-4-e4b | 8481.32 | 9397.17 | +10.798 |
| qwen35-4b | 5428.02 | 5404.35 | -0.436 |
| nemotron-e4b | 8489.58 | 9406.04 | +10.795 |

## Prefill (battery, leg=prefill, regime=generate_step prefill + 1 step, units=tok/s, steady median, candidate vs base)

| face | base tok/s | cand tok/s | cand-base % |
|---|---|---|---|
| llama32-3b | 7717.5 | 7708.7 | -0.114 |
| phi4-mini | 5749.5 | 5758.0 | +0.147 |
| mistral-7b | 3727.8 | 3719.7 | -0.218 |
| llama31-8b | 3843.4 | 3842.3 | -0.027 |
| gemma-4-e4b | 4895.7 | 4762.1 | -2.730 |
| qwen35-4b | 3738.6 | 3728.8 | -0.262 |
| nemotron-e4b | 4887.9 | 4742.4 | -2.975 |

Raw-prefill regime (pure model forward, warm, uncontended): gemma-4-e4b base 767 ms vs cand 325 ms (cand 2.35x faster; unexplained regime effect, possibly chunked small-M prefill where the route fires); nemotron-e4b and llama32-3b parity.

## Against the frozen pins (window A, candidate steady median vs banked_wall_ms, units=ms, reference deficit = cand median - banked)

| face | cand median | banked | % | deficit ms |
|---|---|---|---|---|
| llama32-3b | 123.13 | 113.96 | +8.052 | 9.18 |
| phi4-mini | 151.17 | 134.63 | +12.280 | 16.53 |
| mistral-7b | 272.63 | 249.45 | +9.291 | 23.18 |
| llama31-8b | 251.31 | 229.91 | +9.307 | 21.40 |
| gemma-4-e4b | 185.53 | 164.34 | +12.890 | 21.18 |
| qwen35-4b | 263.82 | 246.05 | +7.222 | 17.77 |
| nemotron-e4b | 184.83 | 164.95 | +12.052 | 19.88 |

The base arm is +7.2 to +12.9% above the banked pin on the same legs (systematic wheel/regime delta, disclosed deviation above); it is not attributed to the candidate.

## Exactness

- Output gate (8-token stream, tokens, M=1 logits hash), all faces, both arms, both rounds: tokens_8 and stream_8 match the banked board. logits_sha256 does not match the banked board in any arm (regime deviation, disclosed); base==candidate logits are byte-identical on all faces.
- 511-token battery stream: base==candidate on llama32-3b, phi4-mini, mistral-7b, llama31-8b, qwen35-4b. gemma-4-e4b (aeb5a5de vs 4292f8e9) and nemotron-e4b (fe50ed9f vs 2d0bf351) diverge: the candidate is NOT bit-exact on these two faces (negative face preserved).
- Route trace (gemma-4-e4b, MLX_ROCM_QMM_PATH_TRACE=1): prefill M=981 route identical in both arms; decode M=1 shapes N=256 and N=512 switch QMV -> DEQUANT-EMM in the candidate, N>=1024 unchanged. This is the mechanism of the e4b decode regression and stream divergence.

## Gates

- ruff check: all checks passed.
- ruff format --check: 3657 files already formatted.
- Targeted tests (python/tests/test_quantized.py, 47 methods, one process per method, crash-isolated, candidate wheel): 18 pass, 29 fail; the pass/fail set is identical to the base wheel (all 29 failures pre-existing on base: fp tolerances, gather_qmm, qvm, etc.). No new failure introduced by the candidate.
- Battery validity: all 28 battery runs valid (stream_stable, counter_layout_valid, no malloc deaths, no evictions).

## Verdict

NO countable decode improvement. 5/7 faces show -0.15% to -0.44% decode (511-token regime) or -1.7% to +1.7% (window A); gemma-4-e4b and nemotron-e4b regress +10.8% (511-token regime) / +3.1% and +2.3% (window A). Prefill is neutral-to-negative in the banked-pin regime (-0.03% to -3.0%). Exactness regresses on the two e4b faces (stream divergence). The candidate does not meet the inclusion bar.

Disposition: branch item, no pull request (PR #23 remains the only open model PR; no second PR opened). Feature branch pushed to the box mirror and GitHub as candidate/r242-clean-rerun-4917. Fresh cross-agent xhigh review precedes any merge.

## Provenance

- Raw payloads: out/ (window-A JSONs, battery JSONs, terminals), tests-base-logs/, tests-cand-logs/, test summaries, trace-base.log, trace-cand.log, banked-board.json (frozen pin, source wheel=pr window=A, record_tip 037ce4ab, analysis_sha256 0df3fb..., expected_pins_sha256 7366fe...).
- Source: commit 471177ee on candidate/r242-clean-rerun-4917 (qmm.hip only, over 90fd0add).
