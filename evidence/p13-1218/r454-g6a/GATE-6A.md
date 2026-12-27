# R454 Gate 6a zero-card read

- Status: ZERO-CARD COMPLETE at record head `2cca7f0f4b81f195ce8ef1a505b890ebbe56fa2b`. Gate 6b remains held. No answer-key proof package or board restatement was started; no score pass, merge, deploy, history rewrite, or vLLM change is claimed.
- Source read: `harness/f32_logits.py`, MD5 `80cda9160219d6d3a02b53aad8b9b230`, SHA256 `808ff51ebd2227b44434830f8af77613c24303c84926ee205d827f1ad07547f2`. The file is byte-identical at record tip `069c73830fd4f0934d30cd62e6b04948c85556e4` and the current record head. Engine references are `mlx/backend/rocm/quantized/qmm.hip` MD5 `092dd6e06cfda540ad2d577a0c2104d0` and `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp` MD5 `2df8f7f97ed327ecf3f67de0f9570822`.

## Amended process-state finding

- The fast and slow phi4 candidate processes are separated by first-call pinned hipBLASLt/Tensile algorithm state, not by cold rep 0 or by the final dequantise-cache contents. Raw G5b-4 pair0 has steady prefill median 209.116880 ms; pair1 has 625.294181 ms; pair2 has 624.158421 ms. Every steady rep in pair0 is fast, while every steady rep in pairs 1 and 2 is slow.
- The dedicated prompt-cold candidate run is slow in all three steady reps: 616.855555, 620.742114 and 621.355055 ms. Its control steady reps are 200.308150, 199.961002 and 200.285506 ms. Cold rep 0 is retained and excluded in both banks.
- Raw lm_head dispatch at M=200064, N=978, K=3072 is `path=pin_first` in every process, but pair0 selects algorithm blob `c3420200000000000000000000000000` and pairs 1 and 2 select `b9420200000000000000000000000000` (raw log line 241 in each process). Environment knobs, wheel/head/harness digests, native-WMMA banner and hipBLASLt capability banner are identical.
- Final packed-process dequantise-cache counters are also identical: hits=0, inserts=128, insert_bytes=6442450944, lru_evictions=128, resident_entries=0, scratch_pool_bytes=2458386432, scratch_uses=899 and packed_read_tiles=6384576. Thus final cache contents do not explain the fast/slow split.
- `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1138-1165` fetches the pinned algorithm once per process and dtype; `:1422-1435` records the selected blob and path. `:2044-2054` explicitly records that the top algorithm pick is not stable across processes and that the algorithm struct is not portable across the Tensile backend. The named state is therefore first-call pinned-algorithm/Tensile initialization state. Allocator counters also differ, so the exact root cause remains unproven rather than being labelled as a proven dequantise-cache-order cause.

## (i) Packed materialisation and the 420 ms location

- `harness/f32_logits.py:57-72` defines `_f32_weights` and its `mx.dequantize` call. The packed condition at `:109-116` requires the environment flag, U32 weights and scales. The packed branch at `:137-147` calls `mx.quantized_matmul` directly and does not call `_f32_weights`; the non-packed branch at `:117-120` and `:149` uses the cached or newly materialised f32 table.
- The wrapper casts the activation to float32 at `:139`. It does not materialise the packed weight table itself. Engine-side dequantisation can still occur per call or through the dequantise cache at `qmm.hip:4374-4378` and `:4480-4645`; wrapper staging alone therefore cannot own the 420 ms.
- Wide QMV is excluded at M=978 by `qmm.hip:4155-4165` and `:4841-4847`. The exact M=978 lm_head map entries at `:3929` (phi4 N=200064, K=3072, bits=8) and `:3935` (gemma N=262144, K=2560, bits=4) both select DEQUANT. The WMMA gate at `:4247-4261` also requires bf16/fp16 activation and matching scale dtype, so the wrapper's float32 activation bypasses that gate. The source-derived packed-prefill path is engine dequantise plus rocBLAS/hipBLASLt dispatch, not a wrapper-only dequantise.
- The timed raw logs contain no `[qmm-path]` prefill lm_head trace. The `gemm-decide` records prove dense algorithm selection, not a unique QMM kernel. The 420 ms is consequently labelled process-state-conditional engine cost, not a proven wrapper-staging cost or a proven single-kernel cost.

## (ii) Can one process split prefill and decode without a second flag?

- Yes. `MLX_ROCM_PACKED_WORD_OUTPUT` is read inside `f32_call` at `harness/f32_logits.py:109`, and the packed boolean is recomputed at `:111-116` on every call. A process can set packed off for the prefill call and packed on for subsequent decode calls without a second flag.
- The non-packed f32-weight cache is process-lifetime state at `:117-120`; the packed branch bypasses that cache. `MLX_ROCM_LAST_POS_LOGITS` at `:108` and `:134-136` is a separate last-position option, not the leg-split control. Gate 6b must implement and record the per-call transition explicitly rather than assuming that the current one-flag-per-process driver already splits legs.

## (iii) Batched projection kernel by configuration

- Packed=0 uses `mx.matmul` with the materialised f32 table at `harness/f32_logits.py:149`; the prefill projection is a dense hipBLASLt/rocBLAS GEMM, not a QMV kernel. The raw `gemm-pipe` and `gemm-decide` records at M=200064 are dense algorithm-selection evidence.
- Packed=1 uses `mx.quantized_matmul` at `:138-147`. At M=978 the wide QMV path is excluded, the float32 activation fails the WMMA dtype gate, and the exact choice map selects DEQUANT for both measured lm_head shapes. The predicted batched path is therefore dequantise plus rocBLAS/hipBLASLt dispatch, with cache-dependent weight materialisation.
- At M=1, `qmm.hip:4841-4878` can launch `qmv_wide_kernel` when its dtype, bias, transpose, batch, K and group-size conditions hold. The existing activity trace proves QMV family activity at N=200064, but `qmm.hip:4705` prints before wide/idot/tiled selection, so it does not prove the wide kernel specifically. The hybrid prediction is dense prefill plus packed decode, subject to Gate 6b observation.

## (iv) Predicted hybrid figures, written before Gate 6b

- These are predictions, not measurements. They assume the hybrid selects the already measured prefill and decode paths with no additional cross-leg interaction. Gate 6b must print per-rep prefill and decode walls, cold labels, digests and START/DONE stamps.
- phi4-mini full packed on: prefill 620.742114 ms and decode 10.911142 ms/token. Full packed off: prefill 200.285506 ms and decode 13.471463 ms/token. Predicted hybrid: prefill 200.285506 ms and decode 10.911142 ms/token, using tonight's candidate drift repeat directly.
- phi4-mini paired-mean cross-check: prior control mean 13.484588 ms/token minus prior candidate mean 10.913694 ms/token gives a 2.570894 ms/token gain; applying that gain to tonight's board control gives 10.900569 ms/token. The direct drift prediction and this cross-check differ by 0.010573 ms/token and are both retained.
- gemma-4-e4b full packed on: prefill 358.321253 ms and prior candidate decode mean 16.949757 ms/token. Full packed off: prefill 335.583338 ms and tonight's board control decode 20.205329 ms/token. Predicted hybrid: prefill 335.583338 ms and decode 16.890879 ms/token, using tonight's board control minus the prior paired gain of 3.314450 ms/token. The direct prior candidate mean is a cross-session reference, not the prediction.
- Pre-registered branches: if the hybrid keeps the decode gain and removes the prefill tax, it is the answer-key merge candidate. If the prefill tax persists with packed off at prefill, the leg-split hypothesis is wrong and the gatekeeper must re-read before another card is spent.

## Basis and disposition

- Frozen-pin candidate percentages from RULING-4510 are phi4-mini 82.02 per cent, mistral-7b 86.21 per cent and gemma-4-e4b 54.70 per cent. Board-reconstructed percentages from RULING-4513 are phi4-mini 79.79-80.56 per cent, mistral-7b 84.24-84.47 per cent and gemma-4-e4b 55.57-55.94 per cent. Both bases are reported; no board row is edited.
- Prompt-side rates are same-session paired diagnostics only. They are not board revisions, and the board's prompt rows remain untouched pending the operator's restatement decision.
- C13 remains FAIL_C13 / EXACTNESS_BLOCKED on 9/9 candidate rows across all three faces. Token streams match 18/18. The operator's waiver or answer-key re-stage remains required.
- Gate 6a is complete as a zero-card written read. Gate 6b, the answer-key proof package and the board restatement remain held for their required gates.
