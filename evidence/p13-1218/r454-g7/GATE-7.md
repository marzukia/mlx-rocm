# R454 Gate 7 zero-card first-call read

- Status: ZERO-CARD COMPLETE at record base `79a23aa678717400cfc850c91369e5e4c51fe0f8`. Thirteen banked logs were read; no new GPU process, build, card, answer-key re-pin, board edit, PR, merge, deploy, history rewrite, or vLLM change was made.
- Scope: ten Gate 6c-R gemma logs and three G5b-4 phi4 packed-prefill logs. Raw originals remain in the source banks; `FIRST-CALL.json` contains per-process line references and source digests.
- Mode labels are descriptive cluster splits only, not new gate thresholds.

## Finding

- **Pinned-recipe Gemma (6c-R): NO recorded first-call predictor.** All ten first math-library calls have the same line 3 record, `B-LPXDBG-CALL flag=0 packed_word_output=0 hidden_shape=(1, 982, 2560)`. None has a `[gemm-decide]` line; every result says `not_logged_rocblas_recipe_pinned`. No dequantise-cache state or memory-pool setup is recorded before the first rep.
- The sole slow Gemma process, `full-off/rep0`, has steady prefill `395.895066 ms`; the four fast full-off processes are `333.880909`, `333.982491`, `334.517754`, and `334.575182 ms`. Their first-call records are the same. The five hybrid processes are `338.101028–340.720548 ms`, also without a first-call predictor.
- Final allocator counters are not first-call evidence and do not separate the modes: every full-off log has `malloc_failures=1`; hybrid has one `0` and four `1`, including fast processes. No causal claim is made from the final counters.
- **G5b-4 phi4 positive control:** the first process-wide math probe at line 7 is identical in all three logs (`algo=54c20100000000000000000000000000`). The first timed prefill dispatch at lines 240–241 is different: pair0 records `path=pin_first algo=c3420200000000000000000000000000` and is fast (`209.116880 ms` median); pairs 1 and 2 record `algo=b9420200000000000000000000000000` and are slow (`625.294181` and `624.158421 ms`). The predicting field is the `algo` blob on the first `M=200064 N=978 K=3072` decision.
- Final dequantise-cache statistics are identical across the three phi4 logs, so they do not explain the split.

## Disposition

- For the pinned-recipe Gemma instrument, the answer is **NO: the slow mode is not visible at or before the first call in the recorded fields**. The ordered disposition is `MODE_NOT_PROCESS_START_DETERMINED_FROM_THESE_LOGS`. The measurement rule is **median of at least five processes per row, with the mode rate named**; no further Gemma prefill card is ordered at this resolution.
- The phi4 logs are a separate positive control: when the algorithm blob is logged, that field predicts the mode. This does not supply a missing predictor in the 6c-R bank.
- The 0/5 hybrid versus 1/5 full-off slow-mode asymmetry is retained as a lead with Fisher exact two-sided p=1.000; no processes are chased.
- C13 remains `FAIL_C13 / EXACTNESS_BLOCKED`. The answer-key proof package and board restatement remain held for their required gates.
