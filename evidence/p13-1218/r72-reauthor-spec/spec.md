# R72 re-author spec - zero-card text before build

Status: ZERO_CARD_SPEC. Cloudy requested this spec before any R72 build. No R72 build, GPU run, PR, answer-key change, precision move, anchor change, vLLM touch, or decode is authorized by this document.

## Evidence and named byte targets

- Source: the Cloudy-accepted R75 confirmation inventory in evidence/p13-1218/r75-confirmation/. The confirmation arm completed rc=0 with no death; it is a byte inventory, not a death-rate measurement.
- Observed board peak: 15,412,675,584 B. Observed full-width dequant cache peak: 8,707,375,104 B. Packed tensor-data size: 4,077,395,968 B. The full-width weight set is the dominant recorded term.
- Target: remove per-tensor full-width residency for the over-bound set and consume packed weights through 64x64 tiled dequantisation. Retain packed tensor data at 4,077,395,968 B. Expected full-width resident cache after the change: 0 B and 0 entries.
- Tile proof required: 2,048 B packed input and 8,192 B F16 output per 64x64 tile; one tile has 10,240 B of transient input plus output. The final kernel buffer count must be printed, not assumed.

## Predicted peak

- Conditional prediction: 15,412,675,584 - 8,707,375,104 + 4,077,395,968 + 10,240 = 10,782,706,688 B. This assumes the observed non-cache and residual components stay unchanged and counts one tile transient.
- Independent-maxima upper bound: 10,916,977,736 B, using the largest observed non-cache and residual values separately. Neither figure is a measured R72 result or a final-buffer claim.

## Re-author scope

- Re-base the packed-read staging design on the rolled-back board base after Cloudy rules. Do not carry the R68 launcher knob or the R71/R74 attention scratch changes into R72.
- Starting source references from the R67 design are mlx/backend/rocm/quantized/qmm.hip:868-879, :4280-4284, :4324-4325, and :4354-4367; re-resolve the exact sites on the board base before applying the change.
- Print per-rep packed bytes, full-width cache bytes, scratch bytes, non-cache active bytes, peak bytes, card total bytes, cache_bytes_peak, and packed model file bytes. A fixed scratch pool is not carried forward without Cloudy approval.

## Acceptance gates

- G0 build: print START/DONE, wheel version, and .so MD5; use one directory per attempt and a manifest with no self-entries. Cloudy sets the build cap before release.
- G1 output: require bit-exact token stream and logits against the same-session board. Any move fails the build gate and scores no wall.
- G2 RAM proof: print before/after cache_bytes_peak and packed model file bytes for every arm. Require candidate full-width cache 0 B and 0 entries, packed tensor data unchanged at 4,077,395,968 B, and the tile proof above. Missing proof means FLAG_ABSENT and no verdict.
- G3 death-rate protocol: run mistral-7b and llama31-8b with phi4-mini as the fits-inside control. Use at least 4 fresh processes per arm and 10 reps per process, with a same-session board control. Print board and candidate death rates as both failed processes / processes and failed reps / total reps.
- G3 reads: PACKED_READ_CLASS_DELETE requires zero candidate allocation failures over at least 4 x 10 reps while the board has a failure. NO_MEASURED_DEATH_RATE_WIN applies when both arms have zero failures or the rates do not separate. Any candidate allocation failure is FAIL_DEATH_RATE_GATE and scores no wall.
- G4 wall: only after G1-G3 pass, use matched positions, same-session paired controls, both bars, and the 5.45 ms NEUTRAL band. Report wall gaps in ms and percent as context; no percentage is claimed without the analyzer output.
- G5 final proof: print the final kernel buffer count and tile geometry. Any full-width resident cache entry, nonzero full-width cache byte count, or missing tile proof means FLAG_ABSENT.
- G6 record: bank per-arm rc, digests, actual elapsed time, and the terminal. No PR, answer-key change, precision move, anchor change, vLLM touch, or decode.

## Build hold

R72 remains build-held until Cloudy rules on this spec. R74b is a separate authorized single-variable test and does not release R72.
