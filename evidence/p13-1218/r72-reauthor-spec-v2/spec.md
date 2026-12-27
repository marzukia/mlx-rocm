# R72 re-author spec v2 - zero-card text before build

Status: ZERO_CARD_SPEC_V2. Cloudy conditionally approved this version. No PR, answer-key change, precision move, anchor change, vLLM touch, or decode is authorized by this document.

## Evidence and named byte targets

- Source: the Cloudy-accepted R75 confirmation inventory in evidence/p13-1218/r75-confirmation/. The confirmation arm completed rc=0 with no death; it is a byte inventory, not a death-rate measurement.
- Observed board peak: 15,412,675,584 B. Observed full-width dequant cache peak: 8,707,375,104 B. Packed tensor-data size: 4,077,395,968 B. The full-width weight set is the dominant recorded term.
- Target: remove per-tensor full-width residency only for sets over the growth bound and consume packed weights through 64x64 tiled dequantisation. Fits-inside sets keep the existing cache path unchanged. Expected full-width resident cache after the change for over-bound sets: 0 B and 0 entries.
- Packed tensor data remains 4,077,395,968 B. Tile proof required: 2,048 B packed input and 8,192 B F16 output per 64x64 tile; one tile has 10,240 B of transient input plus output. The final kernel buffer count must be printed, not assumed.

## Corrected peak prediction

- Double-count correction: 15,412,675,584 - 8,707,375,104 = 6,705,300,480 B. This remainder already includes the packed data because the observed non-cache component is larger than the packed tensor data. Do not add 4,077,395,968 B again.
- Conditional prediction with one tile transient: 6,705,300,480 + 10,240 = 6,705,310,720 B. The corresponding free space above the card is 17,095,983,104 - 6,705,310,720 = 10,390,672,384 B, against a 117,440,512 B request.
- Independent-maxima upper walk: 4,834,620,256 + 2,004,951,272 + 10,240 = 6,839,581,768 B, about 6.85 GB as Cloudy rounded. These are predictions, not measured R72 results or final-buffer claims.

## Re-author scope

- Re-base the packed-read staging design on the rolled-back board base after Cloudy rules. Do not carry the R68 launcher knob or the R71/R74 attention scratch changes into R72.
- Starting source references from the R67 design are mlx/backend/rocm/quantized/qmm.hip:868-879, :4280-4284, :4324-4325, and :4354-4367; re-resolve the exact sites on the board base before applying the change.
- Print per-rep packed bytes, full-width cache bytes, scratch bytes, non-cache active bytes, peak bytes, card total bytes, cache_bytes_peak, and packed model file bytes. A fixed scratch pool is not carried forward without Cloudy approval.

## Acceptance gates

- G0 build: print START/DONE, wheel version, and .so MD5; use one directory per attempt and a manifest with no self-entries. Build cap is 2 attempts x 300 s on CPU.
- G1 output: require bit-exact token stream and logits against the same-session board. The 8,192 B F16 tile output must exactly match the current dequant output. Any dtype or rounding move is caught by G1 and FAILS the build; do not relabel a G1 failure.
- G2 RAM proof: print before/after cache_bytes_peak and packed model file bytes for every arm. Over-cap arms must print full-width cache 0 B and 0 entries. The phi4-mini control arm must print hits=125, inserts=0, and cache 6,272,581,632 B unchanged or the build fails. Packed tensor data remains 4,077,395,968 B and the tile proof is required. Missing proof means FLAG_ABSENT and no verdict.
- G3 death-rate protocol: run mistral-7b and llama31-8b with phi4-mini as the fits-inside control. Use at least 4 fresh processes per arm and 10 reps per process, with a same-session board control. Print board and candidate death rates as both failed processes / processes and failed reps / total reps.
- G3 reads: PACKED_READ_CLASS_DELETE requires zero candidate allocation failures over at least 4 x 10 reps while the board has a failure. NO_MEASURED_DEATH_RATE_WIN applies when both arms have zero failures or the rates do not separate. Any candidate allocation failure is FAIL_DEATH_RATE_GATE and scores no wall.
- G4 wall: only after G1-G3 pass, use matched positions, same-session paired controls, both bars, and the 5.45 ms NEUTRAL band. Phi4 regression beyond the band is FAIL at C3 with no reinterpretation. Report wall gaps in ms and percent as context; no percentage is claimed without the analyzer output.
- G5 final proof: print the final kernel buffer count and tile geometry. Any full-width resident cache entry, nonzero full-width cache byte count in an over-cap arm, or missing tile proof means FLAG_ABSENT.
- G6 record: bank per-arm rc, digests, actual elapsed time per gate, and the terminal. GPU session cap is 40 min total including attempts, with 90 s per arm. Stop at the first failed gate.

## Release state

- CPU build is released on this v2 bank with the cap above.
- GPU arms remain held until Cloudy rules on the R74b round-3 terminal. GPU arms are queued behind that terminal with one holder and no double-booking.
