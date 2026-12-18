# FBANK terminal (12-18, the B bank-check): the FAPHASE attention phase split at the prefill shape, the current build (db23de31)

The probe: the phi4 attention at the real prefill shape (qL=978, kL=978, H=24, Hk=8, D=128), the FA_PROFILE mechanism (flash_attention_wmma.hip:734-741: the dbg buffer 4096 floats, pmode=3), 8 warm + 8 probe + med3, the db23de31 wheel (the A2 instrument on). The 13 banked FAPHASE lines are IDENTICAL across launches (the accumulation is stable on this run - the section-7 caveat "flat stretches" did not manifest; the relative split is informative, the absolute is not, the caveat rides on the use).

## The phase-to-column mapping (the source: flash_attention_wmma.hip:152-156, the dbg[128+ph] index; the printf at :630-634 prints the 10 columns in phase order 0-9)
| column | phase (the source name) | cycles | % of total |
|---|---|---|---|
| 0 | Q+K stage | 7,725 | 0.05% |
| 1 | S GEMM | 2,989,579 | 21.26% |
| 2 | S store + flush | 395,944 | 2.82% |
| 3 | softmax | 2,819,301 | 20.05% |
| 4 | rescale | 1,514,065 | 10.77% |
| 5 | P convert | 1,342,045 | 9.55% |
| 6 | V stage | 4,291,783 | 30.52% |
| 7 | O GEMM | 59,486 | 0.42% |
| 8 | block sync | 0 | 0.00% |
| 9 | finalize | 640,790 | 4.56% |
| - | TOTAL | 14,060,718 | 100% |

## The relative split (the datum)
- The PV-accumulation class (the 12-17 candidate-3 class: the V stage + the O GEMM) = 30.52% + 0.42% = 30.94% of the kernel (the 12-17 fa1459c data was ~49%: the phase mix moved with the 12-18 attention work - the V stage is now the single largest phase at 30.52%).
- The QK-attention class (the S GEMM + the softmax + the rescale + the P convert) = 21.26 + 20.05 + 10.77 + 9.55 = 61.63%.
- The staging/finalize (the Q+K stage + the S store + the block sync + the finalize) = 0.05 + 2.82 + 0.00 + 4.56 = 7.43%.
- The attention wall (the med3, the section-7 caveat on the absolute): see the fbank.out ATTN-WALL line.

The lever reading (sizing only, no build): the V stage (30.52%) is the single largest phase - the PV-accumulation class is the attack surface; the S GEMM (21.26%) + the softmax (20.05%) are the next classes. The O GEMM (0.42%) is negligible (the f32 accumulation is in the V stage / the rescale class on this kernel).
