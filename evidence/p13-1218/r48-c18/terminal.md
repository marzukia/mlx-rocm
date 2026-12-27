# R48 C18 cross-face terminal

- Attempt 1 preserved six load deaths with rc=1. Named cause: offline cached-revision resolution raised LocalEntryNotFoundError; raw per-arm death lines and session.log are banked.
- Attempt 2 completed all six arms rc=0 in 68 s. Every arm has job_form=PREFILL_ONLY_NO_GENERATED_TOKENS and path_gate=PASS. Exact arms have qmm:WMMA=224 plus qmm:QMV=448; pipe arms have gemm:pipe=224 plus dequant counters and qmm:QMV=448.
- Arm-specific CPU-f64 witnesses use mx.dequantize plus chunked mx.matmul, dtype=float64, device=Device(cpu, 0), chunk_size=8192. Each arm has its own hidden array, reference array, MD5, and provenance.
- Llama31 419 mean_abs: pipe 0.0007977076179782306, exact 0.0007976867850260476; pipe-minus-exact=+2.0832952183020073e-08.
- Llama31 977 mean_abs: pipe 0.0007862836705050754, exact 0.0007862962699116377; pipe-minus-exact=-1.2599406562226016e-08.
- Mistral 419 mean_abs: pipe 0.0005996047775160412, exact 0.0005996006479524474; pipe-minus-exact=+4.1295635938576325e-09.
- Every cross-face pair has fraction_abs_gt_1e-2=0.0. Cloudy R49 verdict: PHI4_SPECIFIC_NOT_ENGINE_PROPERTY; the pre-registered llama31 reversal branch fired and the operator ask is re-scoped per face.
- Phi4 context remains route-dependent: 419 exact/pipe mean_abs 0.05660729498283299/0.06546096856297538; 977 exact/pipe 0.1407482516579201/0.10216368153559285. Cloudy's contrast label is 17x.
- The no-card scale-path read and discriminating prediction are in scale-path-read.md. No speed claim, engine change, board, PR, merge, or option-1 build was made. Scopes 0.

Scope (Cloudy R53 acceptance): every error-versus-f64 number in this wave has a BF16-weight reference. MLX float64 dequantize returns values already rounded to the scale dtype; the witness is not true arithmetic. The accuracy ladder compares arithmetic paths, not distance from exact math. This scope applies to the 0.0566/0.0655 ladder and the 9.7–12.7x normalized contrast.
