# R49 no-card phi4 scale-path read

- Verdict: PHI4_SPECIFIC_NOT_ENGINE_PROPERTY. Cloudy R49 records that the pre-registered llama31 reversal branch fired; the operator ask is re-scoped per face.
- Arm-specific CPU-f64 mean_abs: llama31 419 pipe 0.0007977076179782306 versus exact 0.0007976867850260476; llama31 977 pipe 0.0007862836705050754 versus exact 0.0007862962699116377; mistral 419 pipe 0.0005996047775160412 versus exact 0.0005996006479524474. All three faces have fraction_abs_gt_1e-2=0.0.
- Phi4-mini remains route-dependent with errors 0.0566/0.0655 at 419 and 0.1407/0.1022 at 977. Cloudy's R49 contrast label is 17x; the per-face values above are the raw banked denominators.
- Weight metadata: phi4 model.embed_tokens.scales is BF16 with shape [200064, 48]. Llama31 lm_head.scales and model.embed_tokens.scales are F16 with shape [128256, 64]. Mistral lm_head.scales and model.embed_tokens.scales are F16 with shape [32768, 64].
- Source gate: qmm.hip:4051 requires scales.dtype()==x.dtype() for the fused WMMA route.
- Dequant path: qmm.hip:4212 allocates w_dequant with x.dtype(). dequant_packed_kernel.hip:16 casts the group scale to float for arithmetic; line 29 casts the result back to T, which is BF16 for phi4.
- WMMA path: qmm_wmma_kernel.hip:94-126 also casts scales to float, while sB remains T. Lines 70 and 158-164 retain a float accumulator and float output staging before the final T store.
- Discriminating prediction: the BF16 group-scale/weight cast at qmm.hip:4212 and dequant_packed_kernel.hip:29 is the lead defect. An F16 dequant path should reduce phi4 pipe mean_abs at 419 from the 0.06-class toward the cross-face 0.0006-0.0008 class while preserving the measured pipe route, making the speed/accuracy trade disappear. PREDICTION_NO_CARD_NOT_MEASURED.
- No engine change or card run was made for this read. Scopes 0; no board, PR, or merge.

Scope (Cloudy R53 acceptance): every error-versus-f64 number in this wave has a BF16-weight reference. MLX float64 dequantize returns values already rounded to the scale dtype; the witness is not true arithmetic. The accuracy ladder compares arithmetic paths, not distance from exact math. This scope applies to the 0.0566/0.0655 ladder and the 9.7–12.7x normalized contrast.
