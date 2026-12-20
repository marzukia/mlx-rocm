# R99 zero-card clean-basis matrix paper

CLEAN BASIS: FIX weight unpack/dequant is NOT ~4.7 ms/pass; it is 0.033076 ms/pass versus REFERENCE quantize 2.891587 ms/pass, so the named suspect is broken.

STATUS: zero card, no build, no decode, no answer-key change, no vLLM change, no anchor change. Attention is parked; no fourth attention round and no build on the register-resident candidate.

BASIS: nine complete steady prefill passes per leg. Cold and warmup records, output-gate work outside the selected windows, and decode rows after the trace-derived boundary are excluded. The divisor is nine, derived from the nine selected trace windows, not the old 12-pass FIX or 10-pass REFERENCE divisors.

FIX boundary: largest inter-kernel gap, 666 prefill rows and 125 matrix launches per pass on every selected pass. REFERENCE boundary: first decode marker, 1143 prefill rows and 252 matrix launches per pass on every selected pass. Aggregate values below are total kernel time divided by nine; medians are retained in r99-analysis.json.

CLASS TOTALS: launches and milliseconds per clean prefill pass.
- matrix: FIX launches_per_pass=125.000000 gpu_ms_per_pass=67.462801; REFERENCE launches_per_pass=252.000000 gpu_ms_per_pass=60.684175; FIX_minus_REFERENCE_ms_per_pass=6.778625.
- weight_unpack_dequant: FIX launches_per_pass=1.000000 gpu_ms_per_pass=0.033076; REFERENCE launches_per_pass=252.000000 gpu_ms_per_pass=2.891587; FIX_minus_REFERENCE_ms_per_pass=-2.858511.
- copies_staging: FIX launches_per_pass=290.000000 gpu_ms_per_pass=6.339289; REFERENCE launches_per_pass=71.000000 gpu_ms_per_pass=0.624971; FIX_minus_REFERENCE_ms_per_pass=5.714318.
- normalisation_rope_small: FIX launches_per_pass=219.000000 gpu_ms_per_pass=5.713485; REFERENCE launches_per_pass=504.000000 gpu_ms_per_pass=11.486689; FIX_minus_REFERENCE_ms_per_pass=-5.773204.

MATRIX RATE PAIR: using the supplied 6.128312 TFLOP/pass work unit, FIX=90.839869 TFLOP/s and REFERENCE=100.986987 TFLOP/s; REFERENCE/FIX rate ratio=1.111703. This is a 1.11x gap, not 10x.

SHARED EXACT KERNEL: only __amd_rocclr_copyBuffer occurs on both clean sides. FIX launches_per_pass=2.0 gpu_ms_per_pass=0.015733 ms_per_launch=0.007867; REFERENCE launches_per_pass=7.0 gpu_ms_per_pass=0.016560 ms_per_launch=0.002366. The per-launch rate pair is FIX slower, but the total per-pass time is not.

SAME-WORK READ: the matrix rate pair uses the supplied common work unit. The shared copyBuffer row is the only exact shared-kernel rate pair. The other broad-class pairs are class-time comparisons, not claims of identical work.

REFERENCE-ABSENT EXACT CLASSES: these are exact-kernel absences, not proof that the reference omits the mathematical operation.
- attention_wmma: class=attention_parked launches_per_pass=31.000000 gpu_ms_per_pass=42.826647.
- copies_copy_g_byval: class=copies_staging launches_per_pass=94.000000 gpu_ms_per_pass=4.159382.
- copies_copy_gg_byval: class=copies_staging launches_per_pass=64.000000 gpu_ms_per_pass=1.217298.
- copies_copy_s: class=copies_staging launches_per_pass=64.000000 gpu_ms_per_pass=0.235165.
- copies_gather_rows_bf16: class=copies_staging launches_per_pass=2.000000 gpu_ms_per_pass=0.008796.
- copies_gather_rows_u32: class=copies_staging launches_per_pass=1.000000 gpu_ms_per_pass=0.007538.
- copies_slice_update: class=copies_staging launches_per_pass=63.000000 gpu_ms_per_pass=0.695376.
- matrix_cijk: class=matrix launches_per_pass=125.000000 gpu_ms_per_pass=67.462801.
- normalisation_rms_norm: class=normalisation_rope_small launches_per_pass=63.000000 gpu_ms_per_pass=1.486852.
- rope_freqs: class=normalisation_rope_small launches_per_pass=63.000000 gpu_ms_per_pass=0.535145.
- small_binary_add: class=normalisation_rope_small launches_per_pass=62.000000 gpu_ms_per_pass=1.261264.
- small_fused_sigmoid_multiply: class=normalisation_rope_small launches_per_pass=31.000000 gpu_ms_per_pass=2.430225.
- weight_affine_dequantize_packed: class=weight_unpack_dequant launches_per_pass=1.000000 gpu_ms_per_pass=0.033076.

CANDIDATE: layout-fused staging path. Mechanism: fuse copy_g_byval, copy_gg_byval, copy_s, and slice_update_op_kernel into their matrix consumers by reading the existing strided BF16 source directly. The values, dtypes, and accumulation order stay unchanged.

CANDIDATE ARITHMETIC: the four selected families remove 285 launches and 6.307222 ms/pass gross. FIX copies/staging falls from 6.339289 to 0.032067 ms/pass; REFERENCE copies/staging is 0.624971 ms/pass. Inclusive matrix-plus-staging moves from 73.770023 to 67.494867 ms/pass versus REFERENCE 61.309146 ms/pass, leaving 6.185721 ms/pass. Under the simpler matrix-attribution assumption, the predicted matrix value is 61.155579 ms/pass and the residual against the clean REFERENCE matrix value is 0.471403 ms/pass; that attribution is not a measurement.

WALL PREDICTION: the fixed wall is 154.780886 ms and the gate is 127.223153 ms, so the required reduction is 27.557733 ms. Gross serialized removal predicts 148.473664 ms and leaves 21.250511 ms to the gate. Net copies/staging-gap removal predicts 149.066568 ms and leaves 21.843415 ms. The candidate alone does not clear the gate; the honest remainder is named, not hidden.

BIT-EXACTNESS PLAN: run a same-session unchanged-code control and require identical token streams and logits digests before any speed sentence. Preserve BF16 inputs, accumulation, and rounding. Any output move is C13 and voids the gain.

CHEAPEST TEST: this paper costs 0 card minutes. If ordered, budget one build plus one paired run at 4 card minutes: 179 s + 22 s = 201 s, rounded up to 240 s. Bit-exact control is first. No build has started.

PARKED ATTENTION CONTEXT: FIX 42.826647 ms/pass versus REFERENCE 9.413508 ms/pass on the same clean basis; context only, not a fourth attention round.
