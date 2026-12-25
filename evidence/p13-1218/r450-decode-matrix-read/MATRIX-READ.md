# R450 decode-matrix read

- Scope: zero-card source and artifact read. No build or card run was started before this read was banked. Product source remains at merged main `5708a002`; the record branch is `25aec63c`.
- Question 1: the current word-output projection reads a materialised full-width f32 table, not the packed weight, on every token. `harness/f32_logits.py:111` calls `_f32_weights`, whose quantized branch calls `mx.dequantize` with `dtype=mx.float32`; line 131 then evaluates `mx.matmul(hidden.astype(mx.float32), w32.T)`. The cached `w32` is therefore the operand read by the projection.
- Question 2: Mistral's `packed_read_tiles=667648` proves that 667,648 64×64 packed tiles passed through `affine_dequantize_tiled_64` in that process. `qmm.hip:1200` names the tile geometry and `qmm.hip:1208-1209` increments the counter by `grid.x * grid.y`. It does not prove that the word-output projection used packed weights: that projection multiplies the materialised `w32.T`. The counter is process-wide and cumulative, not a per-token or per-projection measurement.
- Question 3: the byte floors use the banked measured rate `556863422598.1176 B/s`, not the supplied `1790000000000 B/s`. Weights, scales, and biases are counted separately below. These are bandwidth floors, not measured candidate savings.

| Face | Packed weight bytes/token | Full f32 weight bytes/token | Scales + biases bytes/token | Full f32 floor ms/token | Packed + scales + biases floor ms/token |
|---|---:|---:|---:|---:|---:|
| phi4-mini, q8 | 614596608 | 2458386432 | 38412288 | 4.414702658203125 | 1.1726553935852053 |
| mistral-7b, q4 | 67108864 | 536870912 | 8388608 | 0.9640980000000001 | 0.13557628125 |

The full-minus-packed floor saving is 3.24204726461792 ms/token for Phi4 and 0.8285217187500001 ms/token for Mistral. The required savings from the stated shortfalls are 2.606683730673179 and 0.35091921702191975 ms/token respectively. Both candidates have positive headroom: 0.635363533944741 and 0.47760250172808035 ms/token.

- Candidate: one flag-gated packed word-output projection using the existing quantized holder weights. It is build-worthy on the byte-floor pricing. The output gate comes first; any stream or score move is a question for the operator, not a rounding note. The ordered paired arms must test the candidate rather than treating these floors as measured savings.
- Mistral arm status: the R449 Mistral arm is void for budget use because op coverage was out of band and it had zero steady repetitions. The candidate pricing above is a source-and-byte-floor read, not a replacement for that missing measurement.
