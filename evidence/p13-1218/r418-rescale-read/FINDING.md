# Unconditional accumulator rescale — zero-card source read
- Source: mlx/backend/rocm/flash_attention_wmma.hip at 2614117e101a6b4689c145fd4ba2f52808802af5; no build, no GPU, no stage timer.
- Rescale is inside the K/V block loop. At D=128 it executes four batches per chunk: two wp iterations times two b iterations.
- Per workgroup per chunk at D=128: 32 WMMA tile stores, 32 WMMA tile loads, 8,192 scalar multiplies, and 12 workgroup barriers; each batch has three barriers.
- scale_old is per-row state in registers. m_reg, l_reg, and scale_reg are row-owned by the lane that owns the row; the rescale reads scale_reg directly and uses no shared or global workgroup flag.
- The first chunk initializes scale_old to zero because old_m starts at -1e30f; later chunks take the identity path when new_m equals old_m. The comment's identity case is real, but the first-chunk value is zero, not one.
- Prediction: 9.33 to 10.67 ms per pass, CEILING_NOT_A_SAVING. The estimate multiplies the record's 6.22 to 7.11 ms V-stage band by the 12/8 barrier ratio; it is not a measurement and moves no bytes.
- Falsifiable target: a row-wise identity skip must recover at least 2 ms without the stage timer to remain build-worthy. This read authorizes no build.
