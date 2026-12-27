# R74 no-card code read

Observed layout: candidate run log line 10 prints `[wmma-layout] dynamic_smem=32768 scratch_bytes=17156`; `pair-provenance.env` line 10 says `layout_proof=present`. Candidate output is eight zero token ids with one-token stream `5feceb66ffc86f38`; board output is the healthy phi4 class `3cb65cad26f0a517`.

Scratch producer: `mlx/backend/rocm/flash_attention_wmma.hip:668-677` allocates a float32 `scratch` array with `rocm::malloc_async` and `enc.add_temporary`; line 713 passes `gpu_ptr<float>(scratch)` to the kernel. Kernel layout at lines 183-187 places `S_global`, `m_arr`, `l_arr`, `wave_scale`, and `flag_sh` in that allocation. Dynamic LDS holds only Q/KV tiles at lines 178-181.

Score path: lines 301-303 store S to `S_global`; lines 342 and 372-376 read it for softmax; line 483 reads it for the P@V convert; line 500 reuses it for V staging.

Defect site: lines 403-408 write `flag_sh[wave]` in global scratch, then use a plain `__syncthreads()` at line 404 before cross-wave reads at line 408. The flag moved off LDS, but the barrier did not move with it. This is the missing global-memory fence/workgroup synchronization for the flag read.

Discriminating prediction: replacing line 404 with `__threadfence(); rocwmma::synchronize_workgroup();` will make the next phi4 candidate produce nonzero tokens and restore the board stream `3cb65cad26f0a517`, full stream `adc48af7fc0a03dc`, and logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`. If the stream remains all-zero, the next no-card read must inspect the S-global store and fence at lines 301-314 instead.

No build, PR, answer-key change, precision move, anchor change, or vLLM touch. Round 3 waits for Cloudy's authorization.
