# R16 parallel-decomposition no-card read

STATUS: SHIPPED_CONTROL_SOURCE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; PRICED_MEMBER_IDENTIFIED; AWAIT_CLOUDY_RULING.

## Provenance

- Source: `mlx/backend/rocm/flash_attention_wmma.hip` at branch head `185cde06bbe112d583885173deaa4fc09ee9b4a5`. The banked control environment has `MLX_ROCM_R159=1`, `MLX_ROCM_RETILE_ATTENTION=0`, and `MLX_ROCM_ATTENTION_KEY_TILE_128=0` at `evidence/p13-1218/r14-profile-clean/logs/control.env`.
- Trace inputs are `evidence/p13-1218/r149-attention/traces/shipped/shipped_kernel_trace.csv`, `evidence/p13-1218/r146-reference/`, and `evidence/p13-1218/r152-reference/`. No re-measurement was performed.

## Shipped geometry

- The host launch uses `BM=64`, `BN=64`, `WT=16`, `DW=64`, and `WARP_SIZE=32` on the traced RDNA path. The block is `(64/16)*32 = 128` threads. `wave = tid/32`; wave `w` owns rows `[w*16, w*16+16)` within the query block. Four waves cover 64 query rows.
- The fragments are rocWMMA 16x16x16 bf16-input/f32-accumulator tiles. For this path, `N_DCHUNKS=2`, `DW_TILES=4`, and `N_TILES=CHUNK_TILES=4`. Each wave issues `2*4*(4+4) = 64` independent WMMA matrix operations per 64-column K chunk: 32 QK operations and 32 PV operations. Four waves issue 256 operations per workgroup per chunk.
- The phi4 host grid is `24*ceil(978/64) = 384` workgroups. The banked trace has workgroup `128x1x1` and grid `3072x16x1`, which maps to 384 actual blocks. The requested LDS is Q `8192 B` plus K/P `8192 B` = `16384 B`; global scratch is `384*4096*4 = 6291456 B`.

## Reference trace geometry

- The banked reference kernel prefix is `flash_attn_ext_f16<128, 128, 16, 4, false, false, false, (ggml_type)1, (ggml_type)1>`. Its workgroup is `32x4x1` (128 threads). The phi4 trace grids are `7680x4x1` and `8192x4x1`, mapping to 240 and 256 actual blocks respectively; the llama32 trace grid is `8192x4x1`, also 256 actual blocks.
- Our banked WMMA row is `kernel_sdpa_flash_wmma<hip_bfloat16, true, 128, 64, 64, 64, false>` with workgroup `128x1x1` and grid `3072x16x1`, or 384 actual blocks. The reference rows are in `evidence/p13-1218/r146-reference/` and `evidence/p13-1218/r152-reference/`; our rows are in `evidence/p13-1218/r149-attention/traces/shipped/shipped_kernel_trace.csv`.
- The profiler `Grid_Size_X` is total threads along X, not a block count. Actual blocks are `(Grid_Size_X/Workgroup_Size_X)*(Grid_Size_Y/Workgroup_Size_Y)*(Grid_Size_Z/Workgroup_Size_Z)`. No reference internal wave mapping is inferred from the trace.

## Cheapest structural member

- Name: BM=128 with two serialized 64-row M chunks, preserving the 64-wide head-dim slice and the existing WMMA fragment form. This is a design member, not an existing launched configuration and not a build proposal.
- Required source sites are the Q-chunk selection and LDS formula at `flash_attention_wmma.hip:187-199` and `:830-836`, the S/PV loops at `:459-505` and `:706-730`, and the host grid/launch code at `:888-917` and `:1004-1073`. The implementation must serialize the M chunks and their S staging; no source change is made in this read.
- The request stays Q `8192 B` plus K/P `8192 B` = `16384 B`, and the block stays 128 threads. The phi4 grid falls from 384 to `24*ceil(978/128) = 192` workgroups. Each workgroup performs two M chunks, so it issues 512 WMMA operations per 64-column chunk instead of 256. The kernel launch count remains 31 and total FLOPs are unchanged.
- More waves at BM=64 cannot add a fifth 16-row wave without changing the fragment or row mapping. The earlier BM=32 member was refuted at R68. A different fragment form is not needed for this member.

## Pricing

- Banked inputs are R9's 27.72 ms over 31 WMMA launches, R154's 9.444851 ms over 64 reference launches, and R88's normalized work `0.363606822912 TFLOP/pass`; the causal-half model is `0.181803411456 TFLOP/pass`.
- The corresponding per-launch figures are 0.894193548 ms and 0.147575797 ms. Cross-implementation per-launch rates are context only because the decompositions differ; per-pass FLOP normalization is the pricing basis.
- Linear block-count scaling gives candidate time `27.72*(192/384) = 13.860 ms` and saving `13.860 ms`. Reference-rate parity gives a ceiling of `27.72-9.444851 = 18.275149 ms`. The clean R14 control gives a linear saving of `13.6105715 ms`, so the same >=8 ms conclusion holds.
- `PRICED_CEILING=13.860_MS >= 8_MS`; `MEASURED_CANDIDATE=NONE`; `ATTENTION_STATUS=NOT_CLOSED_PENDING_CLOUDY`.
- Falsification for any later authorized member: the request must remain at most 16384 B and the stream and logits must remain exact. A saving below 8 ms or any output move fails the member.
- Record note: Cloudy's quoted 2.6x fewer launches is not reproduced by the banked rows. The WMMA ratio is `64/31 = 2.064516`, while the total attention-class ratio is `95/64 = 1.484375` more launches for us. The exact rows govern this read.
