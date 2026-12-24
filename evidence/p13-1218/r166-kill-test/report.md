# R166 zero-card kill-test

STATUS=INERT_ON_CANDIDATE_BUILD; SHIPPABLE_WIN_POOL=EMPTY; BUILD=NONE; GPU_CARD_SECONDS=0; PRODUCT_CHANGE=NONE.

## Source identity

The R294 candidate and pull-request source blobs are identical: `17b7e495` and `ec9afe46` both name blob `414bb2cc5c6597c299af38c2a16a666c2e01fcc6` for `mlx/backend/rocm/flash_attention_wmma.hip`.

R166's applied product change at `d0535f54` changes the old host line `dw_max = retile ? 64 : (r159 ? 64 : 128)` to `dw_max = retile ? 64 : 128`. The candidate blob contains zero occurrences of `dw_max`, `r159`, or `sdpa_flash_wmma_smem_r159`; that branch is not a port target on this build.

## Allocation path and arithmetic

The candidate host allocator at `mlx/backend/rocm/flash_attention_wmma.hip:598-609` computes `DW=min(D,128)`, `Q_PAD=KV_PAD=DW+8`, `q_bytes=BM*Q_PAD*sizeof(uint16_t)`, `kv_bytes=BN*KV_PAD*sizeof(uint16_t)`, `mask_bytes=2304`, and returns `max(q_bytes,kv_bytes+mask_bytes)`.

At `BM=BN=64`, `D=128`: `DW=128`, `Q_PAD=KV_PAD=136`, `q_bytes=17408`, `kv_bytes=17408`, `kv_bytes+mask_bytes=19712`, returned allocation `19712` bytes. R166's requested `32768`-byte allocation is `13056` bytes above the value this path can return.

The kernel independently confirms the alias at `mlx/backend/rocm/flash_attention_wmma.hip:174-182`: `Q_sh` and `KV_sh` are the same `smem` address, with the mask after the padded KV tile. The R294 attempt 2 process log prints `dynamic_smem=19712` and `q_in_reg=1`, matching this source calculation.

## Conclusion

R166's host-allocation change is inert on the candidate build. It is not a deferred win and cannot be carried as a live shippable row. The shippable-win pool is empty; the attention family remains open with nine unbuilt members.
