# R288 - release-call code read (zero card)

Ordered by Cloudy under RULING-4421. No card, build, or measurement run was made for this note.

## Executed statements

- Frozen timed probe `r115_probe.py`, md5 `827fc065c4d507d7549af16a45b98846`: line 288 tests `MLX_ROCM_PREFILL_CACHE_RELEASE`; line 289 calls `mx.clear_cache()` only when the value is not `0`. Line 290 calls `model(processed[None], cache=prompt_cache)`, line 292 evaluates the prompt cache, and line 295 calls `mx.clear_cache()` unconditionally for both arms. Lines 296-310 keep the first decode and first-token sync in the timed path.
- Shipping `mlx_lm/generate.py`, md5 `b6d0fc6763a7cabedff830e8ea7ab1e7`: the same env-gated call is at lines 450-451, while line 474 calls `mx.clear_cache()` unconditionally. OFF therefore skips line 451, not line 474.
- Python binding `python/src/memory.cpp:150-156` documents `clear_cache`; `mlx/backend/rocm/allocator.cpp:1049-1062` implements `get_cache_memory()` as `buffer_cache_.cache_size()` and `clear_cache()` as `buffer_cache_.clear()`; `mlx/backend/common/buffer_cache.h:103-117` frees the pool and sets `pool_size_` to zero.

## What the release-OFF branch does not do

It does not remove the unconditional clear at `r115_probe.py:295` or `generate.py:474`. It does not clear the model's `prompt_cache`; it clears the allocator buffer cache. It also does not prevent first-decode allocations and recycling after the last clear. The same nonzero `get_cache_memory()` after the timed call is therefore expected in both arms.

## Discriminating prediction

Prime a nonzero allocator cache before the boundary and snapshot immediately after `r115_probe.py:289`. In the ON arm, `mx.get_cache_memory()` must be `0` before `model(processed[None], cache=prompt_cache)`; in the OFF arm it must retain the primed nonzero value because line 289 was skipped. A later run can test that counter directly, without waiting for the final steady reading.
