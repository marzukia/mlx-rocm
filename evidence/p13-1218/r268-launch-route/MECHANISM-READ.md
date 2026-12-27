# Three-part mechanism read

1. Memory-clear action
- Toggled call site: `scripts/p7_overlay.py:52-53` reads `MLX_ROCM_PREFILL_CACHE_RELEASE` and calls `mx.clear_cache()` when the value is not `"0"`.
- Python binding: `python/src/memory.cpp:149-151` binds `"clear_cache"` to `&mx::clear_cache`.
- Compiled action: `mlx/backend/rocm/allocator.cpp:1059-1061` clears `buffer_cache_`; `:1151-1152` forwards `clear_cache()` to `rocm::allocator().clear_cache()`.
- Board setting: `evidence/p13-1218/reading_board.py:94` sets `MLX_ROCM_PREFILL_CACHE_RELEASE` to `"0"`; `scripts/r267_probe.py:68-69` substitutes `os.environ["R264_RELEASE"]`.

2. Release knob at call time
- `scripts/p7_overlay.py:52`: `if os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE", "1") != "0":`.
- `scripts/p7_overlay.py:53`: `mx.clear_cache()`.
- `scripts/r267_probe.py:69`: `os.environ["MLX_ROCM_PREFILL_CACHE_RELEASE"] = os.environ["R264_RELEASE"]`.
- `R264_RELEASE="0"` makes the branch false; `R264_RELEASE="1"` makes it true.

3. Candidate package root
- `/var/tmp/r230-lane/python/mlx_lm`: absent.
- Candidate generator import: `<HOME>/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/generate.py`, MD5 `b6d0fc6763a7cabedff830e8ea7ab1e7`; candidate-root file `/var/tmp/r230-lane/python/mlx_lm/generate.py`: absent.
- Candidate cache import: `<HOME>/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/models/cache.py`, MD5 `b42ec192015b9ec61f8645eed49922f7`; candidate-root file `/var/tmp/r230-lane/python/mlx_lm/models/cache.py`: absent.
- Base generator import: `<HOME>/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/generate.py`, MD5 `b6d0fc6763a7cabedff830e8ea7ab1e7`.
- Base cache import: `<HOME>/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/models/cache.py`, MD5 `b42ec192015b9ec61f8645eed49922f7`.
- Candidate library: `/var/tmp/r230-lane/python/mlx/lib/libmlx.so`, MD5 `2c9dfd4e5611b5defd39e3d745d4c95d`.
- Base library: `<HOME>/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so`, MD5 `7f741814096164ab1883328c11882965`.
- Import result: both arms resolve `mlx_lm.generate` and `mlx_lm.models.cache` to the same `<HOME>` files; the candidate root has no `mlx_lm` directory.
