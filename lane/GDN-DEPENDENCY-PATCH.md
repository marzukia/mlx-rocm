# GDN dependency patch

- Scope: file-only documentation. No engine edit, no venv write, and no PR head move.
- `lane/gated_delta.py.orig`: before MD5 `bbe8bf851dabf5815f56583ec8c90c6f`.
- `lane/gated_delta.py.wired`: after MD5 `9a4481882df52bab06b7d2140723018c`.
- Installed dispatch copies with the after MD5: `/var/tmp/r309-python/mlx_lm/models/gated_delta.py` and `<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx_lm/models/gated_delta.py`.
- `lane/qwen3_5.py.orig`: before MD5 `d7b03b6ccfcb25458eed7a5884f04761`.
- `lane/qwen3_5.py.wired`: after MD5 `af0ae3b9ec1d6efab05edaabd22ef1cb`.
- Actual Qwen import copy `/var/tmp/r309-python/mlx_lm/models/qwen3_5.py`, the installed venv copy, and `lane/qwen3_5.py.wired` all have the after MD5.

## Gated-delta diff

The wired dispatch file adds a fused chunked-scan branch before the existing fallback paths. The fused call fires only when `use_kernel` is true, `MLX_GDN_FUSE_MODEL` is not `0`, `mx.default_device()` is `mx.gpu`, `mask is None`, `g.ndim == 3`, `k.shape[-1] == 128`, `v.shape[-1] == 128`, `state.dtype == mx.float32`, and `hasattr(mx.fast, "gated_delta_update")`. It then returns `mx.fast.gated_delta_update(q, k, v, g, beta, initial_state=state)`. Other inputs retain the existing custom-kernel or operation fallback.

## Qwen3_5 pair diff

The wired Qwen file adds a lazily built fused `in_proj` weight and replaces four projection GEMMs with one merged GEMM. The four original Linear layers remain for weight loading. The merged path is not bit-exact against the four-GEMM path because the tiling differs; the original weights are retained.

## Dependency state

The dependency patch is not included in PR #21. A merge alone does not carry it, so the fused kernel is unreachable unless the patched model-reading dependency travels with the record. The qwen35 gain belongs to the engine plus the patched dependency together.
