# R439 GDN dependency-patch manifest

- Document: `lane/GDN-DEPENDENCY-PATCH.md`, MD5 `ae20a24402cbf86cc73759eb54ccdf04`.
- Source comparison: `lane/gated_delta.py.orig` MD5 `bbe8bf851dabf5815f56583ec8c90c6f` against `lane/gated_delta.py.wired` MD5 `9a4481882df52bab06b7d2140723018c`; `lane/qwen3_5.py.orig` MD5 `d7b03b6ccfcb25458eed7a5884f04761` against `lane/qwen3_5.py.wired` MD5 `af0ae3b9ec1d6efab05edaabd22ef1cb`.
- Install paths recorded in the document: `/var/tmp/r309-python/mlx_lm/models/gated_delta.py`, `<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx_lm/models/gated_delta.py`, and `/var/tmp/r309-python/mlx_lm/models/qwen3_5.py`.
- The document records the exact fused-call condition and the Qwen projection diff. No engine file or venv file was edited, no build ran, and no PR head moved.
