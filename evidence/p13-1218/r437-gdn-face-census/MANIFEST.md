# R437 GDN face census manifest

- Census body: `CENSUS.json`.
- Scope: file-only inspection of the installed `mlx_lm` files and model configs. No files were edited or wired, no build ran, and no speed measurement was made.
- Import proof: the import scan resolved both Gemma model dirs to `mlx_lm.models.gemma4`, with implementation file `/var/tmp/r309-python/mlx_lm/models/gemma4_text.py`. Qwen3_5 resolved to `/var/tmp/r309-python/mlx_lm/models/qwen3_5.py`, a dependency copy.
- Gemma config MD5: `d2997ad548ea50133f654891b8e1d555`; Nemotron config MD5: `3fdd5716f6b9407c4400bc87063836df`; Qwen config MD5: `a75ad13a77825155318b6335d0fa1dc1`.
- Actual registry file MD5: `64447eb1c46ef6a24e99cb1bd4f5daca`; actual Gemma text implementation MD5: `738af526872af42b5f1e39f991394be4`.
- Actual Qwen import MD5: `af0ae3b9ec1d6efab05edaabd22ef1cb`. The installed venv file and `/var/tmp/r309-lane/lane/qwen3_5.py.wired` have the same MD5; the import path itself is the dependency copy, not the lane-wired path.
- Gated-delta dispatch file: `/var/tmp/r309-python/mlx_lm/models/gated_delta.py`, MD5 `9a4481882df52bab06b7d2140723018c`.
- `CENSUS.json` records the exact field names, layer counts, source-field presence, import paths, and per-file MD5s. No speed sentence is present.
- Acceptance body: `RULING.md`.
