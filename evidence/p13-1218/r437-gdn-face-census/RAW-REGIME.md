# R437 raw regime

- The census was generated from the installed model configs and the actual `mlx_lm` files identified by the import scan. No source file was edited or wired.
- Original config paths were `<HOME>/models/gemma-4-e4b-it-4bit/config.json`, `<HOME>/models/Nemotron-3.5-Bolt-E4B-4bit/config.json`, and `<HOME>/models/Qwen3.5-4B-4bit/config.json`. Their original MD5s are recorded in `MANIFEST.md`.
- Original registry and implementation paths were under `/var/tmp/r309-python/mlx_lm/models/`; the Qwen import path was `/var/tmp/r309-python/mlx_lm/models/qwen3_5.py`. The installed venv and lane-wired Qwen files had the same MD5 as that import copy.
- `CENSUS.json` is a generated, content-scrubbed census. `MANIFEST.md` records source provenance and MD5s. No raw measurement or speed result is included.
