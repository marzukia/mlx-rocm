# Dependency source read — RULING-4392 ordered zero-card bank

Captured installed files: `installed-generate.py` MD5 `b6d0fc6763a7cabedff830e8ea7ab1e7`; `installed-cache.py` MD5 `b42ec192015b9ec61f8645eed49922f7`. No card was consumed.

## Matching-version result

- Matching upstream baseline: `ml-explore/mlx-lm` tag `v0.32.2`, commit `93e6d4a6447b3080861985947f0820e76fcb957d`.
- `models/cache.py` is byte-identical between the captured installed file and upstream v0.32.2; both MD5 `b42ec192015b9ec61f8645eed49922f7`.
- `generate.py` differs only by `import os` and the 10-line `P7-MLX-ROCM-PREFILL-CACHE-RELEASE` gate immediately before `_model_call` in the prefill chunk loop. The installed file has one additional `mx.clear_cache()` call relative to upstream v0.32.2.
- Upstream v0.32.2 already calls `mx.clear_cache()` after each prefill chunk at `generate.py:463` and every 256 generated tokens at `generate.py:480`. The corresponding captured installed lines are `:474` and `:491`; REL-OFF does not remove those calls.
- Therefore the RULING-4391 `+11.1050 ms` contrast remains the cost of the additional lane-gated pre-boundary release, not the whole cache-release behavior already present upstream.

## Current-main cross-check

- Current upstream main was read at commit `bd0c171d51c5791b9640688ae23b915cf3fdf4b5`; its `generate.py` MD5 is `9a3add40530d4f9d4d4a9053505157b2` and it contains six `clear_cache` occurrences, including the chunk-end call at `:474` and decode call at `:491`.
- This current-main read does not support the RULING-4392 statement that upstream main has zero `clear_cache` occurrences. The matching v0.32.2 read also has six occurrences.
- The last-position difference between the captured installed file and current main (`prev_tokens = y[:-1] if logits_processors else None` and the `num_draft > 0` condition) is present in current main but absent from both the captured installed file and upstream v0.32.2. It is upstream version drift, not a second installed-file edit proved by the matching-version diff.
- Peer ruling requested: correct or confirm the zero-occurrence statement without changing the measured `RELEASE_ATTRIBUTED` result.

## Provenance control

- The captured Python surface remains unversioned in the lane repository. This bank records the installed surface and the exact upstream comparison; it does not claim that the provenance defect is fixed.
- The shipped Python surface must still live in the repository or be pinned to a pristine upstream version plus a named patch, and each graded run must print the installed generator MD5.
