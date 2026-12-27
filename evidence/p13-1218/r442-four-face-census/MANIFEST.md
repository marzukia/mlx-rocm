# R442 four-face census manifest

- Payload: `CENSUS.json`, schema `r442-four-face-census-v1`; `MD5SUMS` covers the payload.
- Scope: file-only census of the four faces missing from R437: `phi4-mini`, `llama31-8b`, `llama32-3b`, and `mistral-7b`. No edits, build, model load, or speed measurement.
- Source environment: the graded `PYTHONPATH` is recorded in the payload with the operator home scrubbed to `<HOME>`.
- Content requirement: every row carries `registry_module`, `registry_file`, `registry_file_md5`, and the complete `layer_types` list; no row is sha-only.
- Derivation: the four configs omit `layer_types`. The Phi3 row records the explicit full-attention derivation from `phi3.py:133-169`; the Llama and Mistral rows record the registry `ModelArgs` default at `llama.py:41-42`.
- Result: all four rows contain zero recurrent-GDN layers; this census does not alter the earlier R437 artifact or any graded verdict.
