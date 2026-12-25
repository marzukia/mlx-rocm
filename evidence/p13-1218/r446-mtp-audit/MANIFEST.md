# R446 MTP read-only audit

- Scope: read-only inspection of gauntlet model sidecars, `harness/mtp_draft.py`, and `harness/pins/llama-mtp-anchors-9070xt-1214.json` at merged main `5708a002`. No generation, build, answer-key row, gate change, anchor action, or PR head move.
- Payload: `MTP-AUDIT.json` contains the model-by-model sidecar inventory, tensor names, shapes, dtypes, module docstrings, and anchor coverage; `MTP-AUDIT.txt` is the printable terminal form.
- Finding: only `qwen35-4b` has `mtp_weights.pkl`; the other six gauntlet model dirs have no sidecar. The sidecar has 15 float32 tensors, including `mtp.fc.weight` shape `[2560, 5120]` and attention projection shapes `[8192, 2560]` and `[1024, 2560]`.
- Draft support: the module docstring names the Qwen 3.5 / 3.6 / 3.8 family and the module exposes the MTP draft, prefill, target-step, and generation functions.
- Anchor coverage: the anchors file has four rows, all for `Qwen3.5-4B`, covering `none`, `draft-mtp k=1`, `draft-mtp k=2`, and `draft-mtp k=3`. No other gauntlet face has a sidecar or anchor row.
- Scrub: copied paths and persona-like text use placeholders; numeric shapes, counts, and digests are unchanged.
- Payload hashes: `MD5SUMS` covers `MTP-AUDIT.json` and `MTP-AUDIT.txt`.
