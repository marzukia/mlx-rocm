# RULING-4981 — run 4979 salvage continuation review

VERDICT: HELD with findings. The continuation card is accepted as a structural source map; causality and the merge gate remain UNJUDGED/HOLD.

Sources: card branch `review/r4982-structural-path-map` at `467a97b84a98b6053f9bfa66cd690c057e490791`, with matching hosted and bare-mirror readbacks. Run record 4982 is completed and pushed. Salvage `fleetwork-salvage/4979` at `3f2942585e9a52c9eb98e1ff871f6b468b773dcf` and original branch `review/r4979-matrix-quantized-decode` at `2f6a74fe47d9b85f2bfdb3f1e4e2daed96b48fc2` are preserved.

## Findings

- The card ranks full-weight dequantisation/materialisation before GEMM as highest expected decode impact, inferred; kernel selection and packed-data movement second, inferred; staging, cache/scratch and library algorithm selection third, potentially amplifying; occupancy and exact reference configuration fourth and unresolved. It supplies no new decode measurement or same-harness end-to-end denominator and assigns no causal close.
- The card confirms that salvage was preserved and the existing branch was not overwritten. Candidate and rollback are comparison points, not ancestors of the record. Selected ROCm quantized/GEMM C++ paths are unchanged; the candidate changes only `harness/f32_logits.py`, and rollback changes only `evidence/p13-1218/r4948/test_r4948_finalize.py`.
- Identifier hits after review: `0`. Line-wrap and diff whitespace checks pass. Both the card commit and its provenance update have zero CI check runs. Open PR #23 remains unchanged at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`.
- Ruff check, Ruff format check, and targeted tests are all `NOT RUN` because the changes are Markdown-only. They are not passes. The run worktree retains untracked `.tmp/clean-stop`, which is control-plane scratch.

## Required next work

Jimmy must use the card to select a structural lever and run a same-harness A/B with raw reference and arm payloads, code and library fingerprints, and targeted tests in a provisioned pytest environment. No merge or deploy until the decode and exactness gates pass.
