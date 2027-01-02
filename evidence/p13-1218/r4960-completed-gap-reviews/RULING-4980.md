# RULING-4980 — completed focused gap-analysis reviews

VERDICT: HELD with findings. Both source maps are accepted as structural hypotheses; causality and the merge gate remain UNJUDGED/HOLD.

Sources: matrix card branch `review/r4980-structural-path-map` at `273a7daa3e6d02d10f491a37bfe824e2b5f51886` and attention card branch `card/4981-structural-path-map-432cc904` at `d0153dbe04358dc5f8c5be966b024bfa6540ca8a`, with matching hosted and bare-mirror readbacks. Run records 4980 and 4981 are completed and pushed. Original card heads `fa229cb9fb032fe28a7ece3544743e314b5ff142` and `efc09ccd6802b79091ae5ba916193b5d9406bf75`, and attention parent `ba92a27e0915ba689037d7884858c23892e61256`, are preserved.

## Findings

- The matrix card ranks packed QMV versus materialized dequant+GEMM as high inferred impact, eligibility fallback and M=18 canonicalization as high inferred impact, launch/occupancy and stream-k partitioning as medium inferred impact, activation quantization/staging as unjudged, and dequant cache/scratch and GEMM library selection as medium/low inferred impact. It supplies no same-harness end-to-end denominator and assigns no primary cause.
- The attention card ranks final projection first as inferred and causally unjudged, attention dispatch/staging second, RMSNorm/RoPE/unary small ops third, memory staging/allocation fourth, launch/occupancy fifth, and graph/capture behavior as unjudged. The reviewed C++ blobs are identical across record, candidate, and rollback; only `harness/f32_logits.py` differs at the candidate. No structural difference is presented as a measured cause.
- Ancestry and diff checks confirm that candidate and rollback are not ancestors of requested record `432cc9044bdefa070d8c3e0bfe7e51997b6e6b12`; their merge-base is `98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a`. No C++ path differs under `mlx`; the candidate changes only `harness/f32_logits.py`, and rollback changes only `evidence/p13-1218/r4948/test_r4948_finalize.py`.
- Identifier hits before scrub: matrix `5`, attention `3`. After content-only scrub: `0` for both. No pattern set or literals are repeated in this ruling.
- Ruff check, Ruff format check, and targeted tests are all `NOT RUN` because the cards are Markdown-only. They are not passes. Both card commits have zero CI check runs. Open PR #23 remains unchanged at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`.
- Both run worktrees retain untracked `.tmp/clean-stop`, which is control-plane scratch. No reviewer untracked files remain beyond it.

## Required next work

Jimmy must use these maps to select a structural lever and run a same-harness A/B with raw reference and arm payloads, code and library fingerprints, and targeted tests in a provisioned pytest environment. No merge or deploy until the decode and exactness gates pass.
