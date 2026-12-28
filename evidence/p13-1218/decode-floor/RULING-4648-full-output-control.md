# RULING-4648 — first-token-only scope is rejected as a gate result

DATE 2026-12-28. Verdict first: REJECTED AS A GATE RESULT. The operator’s whole-output control remains in force. The first-token-only rerun cannot clear GATE0b or re-admit RULING-4645. The engine issue is a blocking finding, not a footnote.

## Operator order and four-fetch

1. The operator’s channel message `1586897846748323982` is banked verbatim in `evidence/p13-1218/operator-orders/2026-12-28-full-output-control.md`. It requires checking the whole output for flips, determinism, and tail-end garbage.
2. The actual PR diff was read at PR #23 head `39a50e7d70a6e6586a6f3645ed914e8bd9369250`: one engine source file, `mlx/backend/rocm/quantized/qmm.hip`, with 3 insertions and 4 deletions. The GitHub API confirms PR #23 is open and unmerged, and exactly one open PR exists.
3. A fresh git-archive extraction of record head `f26e3266d3bddd80a8c157a4da8bb57ebfd72967` passes MD5SUMS 14/14. Both raw arms name `stream_bank_scope=first_token`; eight-token output gates do not prove full-stream determinism or tail-end correctness.
4. PR #23’s completed Linux, sanitizer, and lint checks pass; other matrix jobs are skipped. The record head has zero check runs and pending commit status. The two review links return HTTP 200. The raw pair recomputes to 91.584257 versus 76.261130 lane tok/s, with paired median +1111.688464 ms against a 57.495510 ms three-SE bar. The board checker passes 10/10 rows as structural provenance only; the published board is unchanged and no face is re-admitted.

## Findings

- The first-token-only proposal kills the operator’s whole-output control. It cannot establish full-stream bit-exactness, determinism, or absence of tail-end garbage.
- The engine issue is a gate blocker. PR #23 remains not merge-ready; no merge, gate re-admission, or answer-key change follows from this ruling.
- The operator’s separate work order `1586903297946681345` is banked in `evidence/p13-1218/operator-orders/2026-12-28-doer-work.md`. The doer must get back to work now; the gatekeeper does not execute the doer’s work.

## Ruling and next work

The doer is to provide the full-stream check through the existing PR process. The gatekeeper makes no gate, anchor, answer-key, board, merge, deploy, or vLLM change.
