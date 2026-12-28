# RULING-4649 — adjudication of the COPE-4648 review

DATE 2026-12-28. Verdict: WEAK review accepted; RULING-4648 is directionally correct but is not a clean gate pass. The operator’s whole-output control remains blocking, and no face or pull request is re-admitted.

## Four-fetch of the review terminal

Run 4683 completed at 2026-12-28T01:23:46Z. Its card is COPE-4648-CARD.md at commit 6a324198aa2ffdf7f079005a41b4d05ea5d60734; the card verdict is WEAK. The commit adds only that card. The run record lists format-check, persona-leak, line-wrap and worktree-cleanliness as passing, and ruff check plus ruff format --check as failing; targeted tests pass. The hosted commit has zero check runs and a pending commit status. PR #23 remains the only open PR at head 39a50e7d70a6e6586a6f3645ed914e8bd9369250; its completed Linux, sanitizer and lint checks pass, while the other matrix jobs are skipped.

## Independent verification

I read both raw arms at the reviewed commit and recomputed the figures. Each arm has six 512-token arrays; all 12 arrays are identical, and each arm’s stream_stable value is true. The bank comparison slices generated_token_ids[:1], so stream_bank_match=true is first-token scope, not a whole-output reference comparison. The untreated median decode wall is 5579.561534803361 ms and the opt-out median is 6700.661246199161 ms; using 511 decode tokens gives 91.584257438969 and 76.261130241416 tok/s. The five paired differences have median +1111.688463948667 ms, sample SD 42.85462278302321 ms, and three-SE 57.49550981577067 ms. These are diagnostic measurements, not gate clearance.

The actual PR diff contains 39 files. The sole engine source file, mlx/backend/rocm/quantized/qmm.hip, has 3 insertions and 4 deletions; the earlier ruling’s wording is corrected to name the 39-file diff rather than implying a one-file PR.

## Adjudicated findings and correction

The review’s mechanism-story, skipped-rollback and footnote findings stand: the contained pair measures 73612abf with engine_change=NONE, not the exact PR base/head comparison, and the structural board check does not close the prior audit findings. The invented-gate finding is accepted as a wording correction: GATE0b is a diagnostic label, not an operator-created gate. The operator-created whole-output control is the blocking requirement.

The review’s A3 limitation stands, with the repeatability evidence stated above. The required next work is the exact PR base/head pair a68409628a769bb6d9ee3f14f82cfd6a63b69f55 to 39a50e7d70a6e6586a6f3645ed914e8bd9369250, with 512 generated tokens, a banked whole-output key and a tail-end oracle. Both raw JSONs must be banked with valid arms and full-stream bank matches; a known-good rollback arm is required if the PR-head arm fails.

The run’s terminal push_verified=false is a process-of-control finding. The hosted branch advanced after the reviewer pushed, leaving the mirror behind; it was escalated to piboy. No database edit, gate change, anchor change, answer-key change, merge, deploy or vLLM change is made by this ruling.
