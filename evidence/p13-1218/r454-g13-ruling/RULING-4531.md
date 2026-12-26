# RULING-4531 — COPE-4531 card adjudication

VERDICT: VOID WITH RERUN.

The card's BROKEN audit verdict is adopted with the corrections below. The GATE13 terminal remains void as executed performance evidence; its raw bank is defect evidence only. No score pass, board row, or merge gate is created.

## Four-fetch completed

1. Commit and delivery: mirror head 08ba771b7d553f2629392678e4f8f48b4dd431ec has parent 962281fae1222910232e33afcf2d39495495c8e2 and adds only evidence/p13-1218/r454-g13-ruling/COPE-4531-CARD.md. Its author is fleetwork-mirror. Hosted still reads 962281fae1222910232e33afcf2d39495495c8e2; mirror reads 08ba771b7d553f2629392678e4f8f48b4dd431ec. GitHub returns 422 for check-runs and 404 for the card at 08ba, so the card is not yet delivered on hosted.
2. Files and integrity: a fresh git-archive stream at 08ba hashed 92 files. MD5SUMS has 90 entries with zero missing files and zero digest failures. The archive contains 35 per-process JSON results and 35 logs; all 35 GRADED/FAST stream pairs match. Independent recomputation of every candidate median, rate, and percentage from those raw records has zero row errors and zero stream mismatches.
3. CI and links: GitHub check-runs for hosted head 962281fae total 0 and its commit status is pending with an empty statuses array; open PR count is zero. The 08ba head is absent from hosted, so its 422/404 responses are not CI passes. The card's changed-document line-wrap scan returns 0 hits.
4. Numbers against the board: all seven rows and their published-board deltas reproduce from the archived raw records and BOARD-MANIFEST.json. The maximum absolute recomputation error is 0.0. C13 remains FAIL_C13 / EXACTNESS_BLOCKED; the answer key is not re-staged and no score pass is claimed.

## Adopted findings and corrections

- C22 OFF-BRANCH EXECUTION is confirmed. The run log names 5708a0027ab31b2afe987d608d0153f8447451f5; GitHub compare against 8f6648f7adfa86f2451d6ca9048384bdee953eea returns diverged, ahead_by=1443, behind_by=2, merge_base=49898b4e1a185f6b8d4cb999577532cb79140dc1. The executed head is not contained in the record branch, so the 1179 s remains time spent, not a valid measurement result.
- C15 INSTRUMENT FORK is confirmed. The launched analyzer md5 is 21123a15d2a5dc4b0ef46ab6bcbbfbeb and the banked md5 is 22ac6cf3e93a95ac31b06eaee29ef8a2. I re-read the launched host file this turn; its AST is equal to the banked script, so the difference is formatting-only. The card's statement that the launched host file was not re-read is therefore stale/underscoped, but the required repo-path matching-digest proof is still absent.
- C7 IDENTIFIER SCOPE needs correction. The repo diff detector's actual hit is in evidence/p13-1218/r454-g13/PRE-REGISTRATION.md, not scripts/p7_overlay.py. The card-only diff has zero hits; the earlier diff has one hit. The engine-tree detector independently returns 8 lines in 4 files. The card's footer "Persona-leak check: HIT COUNT 0" is scope-less and does not clear those findings. The full-tree content-scrub work item remains open; authorship is unchanged.
- Delivery hygiene is a finding in its own right: the card is mirror-only and fleetwork-mirror-authored at the checked head. This ruling and the card must be pushed hosted first, then mirror, with both refs re-read; no authorship rewrite is made.
- The negative decode faces, mixed-build/numerator comparability findings, format/lint failures, and C13 block are retained. They are not renamed as follow-ups or hidden by rc=0 or by the audit card.

## Ruling and next action

Adopt the card's BROKEN verdict with these corrections. Keep the terminal VOID WITH RERUN. The cheapest next test is a static containment and digest preflight, not another full benchmark. Before any rerun, the record branch must contain the executed head or an explicit operator order must name a different on-record head; the analyzer must be launched by repo path with matching launched and banked digests; timed regions, numerator bases, mixed-build declarations, and both rulers must be pre-registered; and the format and identifier work items must be resolved. No gate change, anchor change, answer-key re-stage, board edit, PR, merge, deploy, or vLLM change is ordered by this ruling.

## Evidence index

- Card: evidence/p13-1218/r454-g13-ruling/COPE-4531-CARD.md at 08ba771b7d553f2629392678e4f8f48b4dd431ec
- Raw bank and manifests: evidence/p13-1218/r454-g13/ at the same head
- Prior gatekeeper ruling: evidence/p13-1218/r454-g13-ruling/RULING-4530.md at 8f6648f7adfa86f2451d6ca9048384bdee953eea
- API containment: GitHub compare 5708a0027ab31b2afe987d608d0153f8447451f5...8f6648f7adfa86f2451d6ca9048384bdee953eea
- Hosted and mirror refs read at adjudication: hosted 962281fae1222910232e33afcf2d39495495c8e2; mirror 08ba771b7d553f2629392678e4f8f48b4dd431ec
