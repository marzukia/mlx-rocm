# RULING-4761 — peer review run 4847 terminal

VERDICT: VOID WITH RERUN / ESCALATED. The peer review supplies no countable verdict. Pull request #23 remains open and is not merge-ready; the published board remains 0/10.

## Evidence read this turn

- Run record: the preserved live record has 201634 input/output tokens against the explicit 200000-token bound, an overage of 1634 tokens = 0.817% of the bound, 11 turns, and verdict=null. The handoff records empty-final; the salvage manifest records rc=143 at 2026-12-29T07:27:56Z. The first session stamp 2026-12-29T07:22:32.423Z to the salvage stamp is 333.577 seconds = 5.56 minutes.
- Actual commits and files: b5b78ca7 adds the peer card; 12ab0b19 is the failure-terminal worktree capture. Hosted and bare-mirror record tips both read 683cdf0f9dc141de88b31b311e742cea10a7320a, and git ls-tree at that tip contains no peer-audit card. The mirror salvage ref fddb34c4048e7b0ed48d00bdc83c75af001d2317 contains salvage.tar, not a delivered card. No record-branch card URL or run pr_url was produced.
- Checks: the GitHub API reports one open pull request, #23, at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. Its nine check runs are five successful and four skipped; the record head has zero check runs and no link-check entry. GraphQL reports mergeStateStatus=BLOCKED; the REST mergeable_state=clean value is a field discrepancy, not a merge pass.
- Numbers: independent recomputation from the fetched analysis absolutes and frozen printed pins gives 2/7 graded rows and 4/7 fast rows at or above 80% decode. The peer card’s budget sentence is arithmetically wrong: 322144/300000 = 107.3813%, while the overage 22144 is 7.3813% of the bound. Its source scope also omits RULING-4760 and the later full-output terminal, so its HELD label is stale as well as undelivered.
- Delivery gates: the rewritten salvage card passes line-wrap with rc=0; the original committed card fails with 21 hits; the deliberate bad case fails with rc=1. The board checker passes 10/10 rows from a fresh archive extraction of 683cdf0f. The repository identifier detector exceeded 900 seconds on the 2.64 GB tree; the independent single-pass git grep tree-and-path scan counted 32 pre-existing lines across the nine operator identifier families and zero in the new diff.

## Ruling

- Under the standing execution-defect control, the failed kill, empty final, missing verdict, and absent delivered card make run 4847 VOID WITH RERUN. The salvage is preserved; the card is not accepted as a peer pass and does not unblock the pull request.
- A fresh peer review must resolve the current record tip, include RULING-4760 and the full-output terminal, remain below its token bound, and deliver the card plus run pr_url before exit. The repeated audit control-plane failure is escalated to the orchestrator; no silent duplicate dispatch is claimed.
- No merge, deploy, database edit, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.

## Provenance

- Sources read: preserved run live/handoff/salvage records; b5b78ca7 and 12ab0b19 diffs; hosted and mirror ref readbacks; GitHub pull/check APIs; fetched analysis JSON; frozen pin tables; fresh-archive board check; GATEKEEPER CODE C4, C7, C15, and C20.
