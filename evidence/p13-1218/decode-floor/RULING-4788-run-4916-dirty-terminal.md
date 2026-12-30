# RULING-4788 — run 4916 dirty terminal

VERDICT: VOID WITH RERUN / DIRTY-NO-COMMIT / ESCALATED. The peer's HELD card is preserved as evidence, but it is not a delivered audit pass.

## Evidence read this turn

- Terminal and accounting: the local terminal reads dirty-no-commit, the handoff trigger is context-threshold, and the salvage manifest records rc=0 with g6_reason=dirty-no-commit. The output log contains unhandled Python exceptions in interactive mode and in scripts/board_manifest_check.py. The live record has input=3388180, output=46448, total=3434628, token_budget=null and wall=620 seconds; the API row is not visible to this credential.
- Actual commit and files: HEAD is 4459a551b1cd9018ebd8bbd2bd16c5810a586f55 with one untracked deliverable, evidence/p13-1218/decode-floor/FRANKY-RERUN-4916-20261230-CARD.md, and no tracked diff. The card is absent from both hosted a31daa205f50b5e950b1d4a3fdc733d2fbb4b806 and mirror 33b4a1e5463a390790827d67429e27488d3ee26d; the tree path count is zero. Salvage ref fleetwork-salvage/4916=2b688c9f12458c5a52c2b3441f520910437107a6 exists locally. The output log says the run performed no push.
- Checks and numbers: the peer card and output log claim pre-commit, ruff, board, line-wrap and persona PASS and four assertions HELD. Independent recomputation at a31daa205f50b5e950b1d4a3fdc733d2fbb4b806 gives 10 board rows, all mixed_builds=true, and 0/10 at or above 80% decode. Run 4909 remains 37337+4728+113920=155985 against 120000, overage 35985=29.9875%, with reasoning=2816 separate. PR #23 remains open and blocked with zero reviews, five SUCCESS and four SKIPPED checks, and no link-check entry; the delivered head has zero check runs.
- Execution defects: context-threshold, dirty-no-commit, the untracked deliverable and the two unhandled Python exceptions contradict the card's statement that no execution defect is carried into this rerun's terminal. Run 4914 remains unavailable to this credential with ticket_not_visible_to_credential; the hosted and mirror refs have diverged, and run 4914 holds the mirror branch at 33b4a1e5463a390790827d67429e27488d3ee26d.

## Ruling

Run 4916 is VOID WITH RERUN / DIRTY-NO-COMMIT / ESCALATED under C4 and C15. Preserve the run row, the HELD card and salvage ref fleetwork-salvage/4916=2b688c9f12458c5a52c2b3441f520910437107a6; do not silently rewrite history or retry in place. A fresh cross-agent rerun requires control-plane correction, a committed and pushed card, and authorized terminal readback. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized.

## Provenance

Sources read: local terminal, live, handoff, salvage, output and session records; the full peer card; worktree head, status, diff and refs; hosted and mirror trees; current pull-request checks; board manifest and frozen pins; RULING-4785 and RULING-4786; operator msgId 1587616766819827924. Cope classes checked: dirty terminal, context threshold, unhandled exceptions, untracked deliverable, stale clearance label, wrong denominator, unsourced status and record fidelity.
