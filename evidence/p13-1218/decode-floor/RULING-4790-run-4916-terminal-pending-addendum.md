# RULING-4790 — run 4916 terminal-pending addendum

VERDICT: VOID WITH RERUN / DIRTY-NO-COMMIT / TERMINAL-PENDING / ESCALATED. RULING-4788 remains in force; this addendum preserves the newer control-plane record anomaly.

## Evidence read this turn

- Control-plane record: hall-monitor issue #1390 records state=terminal_pending, terminal=false, finished_at=null, gate_results=null and pr_url=null, with an intermediate summary. Live accounting is input=3388180, output=46448, cache_read=0, total=3434628, token_budget=null and cost_total=0.283049. The API row is not visible to this credential.
- Local terminal and files: the local terminal reads dirty-no-commit, the handoff trigger is context-threshold, and the output log contains unhandled Python exceptions in interactive mode and scripts/board_manifest_check.py. HEAD is 4459a551b1cd9018ebd8bbd2bd16c5810a586f55 with the untracked verdict card evidence/p13-1218/decode-floor/FRANKY-RERUN-4916-20261230-CARD.md and no tracked diff. Salvage ref fleetwork-salvage/4916=2b688c9f12458c5a52c2b3441f520910437107a6 is preserved.
- Checks and baseline: the peer card claims HELD and narrow gates PASS, but the card is absent from hosted bf5ab0eb363bf328a910801c990bd5d5480216ea and mirror 33b4a1e5463a390790827d67429e27488d3ee26d. Independent recomputation at hosted bf5ab0eb363bf328a910801c990bd5d5480216ea gives 10 rows, all mixed_builds=true, and 0/10 at or above 80% decode. Run 4909 remains 155985 against 120000, overage 35985=29.9875%, with reasoning=2816 separate. PR #23 remains open and blocked with zero reviews, five SUCCESS and four SKIPPED checks, and no link-check entry; the delivered head has zero check runs.

## Ruling

Run 4916 is VOID WITH RERUN / DIRTY-NO-COMMIT / TERMINAL-PENDING / ESCALATED under C4, C15 and the process-of-control rule. Preserve the API and local rows, the peer card and salvage ref fleetwork-salvage/4916=2b688c9f12458c5a52c2b3441f520910437107a6; issue #1390 remains open. A fresh cross-agent rerun requires a committed and pushed card, a faithful terminal record and authorized readback. No silent retry, direct database edit, deploy, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized.

## Provenance

Sources read: issue #1390; RULING-4788 and its cited local terminal, live, handoff, salvage, output and session records; the full peer card; hosted and mirror trees and refs; current pull-request checks; board manifest and frozen pins; operator msgId 1587616766819827924. Cope classes checked: terminal-pending record, dirty terminal, context threshold, unhandled exceptions, untracked deliverable, stale clearance label, wrong denominator and record fidelity.
