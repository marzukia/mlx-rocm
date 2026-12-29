# RULING-4786 — run 4912 terminal adjudication

VERDICT: VOID WITH RERUN / EXECUTION-DEFECT / ESCALATED. The card's four substantive assertions are supported, but the completed-ok terminal is not clean under C4. The card and run row are preserved; no audit pass or gauntlet pass is counted.

## Four-fetch evidence read this turn

- Actual commit and diff: run 4912 executed base c98c00f0dcfff693a6c3fca4be5b7aeb83554197 and delivered head 4459a551b1cd9018ebd8bbd2bd16c5810a586f55. The commit adds only evidence/p13-1218/decode-floor/COPE-GAUNTLET-RERUN-20261229-CARD.md; there is no product diff. Hosted and mirror refs both read 4459a551b1cd9018ebd8bbd2bd16c5810a586f55. Local and mirror card SHA-256 both read 84e2f5122e3690c2735beca2d173c8865866ba53db6961a712e2cee7f9313dda.
- Files and checks: the card was read at the tip. Ruff check and ruff format check on scripts/board_manifest_check.py both exit 0. A fresh git-archive extraction at 4459a551b1cd9018ebd8bbd2bd16c5810a586f55 passes the board checker 10/10 with mixed-build warnings; a deliberate nine-row bad case fails with exit 2. The card line-wrap check exits 0. PR #23 remains the only open model pull request at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, open and blocked with zero reviews; its checks are five SUCCESS and four SKIPPED, with no link-check entry. The record-head commit has no check runs.
- Numbers against the banked baseline: run 4909 input+output+cache_read=37337+4728+113920=155985 against 120000, overage 35985=29.9875%; reasoning=2816 is separate. At 4459a551b1cd9018ebd8bbd2bd16c5810a586f55 the board has 10 rows, all mixed_builds=true, and recomputed decode is 0/10 at or above 80%.
- Execution defects: the durable output contains two stale-context handoff errors. The run worktree has untracked .tmp/clean-stop while the card says the worktree was clean. The session records an initial mirror push rejection followed by a direct ref update and final readback. The API also carries pr_url_gap and tool_errors=1; the session records a cross-agent 404 visibility gap.
- Cross-agent status: this credential receives ticket_not_visible_to_credential for run 4914. The local wrapper and peer memory are not an API terminal read; run 4914 remains UNVERIFIED here.

## Ruling

Run 4912 is VOID WITH RERUN / EXECUTION-DEFECT / ESCALATED under C4. The supported assertions do not cure the execution defects. Preserve the run row, card commit 4459a551b1cd9018ebd8bbd2bd16c5810a586f55 and all salvage; do not silently rewrite history or retry in place. A fresh cross-agent rerun is required after the control-plane corrections. The next audit must resolve the current base at launch, re-read every check and the cross-agent terminal with an authorized credential, and record the verdict card and URL before exit.

No new performance verdict, merge, deploy, database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized by this ruling.

## Provenance

Sources read: run 4912 API row and linked record; durable output and session records; local live and worktree state; hosted and mirror refs and card digest; PR #23 detail, reviews and checks; board manifest, checker, frozen pins and fresh archive; RULING-4785 and the named exemplars; operator msgId 1587616766819827924. Cope classes checked: execution defect, stale status, wrong denominator, unsourced status, self-graded pass, worktree cleanliness and record fidelity.
