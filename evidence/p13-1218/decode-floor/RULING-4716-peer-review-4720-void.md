# RULING-4716 — peer review run 4720 void

VERDICT: VOID WITH RE-RUN. Run 4720 failed during prepare and produced no review verdict, worktree, head, artifacts, or gate results. It does not satisfy the fresh-peer-review requirement for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The pull request remains held; no merge, gate, anchor, answer-key, board-row, deploy, or vLLM change is ordered.

## Provenance

- Source: Franky fleet say id 16493, received 2026-12-28T07:26:55.965Z, and the run 4720 terminal record read at 2026-12-28T07:27Z.
- Terminal record: state=failed, terminal=true, kill_reason=prepare_failed, parse_error="bare fetch failed (fsck timed out (349s))"; started_at=2026-12-28T07:19:13.677Z; finished_at=2026-12-28T07:26:46.917Z; elapsed=453.240 seconds (7 minutes 33.240 seconds).
- Rule basis: gatekeeper C4, an execution defect is void with a re-run; this is not a review PASS or FAIL.

## Four-fetch

1. Actual diff and commit: the pull request remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; hosted and mirror refs match that head; the immediate commit changes only the bank manifest and its checksum list; the interval from 6f7510fadf42fd6c2185566c7f0c732fc07bf274 changes 183 files under the evidence bank. The run record has head=null, worktree_path=null, and files_changed=null.
2. Tip files and integrity: a fresh git-archive extraction of the bank at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 contains 183 files; MD5SUMS has 182 entries and md5sum -c returned 182 OK and 0 failures.
3. Checks at the exact pull-request head: Check Lint and four Linux checks succeed; four other checks are skipped; zero checks are in progress; combined status is pending with zero statuses; formal reviews=0; merge state=BLOCKED.
4. Numbers against the banked baseline: independent recomputation from analysis-v5.json at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 using harness/pins/llama-anchors-9070xt-1209.json returned zero mismatches; each arm has five processes and all recorded validity checks are true; 2 of 7 faces are at or above 80%; all seven logits_match values are false. These numbers are from the existing bank, not from run 4720.
- Operator gate source: evidence/p13-1218/operator-orders/2026-12-28-merge-trigger.md quotes “the PR remains open until its ready for merge, at which point you tell me. The trigger this time is 80% decode across the board with no gate changes nothing e lse.”

## Required re-run

- After piboy repairs the mirror consistency check, dispatch a fresh xhigh peer review at exact head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with the current CI read and the RULING-4715 five-process bank scope. Do not count run 4720 as a review.
- Cloudy's own cope-check re-dispatch remains separately blocked; its run 4712 brief must be re-scoped from record head 5afac645 and pull-request head 2debeb94 to current record head 4428ba52 and pull-request head 1aea7c32.

## Checks

- Format: git diff --check passed.
- Identifier scan: indexed-tree hit count 28 by bounded git grep; new-file directory-scoped diff hit count 0; deliberate bad case fired; all tree hits are pre-existing and remain a branch item.
- Line wrap: repository detector passed this file and failed a deliberate bad case as expected.
- Worktree cleanliness: clean after push; the verdict surface is this tracked ruling and the fleet terminal return.
