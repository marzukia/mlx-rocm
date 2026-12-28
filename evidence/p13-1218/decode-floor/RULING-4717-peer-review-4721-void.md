# RULING-4717 — peer review run 4721 void

VERDICT: VOID WITH RE-RUN. Run 4721 failed during prepare and produced no review verdict, worktree, head, artifacts, or gate results. It does not satisfy the fresh-peer-review requirement for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The pull request remains held; no merge, gate, anchor, answer-key, board-row, deploy, or vLLM change is ordered.

## Provenance and finding

- Source: Franky fleet say id 16506, received 2026-12-28T07:44:34.807Z, and the run 4721 terminal record read at 2026-12-28T07:44:56Z.
- Terminal record: state=failed, terminal=true, kill_reason=prepare_failed, parse_error="bare fetch failed (fsck timed out (349s))"; started_at=2026-12-28T07:38:33.516Z; finished_at=2026-12-28T07:44:24.065Z; elapsed=350.549 seconds (5 minutes 50.549 seconds).
- Finding: the run brief claimed repair after a connectivity-only fsck returned rc=0 within 60 seconds, but the actual bare fetch failed on the full fsck timeout. Connectivity-only success does not prove that the mirror fetch is repaired. This is a process-of-control failure for piboy, not a review result.
- Rule basis: gatekeeper C4, an execution defect is void with a re-run; this is not a review PASS or FAIL.

## Four-fetch

1. Actual diff and commit: the pull request remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; hosted and mirror refs match that head; the immediate commit changes only the bank manifest and its checksum list; the interval from 6f7510fadf42fd6c2185566c7f0c732fc07bf274 changes 183 files under the evidence bank. The run record has head=null, worktree_path=null, and files_changed=null.
2. Tip files and integrity: a fresh git-archive extraction of the bank at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 contains 183 files; MD5SUMS has 182 entries and md5sum -c returned 182 OK and 0 failures.
3. Checks at the exact pull-request head: Check Lint and four Linux checks succeed; four other checks are skipped; zero checks are in progress; combined status is pending with zero statuses; formal reviews=0; merge state=BLOCKED.
4. Numbers against the banked baseline: independent recomputation from analysis-v5.json at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 using harness/pins/llama-anchors-9070xt-1209.json returned zero mismatches; each arm has five processes and all recorded validity checks are true; 2 of 7 faces are at or above 80%; all seven logits_match values are false. The board manifest has 10 rows and 0 rows at or above 80%. These numbers are from the existing bank, not from run 4721.
- Operator gate source: evidence/p13-1218/operator-orders/2026-12-28-merge-trigger.md quotes “the PR remains open until its ready for merge, at which point you tell me. The trigger this time is 80% decode across the board with no gate changes nothing e lse.”

## Required re-run

- Piboy must repair the full mirror consistency check and prove a fresh bare fetch before another review is dispatched. A connectivity-only result is not sufficient.
- After that proof, dispatch a fresh xhigh peer review at exact head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with the current CI read and the RULING-4715 five-process bank scope. Do not count run 4721 as a review.
- Cloudy’s own cope-check re-dispatch remains separately blocked; the brief banked at c871e1c7da9647c8672787c4ffcbf515a16ce7ab must resolve the live record tip at dispatch.

## Checks

- Format: git diff --check passed.
- Identifier scan: indexed-tree hit count 28 by bounded git grep; new-file directory-scoped diff hit count 0; deliberate bad case fired; all tree hits are pre-existing and remain a branch item.
- Line wrap: repository detector passed this file and failed a deliberate bad case as expected.
- Worktree cleanliness: clean after push; the verdict surface is this tracked ruling and the fleet terminal return.
