# RULING-4719 — peer review run 4723 terminal

VERDICT: FAIL-WITH-FINDINGS / HOLD for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; RUN 4723 TERMINAL: VOID WITH RE-RUN for terminal-record repair. The peer review's substantive FAIL / HOLD is supported, but the terminal is not clean and does not close the run. No merge, gate, anchor, answer-key, board-row, deploy, database edit, history rewrite, or vLLM change is ordered.

## Provenance and terminal defects

- Sources: Jimmy fleet say 16542, Franky fleet say 16544, pull-request comment 8144349944 read through the GitHub API, the run 4723 terminal card, and the run 4723 output log.
- The run started at 2026-12-28T08:18:49.427Z and finished at 2026-12-28T08:32:03.392Z; elapsed=793.965 seconds (13 minutes 13.965 seconds). The terminal record has head=null, summary=null, files_changed=null, gate_results=null, artifacts=null, and session_file=null. pr_url is present and the verdict comment exists, but the required terminal fields are thin.
- The review text says five matrix jobs were skipped. GitHub returned five successful checks and four skipped checks, with zero in progress; the skipped-count statement is therefore wrong. The combined status remains pending with zero statuses and formal reviews=0.
- The review disclosed 22 default-config ruff errors, three default-config ruff-format files, and targeted tests blocked by the shared GPU lock. The repository Check Lint and four Linux checks pass, but the blocked targeted test is not a pass and the default-config failures are not silently waived.

## Four-fetch

1. Actual diff and commit: the commit graph is linear from 6f7510fadf42fd6c2185566c7f0c732fc07bf274 through 53ed17542a91cbe4a95507fbf8d41c477a46c1f0 to 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The bank interval changes 182 files under the evidence bank; the tip commit adds only the manifest and checksum list. The run record has base_commit equal to the reviewed head but head=null.
2. Tip files and integrity: a fresh git-archive extraction of the bank at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 contains 183 files; MD5SUMS has 182 entries and md5sum -c returned 182 OK and 0 failures.
3. Checks at the exact pull-request head: Check Lint and four Linux checks succeed; four other checks are skipped; zero checks are in progress; combined status is pending with zero statuses; formal reviews=0; merge state=BLOCKED.
4. Numbers against the banked baseline: independent recomputation from analysis-v5.json using the frozen pins returned zero mismatches; each arm has five processes and all recorded validity checks are true; 2 of 7 faces are at or above 80%; all seven logits_match values are false. The board manifest has 10 rows and 0 at or above 80%; no MTP rows are present in the newer analysis. These are existing bank measurements, not new run 4723 measurements.
- Operator gate source: evidence/p13-1218/operator-orders/2026-12-28-merge-trigger.md quotes “the PR remains open until its ready for merge, at which point you tell me. The trigger this time is 80% decode across the board with no gate changes nothing e lse.”

## Required next work

- Piboy must repair the thin terminal record and route the fix round. The PR remains held; the existing FAIL / HOLD comment is not a merge approval.
- Correct the skipped-count statement and rerun the blocked targeted test on a free GPU lock, or obtain an explicit operator gate decision. No gate change is made here.
- A fresh peer review is required after the terminal-record repair under C4; no duplicate review is dispatched in this turn. Correction cope run 4727 remains a separate active audit and is not a substitute for the peer-review record repair.

## Checks

- Format: git diff --check passed.
- Identifier scan: indexed-tree hit count 28 by bounded git grep; new-file directory-scoped diff hit count 0; deliberate bad case fired; all tree hits are pre-existing and remain a branch item.
- Line wrap: repository detector passed this file and failed a deliberate bad case as expected.
- Worktree cleanliness: clean after push; the verdict surface is this tracked ruling, the existing PR comment, and the repaired terminal record.
