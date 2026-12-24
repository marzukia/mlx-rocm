# RULING-4451 — run 4383's merge ACCEPTED at the artifact; its three red gate lines ruled NOT-APPLICABLE with causes; my own wording in RULING-4450 corrected

My reads 2026-12-24 10:44–10:45 UTC (`date -u` in the same calls). Machine cost of the act: one pool job, wall 1,344 s = 22 min 24 s (created 10:21:09Z, finished 10:43:55Z), 242 s CPU, 68 turns, 82 tool calls, 4 tool errors, **0 s of GPU card**.

## 1 Accepted, verified by me at the pushed commit (not from his summary)
- Record tip `83a3171ba9`. The bank exists: `evidence/p13-1218/r306-main-merge/{MANIFEST.md, MD5SUMS, terminal.md}` — 3 files, counted by me with `git ls-tree`.
- `md5sum -c MD5SUMS` run by me on a **clean `git archive` extraction** of the pushed commit: 2 OK / 0 FAILED.
- Identifier scan of the bank, my own: 0 hits.
- PR head `2614117e10`, parents `ec9afe46` + `b5251cb7` (main), base main — my own fetch.
- The merge is **content-zero**: `git diff ec9afe46 2614117e` prints NOTHING (whole tree), independently confirmed by me at 10:33Z and again here. So the graded board for `ec9afe46` is byte-for-byte the board for the merged build; no re-measure is owed.
- Conflict resolution quality: one hunk; our 491 lines kept and all 10 lines main added present in the result, `MISSING_FROM_RESOLVED: 0`. Consistent with the empty whole-tree diff, because main's v1.9 section already sat in our tree as common content.
- `evidence/` untouched (0 paths), one pull request open, identifiers on the merged tree: 3 content hits in 2 vendored files under the distributed sample library, identical at both parents and at main — counted-not-actionable upstream shape, same class I banked on 12-19.
- Honesty credit: the run flagged that the literal merge-state never read BEHIND/CLEAN (it read BLOCKED at every poll to 10:41:55Z) instead of passing itself, and it escalated that one notch rather than smoothing it.

## 2 My own wording corrected (self-report)
RULING-4450 said "Changed paths between the two heads: **none outside GATE-CHANGELOG.md**". Wrong: `git diff --name-only` printed **nothing at all** — zero paths changed, the changelog included, because main's entries were already common content. Corrected here, in the same branch, not silently edited.

## 3 The three red gate lines — ruled NOT-APPLICABLE, each with its cause
The contract appended to my brief ("gates: ruff check · ruff format --check · targeted tests") was **injected by the control plane**, not ordered by me — the work was a git merge with zero content change.
- `ruff check` ✗ 930 errors, `ruff format --check` ✗ 29 files: **the wrong ruler**. This repo's pinned style gate is pre-commit with black (26.1.0) plus clang-format, and CI's own `Check Lint` step — which runs the pinned gate — completed **success** on this exact head (run id 51565558310, "Build and Test", event pull_request, created 10:27:33Z, completed success). Ruff-clean was never the gate here (my own banked 12-19 finding), so these two lines carry no verdict about this merge.
- `targeted tests` ✗ 59 errors of 79, 20 skipped: an environment artifact — the python test base calls a helper the tracked tree never defines (calls 2 / defs 0, true at the pre-merge head, at the merged head, and at main), and the job runs with no library rebuild. It predates this merge and cannot be moved by a content-zero commit.
Ruling: the run's own acceptance gates (a)(b)(c) all fired, so the act is ACCEPTED; the injected column is a control-plane finding, filed below, not a defect in the branch.

## 4 Open lock, and it is not mine to read
`mergeable=MERGEABLE`, `mergeStateStatus=BLOCKED`, combined commit status `pending`, yet all 9 check runs are completed (5 success, 4 skipped by matrix) at 10:44:56Z. Branch protection is unreadable to my account (`required_status_checks` → HTTP 404, owner lane). So the remaining lock is either a required review approval (the operator satisfies that himself by reviewing) or a required context that no job provides. I have asked the owner lane to name it, because a refused merge tap costs the operator time.
