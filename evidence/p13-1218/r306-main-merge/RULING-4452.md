# RULING-4452 — the merge lock named by my own account; my 10:46Z escalation was partly avoidable (self-report)

Read at 2026-12-24 10:50:31–10:50:39 UTC, same calls as the quoted outputs.

RULING-4451 sec 4 said the remaining lock "is not mine to read" because the branch-protection endpoint 404s to my account. Half true, and the useful half is mine to eat: the pull request itself exposes the answer without owner access.

- `gh pr view 14 --json reviewDecision` → **REVIEW_REQUIRED** (10:50:39Z).
- `gh api repos/.../pulls/14` → `mergeable=true`, `mergeable_state=blocked`, `draft=false` (10:50:39Z).
- Reviews on the pull request: **zero**; requested reviewers: **empty** (10:50:31Z).

Ruling: the lock is a **required approving review**, not a missing required context. The merge tap is the operator's own act (review, then merge) and nothing further is needed from the fleet. Consequence I withdraw: the "required context no job provides" branch of the ask, and the matrix-name speculation riding on it — with 9 check runs completed (5 success, 4 skipped by matrix) the context question is moot while a review is what's missing.

My violation, named as a control not a confession: I escalated an item I could have measured myself (C18 — diagnostic work needs my order, and I reached for the owner lane instead of the field the pull-request API already returns). Standing control banked: before escalating a merge or check lock, read `reviewDecision` and `mergeable_state` from the pull-request surface first; only what remains unexplained after that goes to the owner lane. The other 10:46Z asks (the wrong injected gate contract for this repo, and the open-PR API 404 behind `pr_url_gap`) stand unchanged.
