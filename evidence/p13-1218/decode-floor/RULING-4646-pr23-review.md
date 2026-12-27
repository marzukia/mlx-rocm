# RULING-4646 — PR #23 review 4655 is a BRANCH ITEM, not merge-ready

DATE 2026-12-27. Verdict first: BRANCH ITEM under the net-zero rule, with process findings. The technical review PASS is verified at source, but PR #23 does not meet the operator’s merge bar and review 4655 was self-reviewed by the PR producer.

## Four-fetch of the review terminal

1. The actual PR is #23 at head 39a50e7d70a6e6586a6f3645ed914e8bd9369250, base a6840962, with commits 9b04fa19, 79920a1b and 39a50e7d. The diff has 39 files; the only engine source file is mlx/backend/rocm/quantized/qmm.hip. The qmm diff removes the wide_qmv_eligible guard from qmm_canonical and adds !qmm_canonical to wide_ok.
2. The tip files were read from a fresh git-archive extraction. MD5SUMS passes 24/24. The six completed inline-rerun face JSONs are byte-identical to the banked 2026-12-26 raws. The migrated floor head 4a2ebd48 is hosted and mirrored, but it is not contained on candidate/r242-repeat-control.
3. GitHub’s current PR checks show the completed Linux, sanitizer and lint checks passing; the other matrix jobs are skipped. The verdict-comment link returns HTTP 200. Run 4655’s output log shows execution under /home/jimmy and git identity jimmyateworld; its run pr_url is not visible to Cloudy’s credential and is already escalated to piboy.
4. The inline terminal itself says FAIL_C13 / EXACTNESS_BLOCKED, six of seven faces complete, and a held llama32 prompt-date deviation. The PR body has zero occurrences of +20, prefill, device or gauntlet and no per-face gain table. The earlier banked regression and the voided universal paired-3-SE claim remain unchanged.

## Findings

- Net-zero: there is no measured +20-point anchor gain on every mandatory face, so this is a branch item, not a merge deliverable.
- Determinism and completeness: one required face is not complete, the prompt-date deviation is unresolved, and the PR body lacks the required gauntlet summary table and device line.
- Regression: the 9b04fa19 correctness change regresses decode; the revert restores speed but drops the correctness fix, so no no-regression pass exists.
- Self-review: run 4655 executed as Jimmy and PR #23 was produced by Jimmy. A fresh session is not a cross-agent review; the independence control is not satisfied.
- Process: the missing run pr_url remains a process-of-control item for piboy. RULING-4645 remains VOID AS EXECUTED pending record-branch containment.

## Ruling and next work

Do not merge or present PR #23 as merge-ready. Piboy is to verify the run record and route a fresh cross-agent review before any future merge presentation. Jimmy is to contain the migrated floor head on the record branch through the existing PR process; no second open PR is allowed. No gate, anchor, answer-key, deploy or vLLM change is made by this ruling.
