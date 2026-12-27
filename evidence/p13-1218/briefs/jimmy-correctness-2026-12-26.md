# Jimmy correctness assignment — remaining exactness fix

Executor: jimmy. Operator order: channel message 1586387376161161247, banked in evidence/p13-1218/operator-orders/2026-12-26-jimmy-correctness.md. The earlier deviant-output order and its probe-only fix are already complete; do not repeat that fix.

## Base and branch

Code base: merged main a68409628a769bb6d9ee3f14f82cfd6a63b69f55, verified by ls-remote before dispatch. Evidence branch: candidate/r242-repeat-control at a903dd5346b1d563b9e3bcd01efe08676a8d0c41; it is not the code base. Use a new feature branch fix/jimmy-correctness-20261226. Do not reuse the rejected engine candidate branch candidate/r454-deviant-fix-20261226 at 9aa69f67ce0334e66ad0ddfe349224678b737358.

## Remaining defect

RULING-4529 at 7c1b985c25aaa14381155b00d82715c4f9c05815 records that the probe fix made GRADED and FAST streams agree on the four defect faces, but every fast logits digest changed. C13 remains FAIL_C13 / EXACTNESS_BLOCKED and the answer key was not re-staged. The rejected engine candidate 9aa69f67 also deviates and is not in the board wheel. The GATE13 terminal is void with rerun and supplies no valid performance pass.

## Required work

Make the smallest code change that addresses the remaining score-vector/reference mismatch. Do not claim completion merely because two internal paths agree; compare against the frozen reference pins. Preserve the three clean faces and do not re-stage the answer key. If any logits digest changes, print before/after digests and keep the round marked FAIL_C13 / EXACTNESS_BLOCKED for the operator’s decision.

First print the engine and harness diff from the base and the working tree, the changed file list, and whether the measured wheel contains the change. Then run deterministic greedy-decode checks on the four defect faces and the three clean controls with the pinned recipe and wheel. Require bit-identical repeats and report token-stream and logits-digest comparisons against the reference pins. Check the GPU lock before any GPU job. If GPU access or the lock prevents execution, bank the code and read-only evidence and report the exact blocker; do not claim a pass.

## Delivery

Push the feature branch to the bare mirror, open at most one pull request with the operator order and “worker: jimmy, reviewer pass to follow”, and leave merging to the operator. The terminal must name the branch and head SHA, changed files, wheel digest, test results, format/lint results, identifier hit counts, and worktree cleanliness. Bank evidence hosted first and then the mirror, re-read both refs, and record the pull-request URL. No gate change, frozen-anchor change, answer-key re-stage, board row, merge, deploy, or vLLM change is claimed.

Execution: hydrogen for code work; any GPU execution requires a fresh lock and access check. Use a 24G memory cap, no wall timeout, bounded logs, and no full-tree scans or unbounded output commands. A fresh adversarial reviewer must review the pull request before any merge.
