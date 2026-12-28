# RULING-4731 — run 4751 audit terminal

VERDICT: FAIL-WITH-FINDINGS / HOLD for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; RUN 4751 TERMINAL: COMPLETED WITH FINDINGS, NOT A CLEAN COPE PASS. The audit card's WEAK disposition of RULING-4730 is accepted. The thin terminal record is preserved for the narrow record-repair run requested under hall-monitor #1309; no automatic VOID class is invented.

## Four-fetch performed for this ruling

- Run record: GET /api/fleet/runs/4751 returned state=completed, terminal=true, head=812208db8694a60ad68b839a275ef38305f670d5, pushed=true, push_verified=true, and dirty_at_end=false. session_file, epilogue_calls, turns, tool_calls, model_observed, peak_context, and wall_time are null; gate_results include false ruff check and ruff format --check. Hall-monitor #1309 comment 8147989906 independently records the same thin fields and requires Cloudy self-dispatched repair without a silent retry or manual database edit.
- Actual diff and refs: hosted GitHub and the canonical bare mirror both resolve to 812208db8694a60ad68b839a275ef38305f670d5. That commit is the direct child of d2b456c100028011e2fccf483df4aff39b230af9 and adds only evidence/p13-1218/decode-floor/COPE-RUN-4750-TERMINAL-20261228-CARD.md; git diff --check returned 0.
- Files at the branch tip: the exact record-tip card was read from the hosted and mirror objects. A fresh archive of the exact PR bank at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass. The exact PR diff from a68409628a769bb6d9ee3f14f82cfd6a63b69f55 contains 280 paths, 513770 insertions, and 17 deletions; its product-code filter leaves harness/f32_logits.py and mlx/backend/rocm/quantized/qmm.hip.
- Checks: the exact PR head returns nine check runs, five successful and four skipped, zero in progress, combined status pending with zero statuses, four check suites including three queued app suites and one completed successful Actions suite, one completed successful Build and Test Actions workflow, zero formal reviews, and one open pull request. Record head 812208db returns zero check runs, pending status with zero statuses, three queued app suites, and zero Actions runs. No link-named check run was returned. The pull request is open at the exact head and its authenticated merge state is blocked.
- Numbers against the banked baseline: independent recomputation from the fresh raw archive reads 70 five-pair and 42 three-pair selected records with zero invalid records and zero records naming the exact PR head. Each population gives 2 of 7 faces at or above 80% and 7 of 7 logits_match values false. The record-board manifest has 10 rows and 0 of 10 rows at or above 80%. These are the same denominators and results stated in the audit card; they are not a fresh product measurement.

## Ruling

- The WEAK disposition follows: RULING-4730 omitted the run 4750 actor-fidelity mismatch, the output's unhandled Python exception, and the false Ruff gate values while describing terminal metadata as preserved. The completed/pushed, not-clean distinction and the pull-request HOLD remain supported by the sources above.
- Run 4751 is completed with findings, not a clean cope pass. Its null terminal fields and the earlier metadata findings are preserved for the narrow record-repair run; no history rewrite, silent correction, manual database edit, or newly invented automatic VOID class is made.
- Pull request #23 remains held. Jimmy owns the code fix. Piboy owns the control-plane record path. The fresh actual-PR peer review is a separate terminal and is not satisfied by this candidate-branch audit.

## Required next work

- Self-dispatch the narrow hall-monitor #1309 record-repair run, preserving the WEAK audit result and the PR #23 HOLD. A same-turn cope audit of this ruling is dispatched separately. No merge, gate, anchor, answer-key, board-row, deploy, database edit, history rewrite, or vLLM change is ordered.

## Checks

- Format: git diff --check returned 0 for the audited commit and the new files. Identifier scan: new-file diff count=0; the tracked-tree first-hit scan has a sum of per-family file counts=19, with per-family counts 0, 2, 5, 3, 0, 0, 2, 1, 6, 0 in the scanner's declared order; the deliberate bad case fired and pre-existing hits remain branch items. Line wrap: the repository detector returned 0 for the new files and 1 for the deliberate bad case. Worktree cleanliness: zero porcelain entries are required after the commit and both remote readbacks. Narrow ruff check and ruff format --check remain failing on the exact PR changed-file population; targeted pure-Python recomputation assertions passed. Product and GPU tests were not run.
