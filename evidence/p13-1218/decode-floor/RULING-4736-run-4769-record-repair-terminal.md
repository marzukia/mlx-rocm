# RULING-4736 — run 4769 record-repair terminal

VERDICT: VOID WITH RERUN as a clean terminal. The run 4762 metadata repair is verified at source, but run 4769 is not clean and cannot be accepted as a clean record-repair terminal. Pull request #23 remains HELD.

## Provenance and scope

Gatekeeper adjudication of run 4769, terminal record run 4769 (GET /api/fleet/runs/4769), read on 2026-12-28. The operator scope is mlx-rocm only; C4 and C15 apply. No gate, anchor, answer-key, board-row, merge, deploy, database, history-rewrite, or vLLM change is ordered by this ruling.

## Four-fetch performed

- Actual diff and commit: GET /api/fleet/runs/4769 returned state=completed, terminal=true, head=base_commit=a26a0ebf8dcfa8d986d98587f1806d2192b05531, branch=null, pushed=false, push_verified=null, pr_url=null, files_changed=null, and artifacts=null. The worktree has no tracked diff and git diff --check returned 0. Hosted GitHub and the canonical bare mirror both resolve candidate/r242-repeat-control to a26a0ebf8, which contains the run's head. Run 4769 produced no new evidence bank or terminal card.
- Files at the branch tip: the fresh git-archive extraction of exact pull-request head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 read for RULING-4735 contains 183 bank files; MD5SUMS has 182 entries and md5sum -c returned 182 OK and 0 failures. The exact pull-request diff from a68409628a769bb6d9ee3f14f82cfd6a63b69f55 contains 280 paths, 513770 insertions, and 17 deletions; git diff --check returned 0.
- Every CI and check status: pull request #23 at 1aea7c32 has nine check runs, five successful and four skipped, zero in progress, combined status pending with zero statuses, zero formal reviews, one completed successful Build and Test Actions workflow, and mergeable_state=blocked. Record head a26a0ebf8 returns zero check runs, pending combined status with zero statuses, three queued check suites, and zero Actions runs. No link-named check run was returned. Run 4769's own gate_results contain only ruff check, ruff format --check, and targeted tests, all marked pass; they do not include a passing worktree-cleanliness gate.
- Numbers against the banked baseline: independent reads of the before/after run 4762 API records show exactly nine changed keys: the seven requested metadata fields plus patched_by and patched_at. The current live readback is identical to the repaired record and preserves state=completed, terminal=true, head=18b5e09f6442a4c4bf29bf7c96c6c8fa9b5112f4, pushed=true, push_verified=true, repo=mlx-rocm, executor=hydrogen, base_ref=candidate/r242-repeat-control, project=mlx-rocm, pr_url, summary, and gate evidence. Fresh raw-bank recomputation gives 70 of 70 valid five-pair records and 42 of 42 valid three-pair records, with stream_bank_match=false in all 70 and all 42 respectively; both populations give 2 of 7 faces at or above 80% and 7 of 7 logits_match values false. The board manifest has 10 rows and 0 of 10 rows at or above 80% decode; its checker returns 0 while declaring mixed builds. These are banked diagnostics, not a fresh product measurement.

## Ruling

- The load-bearing execution defect is worktree contamination: /srv/fleetwork/work/4769 has one untracked entry, .tmp/clean-stop, while the terminal record says dirty_at_end=false and its summary says no worktree changes remain. C4 voids the terminal with a re-run. The requested model helium/qwen3.8-27b and observed model hydrogen/mistral-5-nano also disagree and are preserved as a configuration finding.
- The underlying run 4762 metadata values are verified and remain banked as a branch item. This ruling does not invent a new performance result, change the HELD audit verdict, or re-admit pull request #23 for merge.
- The repair's control-plane provenance is not clean: plan 1336 returned exit=0 after the #1317 stop, used an unclaimed admin token, and carried a near-dup failed fingerprint. Piboy's post-stop anomaly preserves the restored values but does not clear run 4769 or the open plan-lane anomalies. Hall-monitor #1317 and the Franky peer-review repair under #1311 remain open. No manual database edit or alternate path is used to clear them.
- Inline cope-class scan completed: the clearing label is rejected by the worktree read, the denominator recomputation is clean, no hardware-frame explanation or argument from absence is used, and the refs and numbers were read this turn. The same-turn independent audit was dispatched as run 4773, but it failed prepare; RULING-4737 banks that terminal. A fresh continuation audit is required before clearance.

## Required next work

After piboy clears the hall-monitor plan lane and the active repairs drain, self-dispatch one narrow verification run for run 4769. It must read back run 4762, preserve the HELD verdict and pull request #23 HOLD, leave zero porcelain entries, and record the exact API path and results. No silent retry, manual database edit, merge, deploy, history rewrite, or vLLM change is ordered. Run 4773 failed prepare; RULING-4737 banks that terminal. A fresh continuation audit is required before this ruling can be cleared.

## Checks

- git diff --check on the audited pull-request diff and the new ruling: 0.
- Board manifest checker: exit 0, 10/10 rows, with mixed-build warnings retained.
- New ruling identifier scan: diff count=0 across all four new/modified files; the deliberate bad case fired with one operator hit. Tree-level scan: 40 pre-existing hits and 0 new hits; per-family tree counts are box_lan=3, guest_models=1, operator=16, operator_home=11, personal_domain=6, tailnet=3, and all other families=0. Repository line-wrap detector: new files rc=0; deliberate bad case rc=1. Worktree cleanliness is required after the commit and both remote readbacks.
- No product or GPU tests were run for this metadata-only adjudication.
