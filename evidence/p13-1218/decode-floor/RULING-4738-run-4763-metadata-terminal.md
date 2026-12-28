# RULING-4738 — run 4763 metadata correction terminal

VERDICT: VOID WITH RERUN as a clean terminal. The run 4761 attribution values are verified at source, but run 4763 failed with exit-1 and is not a clean metadata-correction terminal. Pull request #23 remains HELD and its WEAK verdict is preserved.

## Provenance and scope

Gatekeeper adjudication of run 4763, terminal record run 4763 (GET /api/fleet/runs/4763), read on 2026-12-28. The operator scope is mlx-rocm only; C4 and C15 apply. No gate, anchor, answer-key, board-row, merge, deploy, database, history-rewrite, or vLLM change is ordered by this ruling.

## Four-fetch performed

- Actual diff and commit: GET /api/fleet/runs/4763 returned state=failed, terminal=true, kill_reason=exit-1, head=base_commit=15d320ea55413d09131d886b81d2617a3dedd68d, branch=null, pushed=false, push_verified=null, pr_url=null, files_changed=null, and artifacts=null. The worktree has no tracked diff and git diff --check returned 0, but it has one untracked entry, .tmp/clean-stop. The salvage ref fleetwork-salvage/4763 resolves to 765b9fe7ae48b20c94e0685dce2fde171df928c1. Hosted GitHub and the canonical bare mirror both resolve candidate/r242-repeat-control to ba8789af6e9337560fed2138d09674677c900f10, which contains the run's head. Run 4763 produced no new evidence bank or terminal card.
- Files at the branch tip: the fresh git-archive extraction of exact pull-request head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 read for RULING-4735 contains 183 bank files; MD5SUMS has 182 entries and md5sum -c returned 182 OK and 0 failures. The exact pull-request diff from a68409628a769bb6d9ee3f14f82cfd6a63b69f55 contains 280 paths, 513770 insertions, and 17 deletions; git diff --check returned 0.
- Every CI and check status: pull request #23 at 1aea7c32 has nine check runs, five successful and four skipped, zero in progress, combined status pending with zero statuses, zero formal reviews, one completed successful Build and Test Actions workflow, and mergeable_state=blocked. Pull request #24 returns 404 and is not an open pull request; the open-pull-request API returns only #23. Record head 15d320ea returns zero check runs, pending combined status with zero statuses, three queued check suites, and zero Actions runs. No link-named check run was returned. Run 4763's own gate_results contain only ruff check, ruff format --check, and targeted tests, all marked pass; they do not include a passing worktree-cleanliness gate.
- Numbers against the banked baseline: live API readback confirms run 4761 repo=mlx-rocm, executor=hydrogen, base_ref=candidate/r242-repeat-control, and project=mlx-rocm, while patched_by and patched_at are null and the WEAK/HOLD fields are preserved. Run 4751 retains its original null metadata and WEAK/HOLD fields. Plan 1342 subsequently nulled run 4761 patched_by and patched_at, so provenance is incomplete. Fresh raw-bank recomputation gives 70 of 70 valid five-pair records and 42 of 42 valid three-pair records, with stream_bank_match=false in all 70 and all 42 respectively; both populations give 2 of 7 faces at or above 80% and 7 of 7 logits_match values false. The board manifest has 10 rows and 0 of 10 rows at or above 80% decode; its checker returns 0 while declaring mixed builds. These are banked diagnostics, not a fresh product measurement.

## Ruling

- The load-bearing execution defects are the failed exit-1 terminal, the stale-extension-context error in the durable output, and the untracked .tmp/clean-stop file. The summary's completed and worktree-clean claims do not override the process state or the porcelain read. C4 voids the terminal with a re-run; the caveat does not make it clean. The requested model helium/qwen3.8-27b and observed model hydrogen/mistral-5-nano also disagree and are preserved as a configuration finding.
- The underlying run 4761 attribution values are verified and remain banked as a branch item. This ruling does not invent a new performance result, change the WEAK audit verdict, or re-admit pull request #23 for merge.
- The control-plane provenance remains open: plan 1340 restored attribution through a temporary record-patch view, plan 1341 failed with a syntax error, and plan 1342 nulled patched_by and patched_at while using an unclaimed POSTGRES_PASSWORD. Hall-monitor #1315 and #1317 and the Franky peer-review repair under #1311 remain open. No manual database edit or alternate path is used to clear them.
- Inline cope-class scan completed: the clearing label is rejected by the process and worktree reads, the denominator recomputation is clean, no hardware-frame explanation or argument from absence is used, and the refs and numbers were read this turn. The same-turn independent audit was dispatched as run 4776, but it failed prepare because the mirror lock stayed busy; RULING-4739 banks that terminal. A fresh continuation audit is required before clearance.

## Required next work

After piboy clears the hall-monitor plan lane and the active repairs drain, self-dispatch one narrow verification run for run 4763. It must read back runs 4761 and 4751, preserve WEAK/HOLD, leave zero porcelain entries, and record the exact API path and results. No silent retry, manual database edit, merge, deploy, history rewrite, or vLLM change is ordered. Run 4776 failed prepare; RULING-4739 banks that terminal. A fresh continuation audit is required before this ruling can be cleared.

## Checks

- git diff --check on the audited pull-request diff and the new ruling: 0.
- Board manifest checker: exit 0, 10/10 rows, with mixed-build warnings retained.
- New ruling identifier scan: diff count=0 across all five rulings; the deliberate bad case fired with one operator hit. Tree-level scan: 40 pre-existing hits and 0 new hits; per-family tree counts are box_lan=3, guest_models=1, operator=16, operator_home=11, personal_domain=6, tailnet=3, and all other families=0. Repository line-wrap detector: new files rc=0; deliberate bad case rc=1. Worktree cleanliness is required after the commit and both remote readbacks.
- No product or GPU tests were run for this metadata-only adjudication.
