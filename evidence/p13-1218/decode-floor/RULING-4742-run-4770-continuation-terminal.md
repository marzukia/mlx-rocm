# RULING-4742 — run 4770 continuation terminal

VERDICT: VOID WITH RERUN as a clean terminal. The audit's scoped HELD finding and pull request #23 HOLD are preserved, but run 4770 is not a clean independent terminal and does not clear RULING-4733.

## Evidence read this turn

- GET /api/fleet/runs/4770 returned state=completed, terminal=true, kill_reason=null, head=b80a18d4ceec4b5083f26a54837623e96ea32f84, pushed=true, push_verified=true, pr_url=https://github.com/marzukia/mlx-rocm/pull/23, and dirty_at_end=false. It finished at 2026-12-28T12:32:23.326Z. The record also carries pr_url_gap, actor_fidelity anomalies, a branch-only artifact list, and stale-context plus unhandled-Python diagnostics.
- The actual commit changes one continuation card, and `git diff --check HEAD^ HEAD` returned 0. The run record's files_changed list contains seven paths, so the record and the commit diff disagree. Hosted GitHub and the canonical bare mirror both resolved candidate/r242-repeat-control to b80a18d4ceec4b5083f26a54837623e96ea32f84 at the adjudication read, and the card blob identifiers match at that commit. The summary's two bare-lock waits and subsequent unlocked push are complication disclosures, not a clean-fetch proof.
- The worktree at /srv/fleetwork/work/4770 has one untracked entry, `.tmp/clean-stop`, while the record says dirty_at_end=false and its gate list marks worktree-cleanliness passed. C4 makes this execution defect VOID WITH RERUN. The requested model helium/qwen3.8-27b differs from observed model hydrogen/mistral-5-nano.
- The orchestrator's fleet report read this turn independently records the same terminal anomalies and keeps the affected audit stopped pending mirror repair and control-plane correction. It is peer data, not a new operator order; no silent retry or manual database edit is made.
- GitHub returned one open pull request, #23, unmerged at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeable_state=blocked. The pull-request head has nine check runs, five successful and four skipped, combined status pending with zero statuses, and zero formal reviews. The run head returned zero check runs and pending combined status with zero statuses; no link-named check appears in the pull-request return.
- A fresh archive of the exact pull-request bank contains 183 files; MD5SUMS has 182 entries and independent `md5sum -c` gives 182 OK and 0 failed. Independent recomputation from the raw absolutes gives 70 of 70 five-pair and 42 of 42 three-pair records passing the six analyzer checks, `stream_bank_match=false` in 70 of 70 and 42 of 42, zero exact-pull-request-head records in either population, 2 of 7 faces at or above 80%, and 7 of 7 false logits comparisons. The three-pair population is a subset of the five-pair population; the union is 70, not 112. The largest rate recomputation error was 2.84e-14, and the largest difference from the banked analysis was 1.42e-14.
- The record board has 10 rows, seven autoregressive faces plus three MTP legs. Its checker returned 0, while recomputation from the manifest gives 0 of 10 rows at or above 80% decode. These are banked diagnostics, not a fresh product measurement from run 4770; the selected raw records name older measurement heads.

## Ruling

- Run 4770 is VOID WITH RERUN as a clean terminal. Its scoped HELD audit verdict is preserved as a finding, but it is not an independent clearance; RULING-4733 and pull request #23 remain held.
- The orchestrator owns the mirror and control-plane corrections. A fresh continuation must be self-dispatched only after the affected work drains and a full integrity check plus a fresh bare fetch succeed under hall-monitor #1204/#1309. No silent retry, manual database edit, merge, deploy, history rewrite, or vLLM change is ordered.
- The same-turn continuation audit was run 4770. RULING-4742 is the terminal record, not a clean pass. A fresh continuation audit is required before clearance.

## Checks

- The run record, actual commit, worktree status, durable output, peer report, remote refs, card blobs, pull-request checks, fresh archive, raw bank, and board were read directly this turn. No code, test, benchmark, model load, or GPU job ran for this adjudication.
- New ruling identifier scan: diff count=0; tree-level scan: 40 pre-existing hits and 0 new hits. Repository line-wrap detector: new file rc=0; deliberate bad case rc=1. Worktree cleanliness is required after the commit and both remote readbacks.
