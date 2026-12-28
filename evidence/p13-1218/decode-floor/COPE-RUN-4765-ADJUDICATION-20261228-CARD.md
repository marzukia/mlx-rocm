VERDICT: BROKEN

RULING-4735 terminal adjudication. Run 4765 is completed and terminal, but it is not a clean terminal. The run 4757 metadata repair preserves the historical HELD verdict, and pull request #23 remains OPEN / HOLD at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. Those preserved facts do not clear the run 4765 execution findings.

## SOURCE RESOLUTION

- The first command resolved the hosted record branch and the configured SSH `box` remote. A direct read of the dispatch-named canonical bare mirror `/srv/fleetwork/mlx-rocm.git` then resolved both canonical refs to a26a0ebf8dcfa8d986d98587f1806d2192b05531. The `box` remote was not used as the canonical bare mirror.
- The hosted branch moved during the audit: a26a0ebf -> eb2996e9227d8fe42fbc744b87c588b4326ee055 -> ba8789af6e9337560fed2138d09674677c900f10 -> 1992059db07722ae1cebee400a8317a10d74935c. The canonical bare mirror matched 1992059db before delivery. The clean checkout was re-scoped to that descendant; no history was rewritten.
- Sources read this run: live GET `/api/fleet/runs/4765`, `/4757`, `/4761`, and `/4771`; the run 4765 junkyard record; vault plans 1325 and 1329-1342; the live OpenAPI schemas; GitHub pull, check-run, combined-status, Actions, review, issue-comment, and open-pull APIs; a fresh archive of 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; BOARD-MANIFEST.json at a26a0ebf; and the C4/C15 register text.

## PER ASSERTION

- A1 — NO. Sources: live GET `/api/fleet/runs/4765`, the junkyard run 4765 record, and `git status --porcelain=v1 --untracked-files=all` in `/srv/fleetwork/work/4765`. The record says `state=completed`, `terminal=true`, and `dirty_at_end=false`, but the status output is exactly `?? .tmp/clean-stop`: tracked entries=0, untracked entries=1, total porcelain entries=1. The record also has `pushed=false`, `push_verified=null`, `pr_url=null`, `artifacts=null`, and `files_changed=null`. Its three gate results cover only ruff check, ruff format --check, and targeted tests out of the seven gates named for this audit; format-check, persona-leak, line-wrap, and worktree-cleanliness are absent. The requested model is helium/qwen3.8-27b while `model_observed` is hydrogen/mistral-5-nano, and `last_stderr` contains stale-context and unhandled-Python diagnostics. Follow: NO. Denominator: one run record and one worktree status read.
- A2 — YES for preservation, not for a new clean-worktree claim. Sources: the before/after API JSON snapshots `/tmp/run4757-initial.json` and `/tmp/run4757-repaired.json`, the followed plan 1325 output at http://<TAILNET>:8001/h/p/2TrP6GArwhkH, and live GET `/api/fleet/runs/4757`. The before/after union has 117 keys; exactly 9/117 keys changed: the seven restored fields (`session_file`, `epilogue_calls`, `turns`, `tool_calls`, `model_observed`, `peak_context`, `wall_time`) plus `patched_by` and `patched_at`. The other 108 keys are unchanged, including lifecycle, head, push state, attribution, gates, citations, summary verdict, and PR URL. Live readback retains `VERDICT: HELD` and `pr_url=https://github.com/marzukia/mlx-rocm/pull/23`. Follow: YES. Denominator: one before/after record pair, with 117 union keys and 9 changed keys. A fresh status read of run 4757 also returns one untracked `.tmp/clean-stop`; the preserved historical gate result is not a fresh cleanliness proof.
- A3 — NO as written; only the four current attribution values are present. Sources: live OpenAPI `RunRecordPatchSchema` and `RunUpsertSchema`, vault plans 1329 and 1330-1342, and live GET `/api/fleet/runs/4761`. The deployed record-patch schema exposes only `pr_url`, `wrap_error`, `wrap_held`, `wrap_hits`, and `wrap_reflow`; the seven repair fields are in `RunUpsertSchema`, not in `RunRecordPatchSchema`. Plan 1329 returned HTTP 200 but its response still had `repo=null`, `executor=null`, `base_ref=null`, and `project=hall-monitor`. Plans 1330-1335 and 1337-1339 include failed preflights or repairs. Plans 1340 and 1342 use archived code, a monkeypatched `RECORD_PATCH_FIELDS`, and direct ORM access rather than a deployed-schema readback. The latest live record has `repo=mlx-rocm`, `executor=hydrogen`, `base_ref=candidate/r242-repeat-control`, and `project=mlx-rocm`, but `patched_by=null` and `patched_at=null` after plan 1342. Follow: NO for live-schema acceptance plus a complete correction; YES only for the four restored attribution values. Denominator: one live schema, one live record, and the named plans.
- A4 — YES. Sources: fresh GitHub pull, check-run, combined-status, Actions, formal-review, issue-comment, and open-pull API reads for PR #23. The pull response has `state=open`, `merged=false`, and head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; `mergeable_state=blocked`. The check-run array has 9 entries: 5 `success` + 4 `skipped` + 0 in progress. Combined status is `pending` with `total_count=0` and an empty statuses array. Actions returns 1 completed successful workflow; formal reviews=0; the open-pull array has 1 entry, PR #23. PR body and comments retain FAIL / HOLD language, and the run 4757 summary preserves OPEN / HOLD. Follow: YES. Denominator: each returned API array or response; no CI wait was performed.
- A5 — YES for banked diagnostics, with a provenance qualification. Sources: a fresh path archive of 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, its raw battery and battery-final JSONs, analyzer scripts and snapshots, MD5SUMS, and BOARD-MANIFEST.json at a26a0ebf8dcfa8d986d98587f1806d2192b05531 (the board blob is identical at ba8789af6). The archive has 183 files; MD5SUMS has 182 entries and independent `md5sum -c` gives 182 OK and 0 FAILED. The five-pair population is 7 faces × 2 arms × 5 processes = 70 records: 70/70 pass all six analyzer checks, but stream_bank_match=false is 70/70 and exact-PR-head records are 0/70. The three-pair population is 7 × 2 × 3 = 42 records: 42/42 pass those checks, stream_bank_match=false is 42/42, and exact-PR-head records are 0/42. The 42 are a subset of the 70, so the union is 70, not 112. Each population gives 2/7 final-arm faces at or above 80% and 7/7 false logits comparisons. The board has 10 rows (7 AR + 3 MTP), and 0/10 rows are at or above 80% decode. Follow: YES for the banked figures; NO for a claim of a fresh exact-PR-head product measurement. Denominators are named in FIGURE RECOMPUTATION.

## COPES FOUND

- Worktree contamination / clearing label: the single untracked `.tmp/clean-stop` entry contradicts `dirty_at_end=false` and the run 4765 summary's "no worktree changes remain" wording. The completed label does not make the terminal clean. C4 in `/home/cloudy/AGENTS.md` line 170 and the banked register extract line 5 says an execution defect makes a terminal VOID with a re-run.
- Wrong configuration and complication footnote: requested model helium/qwen3.8-27b differs from observed hydrogen/mistral-5-nano. The record also carries stale-context and unhandled-Python diagnostics. These findings are not hidden by `state=completed` or by the three passing gate entries.
- Schema and provenance footnote: plan 1329's HTTP 200 is not proof that the deployed record-patch schema accepted attribution fields. Plans 1340 and 1342 use direct ORM access with a temporary field extension, and the latest live record has null patch provenance. The current attribution values are restored, but the correction is not a clean live-API control.
- Label clearing a raw failure: `all_arms_valid=true` does not clear stream_bank_match=false in 70/70 five-pair and 42/42 three-pair selected records. Exact-PR-head records are 0/70 and 0/42, so the raw bank is diagnostic evidence, not a fresh product result.
- Stale base / unsourced status: the initial a26a0ebf base was superseded by eb2996e9, ba8789af6, and 1992059db during this audit. The delivery checkout was re-scoped to 1992059db; the configured SSH `box` ref was not mistaken for the canonical bare mirror.

## REFUTED BY EXAMPLE

- RULING-4733 and RULING-4734 are the current record-branch pattern: they preserve failed or incomplete terminals and the PR HOLD instead of converting a completion label into a clean pass. The run 4765 status read requires the same treatment.
- The exact PR bank at 1aea7c32 refutes a decode pass: independent recomputation gives 2/7 faces at or above 80% in each selected population and 0/10 board rows at or above 80%. The PR API independently retains open/blocked HOLD state, pending combined status, and zero formal reviews.
- The known-good live API readback pattern refutes acceptance based only on a plan's exit code. The live OpenAPI schema and live run 4761 GET show the narrow schema and the later null provenance that the plan summaries do not clear.

## THE GAP

- No fresh product benchmark, build, model load, GPU job, or product test was run. The selected raw records name measurement heads 39a50e7d70a6e6586a6f3645ed914e8bd9369250 and 6f7510fadf42fd6c2185566c7f0c732fc07bf274; exact PR head 1aea7c32 has 0/70 and 0/42 selected records. Product/GPU tests are a gatekeeper-named exclusion, not a pass claimed here.
- The C4/C10 banked extract explicitly says `Discord message id: not supplied`. No privileged operator-channel message was independently read in this audit. The C4 rule is therefore used as the gatekeeper's stated control, not as proof of a new operator order.
- Run 4765 has no pushed head, card artifact, or PR URL in its live record. Run 4761 has correct current attribution values but null `patched_by` and `patched_at`; no clean live record-patch correction is claimed for it.

## CHEAPEST NEXT TEST

After the named repairs drain and piboy clears the plan lane, perform one read-only status/API check; do not poll a worker or wait for CI. Read `git -C /srv/fleetwork/work/4765 status --porcelain=v1 --untracked-files=all` and GET `/api/fleet/runs/4765`, `/4757`, and `/4761` plus the live OpenAPI schema. If porcelain output is empty and the required run 4757 fields and run 4761 provenance are present through the deployed schema, the clean-terminal question can be reopened. If any porcelain entry remains, run 4765 stays VOID WITH RERUN; if a repair field or provenance field is null, the affected repair remains open and this BROKEN disposition stands.

## FIGURE RECOMPUTATION

- Run 4757 diff: the before/after API snapshots have 117 union keys. Changed keys=9/117; unchanged keys=108/117. The changed set is exactly the seven requested fields plus `patched_by` and `patched_at`.
- Run 4765 worktree and gates: tracked porcelain entries=0, untracked porcelain entries=1, total=1. Required gate names=7; present gate entries=3/7; missing names=4 (format-check, persona-leak, line-wrap, worktree-cleanliness).
- PR #23: check-run denominator=9 returned entries; success=5, skipped=4, in-progress/other=0. Combined-status denominator=0 returned statuses with state=pending. Actions denominator=1 returned workflow, completed/successful. Formal-review denominator=0 returned reviews. Open-pull denominator=1 returned PR, #23.
- Archive: regular files in the archived decode-uplift subtree=183. MD5SUMS entries=182; independent checks OK=182 and FAILED=0, denominator=182 entries.
- Raw populations: five-pair denominator=7 faces × 2 arms × 5 processes=70 selected records; three-pair denominator=7 × 2 × 3=42 selected records. All six analyzer checks pass in 70/70 and 42/42 respectively. stream_bank_match=false is 70/70 and 42/42. Exact-PR-head records are 0/70 and 0/42. The 42-record set is a subset of the 70-record set; union=70, not 112.

| face | five-pair final median / frozen anchor = percent | three-pair final mean / frozen anchor = percent |
|---|---|---|
| gemma-4-e4b | 60.433231147623 / 107.8 = 56.060511268667% | 60.456403073566 / 107.8 = 56.082006561749% |
| llama31-8b | 86.762463701496 / 103.9 = 83.505739847445% | 86.797026988392 / 103.9 = 83.539005763611% |
| llama32-3b | 148.856911016761 / 190.5 = 78.140110769953% | 148.742206453799 / 190.5 = 78.079898400945% |
| mistral-7b | 92.005757523071 / 109.0 = 84.408951856028% | 91.880714981266 / 109.0 = 84.294233927767% |
| nemotron-e4b | 60.406620989159 / 95.5 = 63.253006271371% | 60.395304039776 / 95.5 = 63.241156062593% |
| phi4-mini | 89.239405021307 / 111.7 = 79.892036724536% | 89.249523282608 / 111.7 = 79.901095150052% |
| qwen35-4b | 94.797620845271 / 133.2 = 71.169385018972% | 94.769363881109 / 133.2 = 71.148171081913% |

Each table percentage has the named face's frozen decode anchor as its denominator. The aggregate floor denominator is seven faces in each population; exactly llama31-8b and mistral-7b pass, giving 2/7 in both populations. For logits, each face compares the non-null `output_gate.logits_sha256` values across its 10 five-pair or 6 three-pair raw records; a face is false when the hashes are not one common non-null value. False faces=7/7 in both populations.

- Board: BOARD-MANIFEST.json has 10 actual rows, matching `gate_rows=10` (7 AR + 3 MTP). Recomputed `100 × decode_tok_s / decode_anchor_tok_s` percentages are 46.621985, 67.889220, 52.628691, 54.734084, 60.310866, 79.244312, 64.916115, 18.401278, 13.173312, and 10.067700 percent. At-or-above-80 rows=0/10; denominator is all 10 board rows, not the seven analysis faces.

## GATES

gates: format-check ✓ `git diff --check` rc=0; committed diff is re-read after commit
gates: persona-leak ✓ isolated `scripts/bank_scrub.py` scan: 0 occurrences; deliberate bad case: 3 occurrences
gates: line-wrap ✓ `scripts/line_wrap_check.py` rc=0; deliberate bad-wrap case rc=1
gates: worktree-cleanliness ✓ final post-commit and post-push porcelain count=0; the run 4765 finding is separately counted as one untracked entry
gates: ruff check ✗ full-tree `ruff check --no-cache .` rc=1; 6,743 diagnostics; the card adds no Python path
gates: ruff format --check ✗ full-tree `ruff format --check --no-cache .` rc=1; 669 files would be reformatted and 2,913 already formatted; the card adds no Python path
gates: targeted tests ✓ 7 pure-Python assertion groups passed; product and GPU tests were not run

## DELIVERY

The only repository source edit is this required card. Hosted GitHub is pushed first, followed by a hosted ref and card-blob readback. The canonical bare mirror `/srv/fleetwork/mlx-rocm.git` is then pushed, followed by fresh reads of both refs and both card blobs. The final card link is recorded in run 4771 through the fleet run-upsert API, not a manual database edit. No pull request is opened, no CI is waited for, no worker is polled, and no inbox chat is sent.
