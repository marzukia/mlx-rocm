VERDICT: WEAK

Audit target: RULING-4730 at d2b456c100028011e2fccf483df4aff39b230af9. The first command resolved hosted `origin` and canonical bare `/srv/fleetwork/mlx-rocm.git` to the same d2b456c100028011e2fccf483df4aff39b230af9 and used that tip as the base. PR #23 remains OPEN / HOLD at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The correction card's BROKEN disposition and the HOLD are supported; RULING-4730 is WEAK because its terminal-metadata preservation is incomplete.

## PER ASSERTION

- A1 — **NO for complete metadata preservation; YES for the completed/pushed, not-clean terminal distinction.**
  - Source read this run: GET `/api/fleet/runs/4750` (HTTP 200), `/home/hallmon/fleetwork/runs/4750/output.log`, hall-monitor issue #1309 and its recurrence comment, direct hosted and bare refs/blobs, and the correction card at b6d84406 and d2b456c10.
  - What it says: the record has `state=completed`, `terminal=true`, `head=b6d844060adcc1e9dac75753e0a1d9fa08d19b1b`, `pushed=true`, `push_verified=true`, `dirty_at_end=false`, a populated final summary/gate inventory, `pr_url_gap`, `pushed_head=null`, branch-only artifacts, and an `actor_fidelity` mismatch (`jimmyateworld` versus expected `cloudyfromff7`). The output has stale-context errors and unhandled Python exceptions; the record's Ruff check and format results are false. RULING-4730 names the PR gap, null pushed head, branch-only artifacts, and stale context, but does not preserve the actor-fidelity mismatch, unhandled Python exception, or failing Ruff values in its ruling.
  - Follow: completed delivery and the absence of a clean cope pass follow; the assertion that the terminal metadata findings remain preserved as a complete ruling does not.
- A2 — **YES.**
  - Source read this run: a fresh archive of exact PR head 1aea7c32, `analysis-v5.json`, `analysis-final.json`, all selected raw JSONs, frozen pins, RULING-4714, and public comment 8146155186; independent recomputation was performed from the raw values.
  - What it says: the five-process bank is the graded median population and the three-process file is a mean-based diagnostic population. Both recompute with zero invalid records and zero compared-field mismatches, both give 2/7 faces at or above 80%, and both give 7/7 false `logits_match` values. RULING-4714 makes the three-process population ineligible as a graded row.
  - Follow: the mixed-population explanation supports the correction card's BROKEN disposition of RULING-4729; it does not make the three-pair result a counterexample to the five-pair bank.
- A3 — **YES for disclosure; the PR body contains a separate stale-head branch item.**
  - Source read this run: unauthenticated and authenticated `pulls/23`, open-pull-request APIs, and check-run, combined-status, check-suite, Actions, and review APIs for PR head 1aea7c32 and record heads b6d84406 and d2b456c10.
  - What it says: both PR reads say open at the same head and base; unauthenticated `mergeable_state=clean`, authenticated `mergeable_state=blocked`. The PR head returns 9 check runs (5 successful, 4 skipped, 0 in progress), pending combined status with 0 statuses, 4 check suites (3 queued app suites and 1 completed successful Actions suite), 1 successful Actions workflow, 0 formal reviews, and 1 open PR. Each record head returns 0 check runs, pending status with 0 statuses, 3 queued app suites, and 0 Actions runs. No link-named check run was returned.
  - Follow: RULING-4730 discloses the credential-dependent views instead of collapsing them into one current-state claim. The PR body's older `current PR head: 2debeb94c63aa4d684fdb0a5e5c501bfed65f007` is not used as current-head evidence.
- A4 — **YES for run 4749 having no audit and for the HOLD; the raw performance values are banked context, not a fresh PR-head measurement.**
  - Source read this run: GET `/api/fleet/runs/4749`, absence checks for its run and worktree paths, the exact a68409628a769bb6d9ee3f14f82cfd6a63b69f55-to-1aea7c32 diff, a fresh bank archive and MD5SUMS, raw analyses and frozen pins, and the record-branch BOARD-MANIFEST.json.
  - What it says: run 4749 is `state=failed`, `terminal=true`, `kill_reason=prepare_failed`, with null output, worktree, head, artifacts, and gates and the embedded error `bare fetch failed (fsck timed out (377s))`; both filesystem paths are absent. The exact diff has 280 paths, 513770 insertions, and 17 deletions. The bank and board recomputations below support HOLD without claiming a new benchmark at 1aea7c32.
  - Follow: the assertion follows with that measurement-scope qualification. The known-good base is a diff comparison only.
- A5 — **YES for card preservation, linear history, and no newly invented automatic VOID label; CANNOT TELL for complete C4 provenance closure.**
  - Source read this run: the run 4750 record, commit parents and diffs for 2b67286e, b6d84406, and d2b456c10, RULING-4725, the live `/home/cloudy/AGENTS.md` C4/C10 lines, the banked register extract, and direct hosted/mirror card blobs.
  - What it says: 2b67286e adds the correction card, b6d84406 corrects its disclosure, and d2b456c10 is their direct child adding RULING-4730; hosted and bare blobs match. RULING-4725 retracts the recent C4-based labels for missing operator provenance. The live register still contains C4 text, while the banked extract discloses that no Discord message id was supplied.
  - Follow: the card is preserved and no history rewrite or new automatic VOID class is invented. Whether the live C4 text should be reactivated by a later operator-authorized order is not decided here.

## FIGURE RECOMPUTATION

- Base resolution: one hosted ref lookup and one canonical-bare ref lookup; both returned d2b456c100028011e2fccf483df4aff39b230af9, so the denominator is two lookups and the selected audit base is that one commit.
- Exact diff: denominator is every path in the a68409628a769bb6d9ee3f14f82cfd6a63b69f55-to-1aea7c32 diff: 280 files, 513770 insertions, 17 deletions; the product-code filter leaves 2 of those 280 paths. `git diff --check` returned 0.
- Archive integrity: the fresh PR-head bank archive has 183 files = 182 payload files + MD5SUMS. MD5SUMS has 182 entries; independent `md5sum -c` gives 182 OK and 0 failures, denominator 182 entries.
- Raw populations: the battery subtree has 56 pair JSON probes (7 faces × 8 current/revert directories), and battery-final has 35 (7 × 5), totaling 91. The selected five-pair denominator is 7 × 2 × 5 = 70 arm-process records; all 70 were read, with 0 invalid and 0 compared-field mismatches. The three-pair denominator is 7 × 2 × 3 = 42; all 42 were read, with 0 invalid and 0 mismatches. The original 56/70 whole-bank claim is therefore refuted without confusing raw-file count with selected-record count.
- Provenance denominator: the 70 five-pair records contain 35 records at 39a50e7d70a6e6586a6f3645ed914e8bd9369250 and 35 at 6f7510fadf42fd6c2185566c7f0c732fc07bf274; 0/70 name exact PR head 1aea7c32. The 42 three-pair records contain 21 + 21 older-head records; 0/42 name the exact PR head.
- Face percentages: for each row, the five-pair numerator is the median of five final `steady.decode_tok_s` values and the three-pair numerator is the mean of the first three; each denominator is that face's frozen `decode_tok_s` anchor in `harness/pins/llama-anchors-9070xt-1209.json`. The recomputed values are:

| face | five-pair median / anchor = percent | three-pair mean / anchor = percent |
|---|---|---|
| gemma-4-e4b | 60.433231147623 / 107.8 = 56.060511269% | 60.456403073566 / 107.8 = 56.082006562% |
| llama31-8b | 86.762463701496 / 103.9 = 83.505739847% | 86.797026988392 / 103.9 = 83.539005764% |
| llama32-3b | 148.856911016761 / 190.5 = 78.140110770% | 148.742206453799 / 190.5 = 78.079898401% |
| mistral-7b | 92.005757523071 / 109.0 = 84.408951856% | 91.880714981266 / 109.0 = 84.294233928% |
| nemotron-e4b | 60.406620989159 / 95.5 = 63.253006271% | 60.395304039776 / 95.5 = 63.241156063% |
| phi4-mini | 89.239405021307 / 111.7 = 79.892036725% | 89.249523282608 / 111.7 = 79.901095150% |
| qwen35-4b | 94.797620845271 / 133.2 = 71.169385019% | 94.769363881109 / 133.2 = 71.148171082% |

  The aggregate denominator is seven faces in each population: each gives 2/7 at or above 80% (llama31-8b and mistral-7b), and each gives 7/7 `logits_match=false`.
- Public comment: denominator is the seven face percentages in comment 8146155186. Six of seven match the three-pair values after two-decimal rounding; nemotron-e4b is the exception (comment 63.25%, three-pair 63.241156063% rounds to 63.24%, five-pair 63.253006271% rounds to 63.25%). This supports a denominator finding rather than a stale-measurement finding.
- Record board: denominator is the 10 rows in the record-branch manifest (7 AR + 3 MTP), not the seven analysis faces. Recomputed `100 × decode_tok_s / decode_anchor_tok_s` percentages are 46.621985, 67.889220, 52.628691, 54.734084, 60.310866, 79.244312, 64.916115, 18.401278, 13.173312, and 10.067700 percent; 0/10 rows are at or above 80%, and `gate_rows=10` agrees with the 10-row denominator.
- CI and PR surfaces: at PR head 1aea7c32, the check-run denominator is the returned 9-run array: 5 successful + 4 skipped + 0 in progress = 9, with 0 link-named runs. Combined status has an empty statuses array (`total_count=0`, `state=pending`). The suite denominator is 4 = 3 queued app suites + 1 completed successful Actions suite; the Actions denominator is 1 completed successful Build and Test workflow; formal reviews=0 and open PRs=1. At each of record heads b6d84406 and d2b456c10, the denominators are one API response per surface: 0 check runs, 0 statuses with pending state, 3 queued app suites, and 0 Actions runs.
- Terminal figures: run 4749 is one failed-prepare record; 377 seconds is its embedded timeout, not a new timing measurement. Hall-monitor issue #1307 is one wrap-held process record for run 4742: changed-files denominator 330 against cap 200, with 0 `wrap_hits` entries. It is not a clean-terminal exemplar.

## COPES FOUND

- Incomplete terminal-metadata preservation: RULING-4730 omits the run record's `actor_fidelity` mismatch, the output's unhandled Python exception, and the false Ruff gate values while calling the metadata findings preserved. Denominator: one run record, one output log, and one issue #1309 recurrence comment. The ruling correctly says not-clean, but does not carry all of those findings.
- Stale PR-body head (branch item): both PR API representations contain a body naming current head 2debeb94c63aa4d684fdb0a5e5c501bfed65f007 while `head.sha` is 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. Denominator: one PR body versus one API head. The audit uses the API head, not the body.
- Carried stale provenance / measurement scope: 0/70 five-pair and 0/42 three-pair selected records name exact PR head 1aea7c32. The correction card discloses this; RULING-4730 must not promote the archived values into a fresh PR-head performance result.
- No new wrong-denominator error was found in RULING-4730's quoted 70-record, 42-record, or 10-row figures; those figures independently recompute. The underlying RULING-4729 denominator error is correctly refuted.

## REFUTED BY EXAMPLE

- RULING-4714, recomputed finding 4 and Required next work, refutes use of the three-process `analysis-final.json` as a graded row: it has 3 entries per arm and the standing rule requires at least 5. The independent 70-record and 42-record reads confirm that this is a population distinction, not a missing-file explanation.
- The fresh archive's 182/182 MD5 checks and the raw recomputation refute the original 56/70 whole-bank denominator claim.
- Hall-monitor issue #1307 records `wrap_held=true` for run 4742 and therefore refutes using that terminal as a clean pass. The unauthenticated clean and authenticated blocked reads at the same PR head refute an unqualified current merge-state claim; neither view clears the independent HOLD.
- Known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55 is used only for the 280-path diff comparison. It is not a new performance result or a rollback run.

## THE GAP

- C4 provenance remains unresolved: the live register contains the automatic-void sentence, RULING-4725 retracts the recent labels for missing operator provenance, and the banked extract says `Discord message id: not supplied`. No warden-authorized operator message explicitly reactivating an automatic VOID class was read in this audit. The future terminal class is therefore not decided by this card.
- No source-corrected RULING-4730 addendum preserving the omitted metadata was read. Run 4747 also remains `ticket_not_visible_to_credential` (HTTP 404) for this credential, and its historical push command was not available; linear commit ancestry and this audit's fast-forward delivery are the available history evidence.
- No fresh product benchmark, model load, build, or GPU job was run. Full-tree Ruff was not run. The PR body's stale head remains a branch item because this audit does not edit the PR.

## CHEAPEST NEXT TEST

- Read: one warden-authorized GET `/api/fleet/runs/4750`, without polling a worker or waiting for CI.
- Expected if the record remains as read: its `actor_fidelity`, false Ruff gate values, `pr_url_gap`, and `pushed_head` remain visible, and a source-corrected RULING-4730 addendum must enumerate them before the metadata-preservation finding can close; the BROKEN correction disposition and HOLD remain unchanged.
- Expected if the record changes: re-read the exact head and output log, re-resolve hosted and bare tips, and re-score A1 rather than silently editing history. A changed terminal record alone does not clear the independently recomputed PR HOLD.

## CHECKS

- Format-check: `git diff --check` on the required card returned 0; the committed diff is re-read after commit.
- Persona-leak: the isolated added-line scan returned 0 hits over the card; the committed diff scan is repeated after commit.
- Line-wrap: `scripts/line_wrap_check.py` returned 0 on the card; a deliberate bad-wrap scratch case returned 1 as expected.
- Worktree-cleanliness: zero `git status --porcelain` entries are required and verified after the card commit and both remote readbacks; denominator is porcelain entries.
- ruff check: ✗ narrow exact-PR changed-file gate, 22 diagnostics over 20 head Python paths; the sole common base path has 4 diagnostics, and the 19 head-only paths account for 18. No full-tree Ruff result is claimed.
- ruff format --check: ✗ narrow exact-PR changed-file gate, 3 unformatted files over 20 head paths; the sole common base path has 1, and the 19 head-only paths account for 2.
- targeted tests: ✓ independent pure-Python assertions for both raw populations, floor/logits counts, board denominator, and public-comment comparison passed; product/GPU tests were not run.
- Delivery: hosted GitHub push is first, followed by a hosted ref/blob re-read; canonical bare push is second, followed by re-reads of both. The card link is recorded in run 4751 through the fleet API.

## SCOPE

Review only. No pull request was opened, no CI was waited for, no worker was polled, and no inbox chat was sent. No merge, deploy, direct database edit, history rewrite, frozen-anchor change, exactness-gate change, or vLLM change was made. The only repository source edit is this required card; the run record is updated through the fleet API.
