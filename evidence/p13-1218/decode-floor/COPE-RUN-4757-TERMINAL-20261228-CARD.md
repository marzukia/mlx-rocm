VERDICT: HELD

Audit target: `RULING-4732-run-4757-cope-terminal.md` on `candidate/r242-repeat-control`. The first command resolved hosted GitHub and bare `/srv/fleetwork/mlx-rocm.git` to `15d320ea55413d09131d886b81d2617a3dedd68d`; the worktree HEAD matched that base and was clean. This is a read-only judgement audit. The five cited assertions are re-derived below; open findings are not silently cleared and PR #23 remains OPEN / HOLD.

## PER ASSERTION

- A1 — YES. Source read this run: fresh `GET /api/fleet/runs/4757`, its recorded durable output `/home/cloudy/audit-4757/run-4757-output.log`, and hall-monitor #1309 comment `8148620721`. What it says: `state=completed`, `terminal=true`, `pushed=true`, `push_verified=true`, head `7882dfbb7c6f6f6042a9895b89204333f262cadc`; `session_file`, `epilogue_calls`, `turns`, `tool_calls`, `model_observed`, `peak_context`, and `wall_time` are null. The output carries `VERDICT: HELD`; the comment independently records the same terminal and thin fields. Follow: YES. Denominator: one run record, one output log, and one issue comment, not three runs.
- A2 — YES with the historical/current ref distinction. Source read this run: the first-command hosted `git ls-remote` and bare `rev-parse`, `git show --stat` for `7882dfbb…`, `44f143f4…`, and `15d320ea…`, both interval diffs, hosted raw card bytes, and the bare card blob. What it says: `6991850c…`-to-`7882dfbb…` adds only `evidence/p13-1218/decode-floor/COPE-RUN-4751-TERMINAL-20261228-CARD.md`; `7882dfbb…`-to-`44f143f4…` changes only the delivery reference from run 4751 to run 4757. Hosted and bare live refs both return `15d320ea55413d09131d886b81d2617a3dedd68d`; the hosted and bare `44f143f4…` card blobs have MD5 `095c1e9a2481b14364c40f1950296604`. Follow: YES. Denominator: two live refs, two interval diffs, and two card reads; the current tip is not represented as the historical run head.
- A3 — YES with the population and provenance qualifications. Source read this run: a fresh `git archive` of `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`, the `evidence/p13-1218/decode-uplift-f0c8` bank subtree, its `MD5SUMS`, raw `battery` and `battery-final` JSONs, both analyzer snapshots, `RULING-4714`, and `harness/pins/llama-anchors-9070xt-1209.json`. What it says: the bank subtree has 183 files (the whole-commit archive has 1413 files, a different denominator); `MD5SUMS` has 182 entries and `md5sum -c` gives 182 OK and 0 failures. Independent selection reads 70 five-pair records (`7 faces × 2 arms × 5 processes`) and 42 three-pair records (`7 × 2 × 3`), with 0 invalid records under the analyzer's six checks. `stream_bank_match=false` occurs in 70/70 and 42/42 selected records. Each population gives 2/7 final-arm faces at or above 80%, denominator seven faces, and 7/7 false `logits_match` values, denominator seven faces. Follow: YES. The 42 records are a subset of the 70, so the union is 70, not 112 independent records; the three-pair population remains diagnostic under RULING-4714, and these are banked values rather than a fresh PR-head product measurement.
- A4 — YES. Source read this run: `git diff --name-only` and `git diff --numstat` for `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`-to-`1aea7c32ca6caf222461c09082c18c3a3a0e1d02`, the product-tree diff, and `evidence/p13-1218/BOARD-MANIFEST.json` at the audited record tip. What it says: the exact diff has 280 paths and 280 numstat rows, 513770 insertions, 17 deletions, and 0 binary numstat rows; the product-tree filter leaves only `harness/f32_logits.py` and `mlx/backend/rocm/quantized/qmm.hip`. The board declares `gate_rows=10` and contains 10 rows; recomputing `100 × decode_tok_s / decode_anchor_tok_s` for every row gives 0/10 rows at or above 80%. Follow: YES. Denominator: 280 diff paths and ten board rows, not the raw bank's record count.
- A5 — YES. Source read this run: authenticated GitHub APIs for `pulls/23`, formal reviews, open pull requests, and commit check-runs, combined status, check-suites, and Actions runs by `head_sha` for the PR head and both the `44f143f4…` and live `15d320ea…` record heads. What it says: PR #23 is open at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02` with authenticated `mergeable_state=blocked`; its head has nine check runs = five successful + four skipped, all completed; combined status is pending with zero statuses; four check suites contain three queued app suites and one completed successful Actions suite; one successful `Build and Test` Actions workflow is returned; formal reviews=0; open-pull-request count=1. Each record head has zero check runs, pending combined status with zero statuses, three queued app suites, and zero Actions runs. Follow: YES. Denominator: each returned API array or response, not a claim that CI passed.

## RECOMPUTED NUMBERS

For each selected raw file, `wall = median(steady.decode_walls_ms)` and `rate = (gen_n − 1) × 1000 / wall`; `gen_n` is checked against the matching frozen-pin row and the raw `job_form`. The five-pair final numerator is the median of five final-arm rates; the three-pair numerator is the mean of the first three. Each percentage is `100 × numerator / the face's frozen decode_tok_s anchor`. Raw wall/rate mismatches=0 over 70 records and 0 over 42 records. The aggregate floor denominator is seven faces in each population, not the 70 or 42 arm-process records.

| face | five-pair numerator / frozen anchor = percent | three-pair numerator / frozen anchor = percent |
|---|---|---|
| gemma-4-e4b | 60.433231147623 / 107.8 = 56.060511269% | 60.456403073566 / 107.8 = 56.082006562% |
| llama31-8b | 86.762463701496 / 103.9 = 83.505739847% | 86.797026988392 / 103.9 = 83.539005764% |
| nemotron-e4b | 60.406620989159 / 95.5 = 63.253006271% | 60.395304039776 / 95.5 = 63.241156063% |
| qwen35-4b | 94.797620845271 / 133.2 = 71.169385019% | 94.769363881109 / 133.2 = 71.148171082% |
| llama32-3b | 148.856911016761 / 190.5 = 78.140110770% | 148.742206453799 / 190.5 = 78.079898401% |
| mistral-7b | 92.005757523071 / 109.0 = 84.408951856% | 91.880714981266 / 109.0 = 84.294233928% |
| phi4-mini | 89.239405021307 / 111.7 = 79.892036725% | 89.249523282608 / 111.7 = 79.901095150% |

Thus each population has exactly two faces at or above 80% (llama31-8b and mistral-7b), denominator seven faces, and seven false logits comparisons, denominator seven faces. The record-board calculation separately gives 0/10 rows at or above 80%, denominator ten board rows.

## COPES FOUND

- Wrong denominator / overlapping populations — the 42 three-pair records are a subset of the 70 five-pair records; the union is 70 arm-process records, not 112 independent records. The assertion states each population separately, so this is a disclosed qualification rather than a contradiction. Sources: fresh raw selection and `recompute-results.json` from this run.
- Mixed public-comment denominator — comment `8146155186` contains seven face percentages; six match the three-pair mean after two-decimal rounding and nemotron-e4b matches the five-pair median instead. Denominator: seven comment faces. The 2/7 floor and 7/7 false-logits results are unchanged in either population. Sources: the GitHub comment and fresh raw recomputation.
- Stale PR-body head — the authenticated PR body names `2debeb94c63aa4d684fdb0a5e5c501bfed65f007`, while `head.sha` is `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`. Denominator: one PR body versus one API head. The audit uses the API head and does not edit the body.
- Label clearing a failure — both analysis files say `all_arms_valid=true`, while `stream_bank_match=false` occurs in 70/70 and 42/42 selected records. The analyzer's six checks omit `stream_bank_match`; denominator is selected raw records. This does not contradict A3's analyzer-specific zero-invalid result, and the battery finding stays open.
- Unsourced status / stale next-work label — RULING-4732 says to self-dispatch a narrow run 4757 repair, but fresh `GET /api/fleet/runs/4765` returns `state=running` with a `requested_chain` naming run 4757 and this ruling; hall-monitor comment `8148806502` already reports that repair queued. Denominator: one ruling next-work bullet versus one run record and one issue comment. This is a current-status finding, not a contradiction of the historical commit assertions.
- Record attribution — fresh `GET /api/fleet/runs/4761` returns `project=hall-monitor`, `repo=null`, `executor=null`, and `base_ref=null` while its branch and head refer to the run 4751 record work; hall-monitor comment `8148704914` calls it misattributed and not a clean terminal. RULING-4732's statement that run 4761 preserves the WEAK verdict and PR HOLD is supported by its summary, but is not a clean-repair claim. Denominator: one run record and one issue comment.

## REFUTED BY EXAMPLE

- RULING-4714 makes the three-process analysis diagnostic and ineligible as a graded row; the five-process bank and frozen anchors are the graded comparison facts. The fresh 42-record read confirms a population distinction, not missing raw files, and does not refute the 70-record five-pair bank.
- Known-good base `a68409628a769bb6d9ee3f14f82cfd6a63b69f55` is used only for the exact diff comparison. It is not presented as a new performance result or a rollback run.
- Hall-monitor #1307 and comment `8147912872` record an unclean context-threshold handoff and the absence of a clean cross-agent peer-review terminal. The wrap-held exemplar does not prove a clean terminal.
- The invented-gate charge is refuted by `evidence/p13-1218/operator-orders/2026-12-28-merge-trigger.md`, which quotes the operator: “the trigger this time is 80% decode across the board with no gate changes nothing e lse.” The 80% trigger is therefore operator-sourced, not a gatekeeper invention.

## THE GAP

- C4 provenance remains unresolved. The live `/home/cloudy/AGENTS.md` contains C4 at line 170 and C10 at line 182; RULING-4725 retracts C4-based labels for missing operator provenance; the banked extract `evidence/p13-1218/operator-orders/gatekeeper-register-c4-c10-20261228.md` discloses `Discord message id: not supplied`. Denominator: one live gatekeeper file, one ruling, and one extract. This audit does not silently close that gap or invent an automatic VOID order.
- No fresh product benchmark, build, model load, or GPU job was run. The selected raw records name older heads `39a50e7d70a6e6586a6f3645ed914e8bd9369250` and `6f7510fadf42fd6c2185566c7f0c732fc07bf274`; exact-PR-head records are 0/70 and 0/42, with denominators equal to the selected arm-process records. The bank remains context, not a fresh PR-head performance result.
- Run 4757's thin terminal metadata and false Ruff results remain findings. The separate repair run 4765 was `state=running` at this audit read; no clean repair or populated terminal record is claimed.
- Named exclusions asserted by the brief were not independently adjudicated or changed: frozen anchors, the exactness gate, vLLM, merge, deploy, database edit, and history rewrite.

## CHEAPEST NEXT TEST

Read once `GET /api/fleet/runs/4765`, the separate run 4757 repair, without polling a worker or waiting for CI. If it returns completed, pushed, correct mlx-rocm attribution, non-null terminal metadata, and a verified repair artifact, the repair can be closed while the historical run 4757 nulls and the PR HOLD remain. If it remains running, has null or misattributed fields, or lacks a verified artifact, the repair stays open and this HELD does not become a clean pass; re-score the affected ruling if the source contradicts A1–A5.

## CHECKS

- Format-check: `git diff --check` on the required card and committed diff returned 0.
- Persona-leak: isolated added-line scan returned 0 hits over the required card's added lines; the deliberate bad case fired on one test line.
- Line-wrap: `scripts/line_wrap_check.py` returned 0 on the card and 1 on the deliberate bad case.
- Worktree-cleanliness: zero `git status --porcelain` entries after the commit and both remote readbacks; denominator is porcelain entries.
- ruff check: ✗ narrow exact-PR changed-file gate, 22 diagnostics over 20 head input paths versus 4 over 1 common base path. No full-tree Ruff result is claimed.
- ruff format --check: ✗ the same narrow gate has 3 unformatted files over 20 head input paths versus 1 over 1 common base path.
- targeted tests: ✓ 7 pure-Python assertion groups passed; product and GPU tests were not run.
- Delivery: hosted GitHub push first with ref/blob re-read, then bare-mirror push with fresh reads of both; the final card link is recorded in run 4762 through the fleet API.

## SCOPE

No pull request was opened, no CI was waited for, no worker was polled, and no inbox chat was sent. No merge, deploy, direct database edit, history rewrite, frozen-anchor change, exactness-gate change, or vLLM change was made. The only repository source edit is the required card; the run record is updated through the fleet API.
