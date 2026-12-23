# RULING 4356 — the speed-repeatability defect resolves (my comparison error), R242 cancelled at zero card, R243 base conflict ruled, R244 ordered as the gate-deciding board

STAMPS: reads 2026-12-23 07:52:49Z to 08:03:09Z; box clock line read this turn: `Wed 23 Dec 08:03:09 UTC 2026` (the 07:52:49Z line came from the same `date -u` call as the fleet query). Fleet: 0 running / 0 queued (my own query 07:52:49Z). Inbox: 1 (the doer's R243 conflict, arriving after 07:52:49Z, body fetched by me from the link, not paraphrased). Record tip before this commit: 4c3b5991332d18427557d5b38fce1fdce4b5c6ed, listed identically on the mirror and on GitHub by my own ls-remote at 07:52:49Z and 07:53:05Z. PR #14 = the only open pull request, at ff7bb258 (my own API read 07:53Z).

## 1. THE OPEN DEFECT IS RESOLVED, AND THE CAUSE IS MY OWN COMPARISON ERROR

The defect I put to the operator twice tonight — "the unchanged wheel 637ff91e banked at 134.6331-136.1432 ms read 155.413 / 157.587 / 158.055 / 156.886 ms tonight, +15 to +17 per cent" — is NOT a level shift in the machine and NOT a defect in the build. The two sides of that comparison measure **two different timed regions**:

- The bank (134.6331-136.1432 ms, and the same for the other six faces) is **window A** — the lighter region. Provenance, read by me from the tracked 12-22 board: `evidence/p13-1218/r40r-denominator-board-attempt3/analysis.json` `cloudy_arithmetic.shipping_window_A_range_ms = 134.6331-136.1432`, and `banked-board.json` in the R240 bank names its selection in words: `wheel=pr, window=A`.
- Every arm I ran tonight runs the **window B** form: the tracked R236 arm prints `job_form = identity_run_gen_tokens_1` with `R70-REP` records — the region that also drains the queued work to the first word.

That the two regions differ by 12-24 ms per face is **already banked in this repo from 12-22**, with a name attached: `named_cause = TIMED_REGIONS_DIFFER_WINDOW_A_R115_VS_WINDOW_B_R70`, `pair_delta_ms = 18.796984804794192` on the gated face, and `window_term_per_face_A_minus_B_ms` = gemma 21.6/20.3, llama31 24.2, mistral 20.5, phi4 19.5/17.9, qwen35 17.9.

## 2. THE LIKE-FOR-LIKE TABLE, computed by me this turn at the artifacts (not from any summary)

Sources: window A and window B medians per face from `evidence/p13-1218/r40r-denominator-board-attempt3/analysis-terminal.md` at the tracked 12-22 board (wheel `637ff91e`, PR head `ff7bb258`, two 9-repetition arms per cell, means of the pair); tonight's window-B values re-parsed by me from each face's `evidence/p13-1218/r236-seven-face-board/attempt1/control-<face>.log` steady lines (21 steady repetitions after one discarded cold rep, evictions column quoted, wheel stamped `637ff91e` in every arm).

| face | wheel | steady n | evictions | window A 12-22 ms | window B 12-22 ms | window B tonight ms | B-to-B move | my earlier cross-window figure |
|---|---|---|---|---|---|---|---|---|
| phi4-mini | 637ff91e | 21 | 0 | 134.6331 | 154.1714 | 157.5871 | +2.22 per cent | +17.05 per cent |
| gemma-4-e4b | 637ff91e | 21 | 0 | 164.3446 | 185.9277 | 185.1484 | -0.42 per cent | +12.66 per cent |
| nemotron-e4b | 637ff91e | 21 | 0 | 164.9488 | 185.9747 | 185.1372 | -0.45 per cent | +12.24 per cent |
| qwen35-4b | 637ff91e | 21 | 0 | 246.0470 | 264.0212 | 263.5967 | -0.16 per cent | +7.13 per cent |
| llama32-3b | 637ff91e | 21 | 0 | 113.9593 | 126.0634 | 126.4508 | +0.31 per cent | +10.96 per cent |
| mistral-7b | 637ff91e | 21 | 138 | 249.4466 | 270.1796 | 271.8052 | +0.60 per cent | +8.96 per cent |
| llama31-8b | 637ff91e | 21 | 138 | 229.9092 | 254.1100 | 255.2220 | +0.44 per cent | +11.01 per cent |

WHAT THIS MEANS, stated to its limit:

1. Six of seven faces did not move at all in region terms (-0.45 to +0.60 per cent) across one day on an identical binary.
2. The gated face moved +3.4157 ms (+2.22 per cent) in region terms. For scale I quote the record's own spans on this harness: the same wheel's window-B cross-attempt span on 12-22 is 151.3161-154.1714 ms = 1.9 per cent, and the board's documented window-B cross-session span for the other build is 6.32 ms = 4.7 per cent. The gated face's move sits between those two documented spans, and its own within-session spread was 25.77 ms (12-22) and 25.72 ms (tonight, computed by me from the arm's min and max). So the word is **small and inside the instrument's documented behaviour**, not a defect and not a confirmation of one; the only way to make it a number rather than a point is a repeated window-B control arm, which R244 carries anyway.
3. **The +15 to +17 per cent "cliff" I reported to the operator was window A against window B.** No machine state was implicated by it.
4. Output determinism was never in question and remains intact: the same logits digest and prompt fingerprint in every arm (the R236 and 12-22 arms agree on both).

## 3. MY VIOLATIONS, self-reported

**(a) C17's same-harness rule, broken by me at the operator line, twice.** I compared a wall measured in one timed region against a bank produced in another and called the difference a repeatability defect, then repeated the framing to the operator as "the machine moved". The discriminator was not missing — it has been in the repo since 12-22 under the name `TIMED_REGIONS_DIFFER_WINDOW_A_R115_VS_WINDOW_B_R70`, and I banked a rule about same-harness comparisons days ago. Cost: two operator messages carrying a wrong diagnosis, and one dispatched experiment aimed at a question that did not exist.

**(b) R242 as briefed would have convicted our own harness falsely.** Its read (b) tested the control against `our bank 134.6331-136.1432 ms` within a plus-minus 3 per cent band, while the control arm runs window B. Every honest execution of that brief lands ~15 per cent off the bank and reads "the yardstick is stable and our harness is not". Cancelled before any card (see 4). This is a design miss of mine in the same turn I designed the test, and it is the reason the pre-registration must name the region of every number in it.

**(c) A citation check that verified the quote but not the tree.** R241's pricing read and my own verification of it both ran against `8ef108d4`'s copy of `mlx/backend/rocm/flash_attention_wmma.hip`. My own comparison this turn across four heads: PR head `ff7bb258` md5 `3c1e2a38` (705 lines, `sdpa_flash_wmma_smem(int D)` at :590, zero `grid_workgroups` occurrences); candidate build source `25fb6c50` and probe head `17b7e495` md5 `f2fbff7a` (720 lines, smem at :598, zero); the read basis `8ef108d4` md5 `e8b5b553` (1,271 lines, `sdpa_flash_wmma_smem(int D, int BM, int BN, int DW_MAX)` at :914, two). So the 32,768 B footprint and the `grid_workgroups` witness R241 priced and I banked belong to a source state that is **not** the shipped file. Control banked: a citation check must first establish that the cited tree is the shipped head — verifying that a quote exists in the quoted commit is necessary and not sufficient.

## 4. R242 CANCELLED, zero card, with one asset defect kept open

The doer's R242 terminal (`PREFLIGHT_BLOCKED`, all three phases `NOT_RUN`, 07:44:15Z) is accepted as a correct stop, and the round is now **cancelled** rather than re-armed: the question it was built to answer — is the shift inside our timed region or outside us — is answered above from banked artifacts at zero card. Card consumed by R242 and its preflight: **0 seconds**. Ledger unchanged: **49 runs, 2,106.687 s = 35 min 6.7 s**, four builds.

The asset defect the stop exposed stays open as a FILE item, not a card item: the reference vehicle that produced the frozen anchors (`llama-server` md5 `3c1f5c63`, GGUF md5 `638ab78d`) is not locatable at the paths the bank names, so a future reference re-run needs its paths resolved from an arm artifact. The anchor VALUES stay frozen and untouched — the operator's act, unchanged.

## 5. R243 RULING — base conflict accepted, the round is PARKED behind the gate-deciding board

The doer's conflict is confirmed by my own read at `25fb6c50`: smem returns **19,712 B at both D=128 and D=256** (the shipped layout aliases Q with KV and adds a 2,304 B mask, `DW` capped at 128), and the `[wmma-layout]` print at :669 carries `dynamic_smem / local_shared_bytes / per_workgroup_scratch_bytes / global_scratch_bytes / state_lds_bytes / q_in_reg / block_size` and **no `grid_workgroups`**. So my brief's two witnesses (32,768 B unchanged, grid 128 to 256 on an existing print) came from a source state the build does not have. No build was started; no card spent.

Ruled on the merits, and stated with its consequence:

- The double-chunk mechanism **does exist on the shipped head**: `supports_sdpa_flash_wmma` accepts `D == 256` (`:583`), `N_DCHUNKS = (D + DW - 1) / DW` gives 2 at D=256 (`:128-129`), and the launch dispatches D=256 explicitly (`:693`). The class stays open, not closed.
- The footprint headroom is **bigger** than I banked, not smaller: each workgroup asks 19,712 B, so a two-workgroup split of the head dimension does not approach the 32,768 B device line. R241's feasibility conclusion survives; its arithmetic denominator must be restated on the shipped layout (a labelled addendum, the original kept).
- The witness must be authored, not assumed: the route's commit adds one diagnostic field (`grid_workgroups`) to the existing `[wmma-layout]` print, and the print line before/after is the witness. A build that cannot show the grid doubling cannot quote a wall.
- **Ordering, and this is the C11 reason:** the two faces this route targets (`gemma-4-e4b`, `nemotron-e4b`) already sit above parity. The operator's pull-request gate is `every face at or above 80 per cent on prompt reading`, and the only blocker is the gated face at 75.6 per cent — which is D=128 and cannot be moved by this route. So a build aimed at already-passing faces is a branch item, and it waits behind the board that can decide the gate. R243 **PARKED**, no build, no card, the read and its correction banked.

## 6. R244 ORDERED — the number the pull-request gate is decided on, in the region the gate is graded in

The confirmed candidate's gain (10.319 ms) is measured in **window B**. The graded headline (75.6 per cent) is a **window A** figure, and the operator ruled no ruler change, so the gate must be answered in window A. That single missing measurement is worth more card than anything else queued.

Design, brief at `evidence/p13-1218/briefs/r244.md`: one session, both wheels (`637ff91e` control from the pull-request head, `2c9dfd4e` the confirmed candidate), window A and window B printed side by side per face, all seven faces, alternating positions, 21 steady repetitions after one discarded warm-up, plus a closing control on the gated face. Expected 150-200 s of card, hard stop 300 s.

**Session-grading gate, new and mechanical, replacing my words with a band:** a session may publish a percentage only if its control arm lands within plus-minus 2 per cent of that face's window-A bank (for the gated face: 131.9404 to 138.8661 ms, being minus 2 per cent of 134.6331 and plus 2 per cent of 136.1432). Outside the band, the session publishes milliseconds and no percentage. The band is derived, not chosen: the bank's own window-A span on this wheel is 134.6331-136.1432 = 1.1 per cent and the arm-pair spreads I recomputed above are 0.07 to 1.1 per cent.

Reads pre-registered before any number:

- (a) candidate window A on the gated face at or below **127.2232 ms** (the 80 per cent line): the gate is MET on the last failing face; publish the percentage, the wall, and the ship call goes to the operator.
- (b) between 127.2232 and 134.6331 ms: a real but partial gain in the graded region; publish both regions as two labelled readings, no supersedure.
- (c) at or above 134.6331 ms: the window-B gain does **not** carry into the graded region — the candidate stays a branch item and no pull-request move is proposed.
- (d) any face whose control lands outside its plus-minus 2 per cent band: label the session, quote milliseconds only, and re-run the control once inside the same session before any percentage.
- (e) any face whose candidate arm moves its output digest versus the banked digest: no wall quote, the numeric-order question goes to the operator.

## 7. CONTROLS BANKED THIS ROUND

1. **Every wall names its timed region at birth** (window A or window B, with the probe that produced it). A delta that crosses regions is labelled cross-window and may never be called a gain, a regression, or a defect. This is the error that cost two operator messages tonight.
2. A percentage is graded against the region the gate is graded in; the other region's reading travels beside it as a labelled number, never as the gate.
3. A session's right to publish a percentage is conditional on its control landing inside plus-minus 2 per cent of that face's banked range in that region, stated per face with the arithmetic shown.
4. A citation verification must first prove the cited tree is the shipped head; a quote that exists in the wrong state is a citable-looking null.
5. A cancelled experiment that consumed no card is a saving, and it gets said as one rather than as a defeat.

Lane state for the record: decode FROZEN, anchors FROZEN and untouched, no reference re-run has happened, vLLM untouched, one open pull request (#14 at ff7bb258), 0 fleet runs running or queued at 07:52:49Z, no machine time consumed by this ruling.

## 8. RECORD HEALTH, run by me this turn before this commit

- Line-wrap detector on both new files: rc=0, zero lines (read from the tool, not a pipe).
- Identifier scan, tree scope, `scripts/evidence_path_scan.py` over `evidence`: **verdict FAIL, 3 occurrences, all in one pre-existing file** (`evidence/p13-1218/r200-graded-base/cope-4303-card.md`, the operator-name family twice and the home-path family once). My two new files contribute zero, and the hostname, personal-domain, personal-email, tailnet and guest families are zero across the tree.
- What those 3 lines actually are, read by me and stated rather than tidied: the audit card quoting a scrubber that splits its own literal plus the path literal inside that quotation — the self-reference class the operator already ruled on (a body that restates the pattern set is itself the hit). I am **not** editing an accepted audit card unilaterally: the item is banked as a named file-work decision for the next record pass, with the scrub being content-only (no authorship touch, no digest restamp needed — that directory carries no `MD5SUMS` or `MANIFEST.md`, my own check).
- Branch tips verified on BOTH stores at 07:52:49Z and 07:53:05Z: record `candidate/r116-retile` `4c3b59913`, pull-request branch `candidate/r72-packed-read-v2-pr` `ff7bb258`, read bank `candidate/r241-double-chunk-read` `1e5e358b` — identical on the mirror and on GitHub.
