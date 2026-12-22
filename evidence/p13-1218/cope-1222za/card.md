# COPE-1222ZA - R40r denominator board + the window-A recommendation (2026-12-22, mlx-rocm)

Adversarial audit of the gatekeeper's ruling set, run off his context. Every
statement below was re-derived from files read this run; his labels were treated
as unconfirmed data. The frozen anchor VALUES were not re-derived against the
reference engine and not re-stamped; no build, no GPU, no run, no PR.

## VERDICT: BROKEN

Two load-bearing assertions are contradicted by the bank, and one of them changes
a published verdict class:

1. A5 (the window-term accounting) is arithmetically right per delta and wrong in
   composition: the 6.5615 ms second-token term is NOT inside the 17.0055 ms
   A-to-B gap (the gap is measured at max_tokens=1 in both windows; the second
   token exists only in a max_tokens=2 job). Accounted share is 44.2 percent, or
   55-58 percent with the banked 1.86-2.32 ms next-step enqueue; the remainder is
   7.17-7.63 ms = 42-45 percent, not 2.93 ms = 17.2 percent. The status attached
   to it is MEASURED_WITH_SMALL_REMAINDER (GATE-CHANGELOG.md:666).
2. A6 (the recommendation) fails on the anchor's own form. Window A is not the
   prompt-evaluation window: every window-A rep banks phase_ms, and steady-rep
   medians show 14.2-16.6 ms of generation work (first_decode_enqueue +
   first_token_sync) inside every graded window-A wall. Recomputed on the
   reference's form (prompt evaluation only) the phi4 shipping/window-A cell moves
   from the published 74.76-75.60 percent FAIL to 80.5-86.8 percent CLEARS, in all
   four banked shipping cells - a class change, from fields already in the bank,
   at zero GPU cost. So "grade on window A" does not buy the fair denominator;
   it buys 10 percent of it and leaves the same form error in place.
3. A4 is wrong by one face: the fast state changes the ANSWERS (token stream +
   token ids) on 4 of 7 faces, not 5; the 5-of-7 datum is the score-fingerprint
   (logits) count, which the bank labels correctly and the ruling prose relabels.

A1's arithmetic and A3 (the anchor is prompt-only) survive and survive exactly.
A2 found two real token-count mismatches (no class change). A7 found nothing that
flips. A8: nothing restated, but window-A percentages were published with
CLEARS/FAIL gate words before the operator named the window.

---

## PER ASSERTION

### A1 - the four-cell board - PARTIAL (every figure re-derives; the labels do not)

Percentages recompute exactly from parity = 978 / 9609.1 = 101.77852 ms
(harness/pins/llama-anchors-9070xt-1209.json:30-34; 80 line = /0.8 = 127.22315):

- 101.77852 / 151.3161 = 67.26 ; / 154.1714 = 66.02 (shipping/window B)
- 101.77852 / 134.6331 = 75.60 ; / 136.1432 = 74.76 (shipping/window A)
- 101.77852 / 135.1171 = 75.33 ; / 141.4414 = 71.96 (fast/window B)
- 101.77852 / 118.7601 = 85.70 ; / 123.4954 = 82.41 (fast/window A)
- margins: 127.22315 - 123.4954 = 3.7278 ; - 118.7601 = 8.4631 (published 3.7277
  and 8.4631 - agrees to the last digit printed)

Each ms endpoint traced to per-run files (median_ms, steady, n=9), re-averaged:

- 151.3161 = mean(151.1966, 151.4356) evidence/p13-1218/r40k-paired-phi4/paired/
  pr-round1|2/results/phi4-mini.json
- 154.1714 = mean(153.8610, 154.4817) .../r40r-denominator-board-attempt3/
  raw/pr-B-phi4-mini-r1|r2/results/phi4-mini.json
- 134.6331 = mean(135.0640, 134.2022) .../r40r-denominator-board/
  raw/attempt2/raw/pr-A-phi4-mini-r1|r2/results/phi4-mini.json
- 136.1432 = mean(138.2996, 134.6096, 135.5203) .../r40m-invocation/
  raw/round1|2|3-A/results/phi4-mini.json
- 135.1171 = mean(133.4038, 136.8303) r40k-paired-phi4/paired/restored-round1|2
- 141.4414 = mean(142.6706, 140.2122) attempt3 raw/restored-B-phi4-mini-r1|r2
- 118.7601 = mean(117.3627, 120.1575) .../r40o-clears/raw/o1r1|o1r2
- 123.4954 = mean(123.7160, 123.2748) attempt3 raw/restored-A-phi4-mini-r1|r2

Wheel mapping (my prime suspect, cleared): PROVENANCE.md:4-7 PR_WHEEL_MD5
637ff91e... at PR_HEAD ff7bb258; RESTORED_WHEEL_MD5 0af191d9... at
RESTORED_HEAD 573233c9 (= "R40i: restore known-good attention kernel", a CHILD of
the PR head; git log 573233c9 -1 parent ff7bb258; the whole diff is
mlx/backend/rocm/flash_attention_wmma.hip, 37 insertions / 169 deletions). The
lane's own naming is consistent: r40q/ruling.md "Shipping uses PR wheel 637ff91e
...; fast uses restored wheel 0af191d9 ... with MLX_ROCM_R159=1". So shipping =
the PR as it stands, fast = the known-good restore + the route flag. NOT swapped.

Where the labels fail:

- "each a cross-session range, never a best arm": the endpoints are session
  MEANS of round medians, so the per-round medians never reach the board. The
  underlying cell medians are wider: fast/A 117.3627-123.7160 (published
  118.7601-123.4954), fast/B 133.4038-142.6706 (published 135.1171-141.4414),
  shipping/A 134.2022-138.2996 (published 134.6331-136.1432), shipping/B
  151.1966-154.4817 (published 151.3161-154.1714). Every published range is
  narrower than the cells it claims to span.
- grading statistic: mean > median in 8/8 phi4 cells (right-skewed). On the mean
  basis the CLEARS margin falls from 3.7278-8.4631 ms to 1.98-6.61 ms
  (attempt3 restored-A mean 125.2023; r40n 123.4456; r40o-O1 120.6088).
  Class survives, margin roughly halves; the within-cell steady spread is
  13-83 ms.
- "CLEARS the 80 line" is the prefill milestone only. The operator's parity bar
  is ">=100% - all faces, both legs" (GATE-CHANGELOG.md:22) and the 80 percent is
  the prefill milestone (GATE-CHANGELOG.md:296, op 12-19 verbatim "the target was
  80% min across prefill first"). Both bars stand; no phi4 cell in any window or
  wheel reaches 100 percent, and the board prints no comparison against it.
- the fast/A cell is the RESTORED wheel: the state that clears is a branch-only
  head plus MLX_ROCM_R159=1, not the PR with a different window.

### A2 - denominator vs the job - PARTIAL (formula yes; it does not match the job on two faces)

Formula confirmed in the bank: analysis.json arms carry anchor_prefill_ms and
line_80_ms per face; cloudy_arithmetic states parity = prompt_n / prefill_tok_s.
Job token counts (prompt_tokens in each per-run file and in
scripts/expected_pins.json) against pins prompt_n:

- phi4-mini 978 = 978 OK; llama32-3b 1021 = 1021 OK; gemma-4-e4b 982 = 982 OK;
  nemotron-e4b 982 = 982 OK; qwen35-4b 1005 = 1005 OK
- llama31-8b 1022 vs pins 1021 MISMATCH: parity 1022/2879.7 = 354.8981 vs the
  graded 354.5508 (+0.3473 ms). Best cell 223.8259 ms: 158.40 -> 158.54 percent
  (+0.14 pp). Line 443.1885 -> 443.6226.
- mistral-7b 1079 vs pins 1077 MISMATCH: parity 1079/4197.9 = 257.0333 vs
  256.5568 (+0.4765 ms). attempt-2 cell 249.2273 ms: 102.94 -> 103.13 percent
  (+0.19 pp). Line 320.6961 -> 321.2916.
- No face changes verdict class: the two mismatched faces sit 25-58 percent away
  from their lines; the only failing face (phi4-mini) is token-matched, so the
  published phi4 percentages are token-consistent and the recommendation is not
  distorted by this.
- two parities are in the record for phi4: 101.778 (analysis.json
  anchor_prefill_ms, line_80_ms 127.2225) and 101.77852 (= 978/9609.1, the
  changelog basis, line 127.22315). 0.0005 ms apart; immaterial, but it is two
  denominators, not one.
- the prompt is not the anchor's prompt bytes: arm prompt_sha256 959d99f8... vs
  pins prompt_sha d28eebd.... Same token count by construction
  (harness/run.py:261-300, chat_closed_ids template parity). The board's
  percentage is a same-token-count comparison, not a same-prompt comparison.

### A3 - the reference anchor is prompt-only - YES

harness/pins/llama-anchors-9070xt-1209.json:23-35 (the Phi-4-mini row) carries
prompt_n 978, gen_n 512, prefill_tok_s 9609.1, decode_tok_s 111.7, prefill_ms
"101.778", eval_ms "4584.753" as SEPARATE fields.

- 978 / 9609.1 x 1000 = 101.77852 = prefill_ms to 5e-4 -> prefill_ms is the
  prompt-evaluation wall
- 512 / 111.7 x 1000 = 4583.71 = eval_ms (0.02 percent) -> eval_ms is
  generation-only and EXCLUDES prefill (eval_ms - prefill_ms = 4482.98 is not the
  generation time either)
- the same identity holds on all seven rows (e.g. Llama-3.2-3B 475/190.5 =
  2493.44 vs eval_ms 2493.577; Mistral 300/109.0 = 2752.29 vs 2751.725;
  Llama-3.1-8B 463/103.9 = 4456.21 vs 4456.561; Gemma 512/107.8 = 4749.54 vs
  4749.136; Qwen3.5-4B 512/133.2 = 3843.84 vs 3845.061; Nemotron 512/95.5 =
  5361.26 vs 5364.060)

FORM of the reference run, from its own fields (not the gatekeeper's summary):
class line "ROCm RX 9070 XT (same card as our arm), -ngl 99, f10ff3b tree
build-rocm" (:2), build b1-f10ff3b, threads 8, GGUF weights (phi4 =
Phi-4-mini-instruct.Q8_0.gguf, md5 638ab78d...), one shared prompt_sha d28eebd...,
per-row prompt_n / gen_n / prefill_tok_s / decode_tok_s / prefill_ms / eval_ms,
gen 512 at the class level (:4). provenance (:last): the only llama anchor on the
record, banked 12-09 by operator order; the CPU arm is VOID-REJECTED.

The value used as parity IS the prompt-evaluation figure and it carries no
generation work. A6's premise on the anchor side is therefore safe - and the
burden falls entirely on the numerator, which is where A6 breaks.

### A4 - "the fast route changes the answers on exactly five of seven faces" - PARTIAL (4 of 7)

Recomputed from the per-run output_gate blocks in the 51 attempt-3 result files
(logits_sha256, stream_sha, identity_1token.stream_sha, generated_token_ids),
pr wheel vs restored wheel, per face:

- phi4-mini logits db90f032 -> 6fe69fcf MOVE; stream8 adc48af7 -> 8d3892b7 MOVE;
  stream1 3cb65cad -> bd94717d MOVE; token ids MOVE
- llama31-8b 61910038 -> 53727869 MOVE; 96a3c485 -> 77ccdd0f MOVE; token ids MOVE
- llama32-3b 11488eff -> f2b2f827 MOVE; 203d4322 -> 22911df1 MOVE; token ids MOVE
- mistral-7b 99f46d99 -> b97afc84 MOVE; 1f9c64a3 -> 6c0a10a6 MOVE; token ids MOVE
- qwen35-4b 64507d17 -> fc3d7b44 MOVE, but stream8 692de18e SAME, stream1 fde7e47b
  SAME, token ids SAME -> the ANSWERS did not move
- gemma-4-e4b 60d21dde SAME, 983936ba SAME, tokens SAME (as claimed)
- nemotron-e4b c5d04a6c SAME, 983936ba SAME, tokens SAME (as claimed)

Recount: 5 of 7 score fingerprints move; 4 of 7 answer streams move. The bank
itself labels the block correctly (analysis.json cloudy_arithmetic.exactness.
different_score_fingerprints); the "answers" wording is the ruling prose
(ruling.md:11 "the score fingerprints move on exactly five of seven faces" is
correct; GATE-CHANGELOG.md:671 repeats it as a headline). The claim as put to me
("changes the answers on exactly five") is refuted for qwen35-4b by its own file.

### A5 - the window-term decomposition - NO (double counting; wrong-site corroboration)

Each delta re-derived, same-session and same-wheel checks pass:

- 17.0055 = mean(138.7171 - 121.8151, 139.3691 - 122.2603) = mean(16.9020,
  17.1088) = 17.0054. r40n raw/p2r1-n2-b1 vs p2r1-n1-a and p2r2 pair, one wheel
  (0af191d9), one session, both job_form=identity_run_gen_tokens_1 PASS
- 6.5615 = mean(145.2451 - 138.7171, 145.9641 - 139.3691) = mean(6.5280, 6.5950)
  = 6.5615. Same session/wheel pairs PASS - but these are max_tokens=2 minus
  max_tokens=1 (r40n raw/p2r1-n2-b2 etc.)
- 7.5112 = mean(139.7004 - 130.9898, 137.7710 - 131.4592) = mean(8.7106, 6.3118).
  r40q raw/fast-r1-control vs fast-r1-suppressed and fast-r2 pair, same round,
  same wheel (0af191d9) PASS. It prices a window-B-only site (the post-yield
  clear, r40q diff-hunk.txt, original site generate.py:490-491)
- cross-session sanity: window-B control 139.0431 (r40n) vs 138.7357 (r40q),
  0.3074 ms apart. The instrument is repeatable.

Composition - THIS IS THE BREAK:

- the gap is A(1) -> B(1) = 122.0377 -> 139.0431 = 17.0054, at max_tokens=1 on
  BOTH windows. The second token is B(2) - B(1) = 145.6046 - 139.0431 = 6.5615,
  i.e. it sits ABOVE B(1), outside the gap. Adding it to the gap's account is
  double counting by construction: B(2) - A(1) = 23.5669 = 17.0054 + 6.5615.
- the only B-only term with a measured size is 7.5112 -> 44.2 percent of the gap.
  Add the banked next-step enqueue (1.86-2.32 ms, GATE-CHANGELOG.md:650, :654)
  and the account reaches 55.1-57.8 percent. Remainder 7.17-7.63 ms = 42-45
  percent UNPRICED, not 2.93 ms = 17.2 percent. The banked label for it is
  MEASURED_WITH_SMALL_REMAINDER (GATE-CHANGELOG.md:666).
- shared clears: the pre-chunk and post-chunk releases exist in BOTH windows
  (r40p-generate-step-inventory/inventory.md:27 generate.py:450-451 and
  r115_probe.py:288-289; :28 generate.py:474 and r115_probe.py:295), so they
  cancel in A-B and are correctly NOT netted. However the corroboration quoted
  for the release term - "7.5112 against the 7.1316 ms analogue, off by 0.3796
  ms" (r40q/ruling.md) - compares the window-B post-YIELD clear with the window-A
  post-CHUNK clear (the r40o O2-O3 figure, inventory.md:28). Different call sites
  in different windows; the agreement is coincidence used as confirmation.

### A6 - the recommendation - NO (the premise is measured, the conclusion does not follow)

True part: window B does contain work after the first token exists - measured,
7.5112 ms, paired, same wheel, and it is a B-only site (r40q).

Not established, from sources read this run:

1. Window A is not the prompt-evaluation window. r115_probe.py:296/:305/:310
   bank prompt_build_ms / first_decode_enqueue_ms / first_token_sync_ms in every
   rep. Steady-rep medians: attempt3 restored-A r1 wall 123.7160 = prompt 108.1970
   + enqueue 2.246 + sync 12.326; r2 123.2748 = 107.9887 + 1.864 + 13.708;
   r40m round1-A 138.2996 = 123.7163 + 2.201 + 12.601; attempt-2 pr-A-r1 135.0640
   = 117.2231 + 1.842 + 13.910. So 14.2-16.6 ms of every window-A wall is
   generation work the anchor's prefill_ms does not contain.
   On the anchor's form (upper bound wall - first_token_sync, lower bound
   prompt_build, both per-rep): fast/A 107.99-110.20 ms = 92.36-94.25 percent;
   shipping/A 117.22-126.43 ms = 80.50-86.82 percent -> the FAIL verdict on
   shipping/window A becomes a CLEARS in every banked shipping cell (tightest
   margin 0.79 ms, r40m round 1). The board graded walls against a prompt-only
   anchor and never extracted the fields that separate the legs.
2. The lane ruled the correction once and did not carry it: GATE-CHANGELOG.md:11
   (12-18, the P0 definition reconciliation) - "the battery's wall includes the
   1-token step ... that the anchor's prefill does not ... THE CORRECTION: the
   honest prefill wall (the anchor's work) = the measured wall - the 1-token
   step". Tonight's board regrades the wall against prefill_ms without that
   correction, and window A keeps the 1-token step plus its sync.
3. Window A is not the product path. Window A arms call r115_probe.py:265-311
   (its own chunk loop, its own logsumexp/sampler) under R115_TIMER_ARM=1
   (r40r_driver.py:233); window B arms call harness/run.py:252-257 ->
   generate_step (r70_probe.py:339). The lane ruled the two regions
   NOT_COMPARABLE with an 18.358162 ms same-build, same-answers residual of
   which only 1.86-2.32 ms is priced (GATE-CHANGELOG.md:647, :649, :650), and
   window-A's own reading moves 13.3229 ms across its internal clear switches
   (O1/O2/O3, GATE-CHANGELOG.md:659) - more than three times the 3.7278 ms
   margin the CLEARS verdict rests on. A shorter wall from a different
   instrument with an unpriced offset is not the fairer denominator.
4. The counter-arguments put to me split. The answer key does NOT block window A:
   the pins are content digests (scripts/expected_pins.json logits_sha256,
   stream_1, stream_8, tokens_8) and the window-A cells pass the identical pins
   (analysis.json gate_checks logits_pin/stream_1_pin/stream_8_pin/tokens_8_pin
   all true on pr-A and restored-A cells), so the key is window-neutral. What
   the key does say is that the fast state moves the answers on 4 of 7 faces -
   that is the correctness cost of grading a pass on it, and it is an operator
   act, not a window act. Every prior board and the pinned control wall ARE
   window-B (the battery GATE2 region wraps identity_run(...,1),
   GATE-CHANGELOG.md:11), so switching windows breaks the whole comparability
   chain - correctly flagged by the standing label.
5. Which window a fair comparison to prefill_ms requires: the PRODUCT path
   (identity_run / generate_step), the wall stopped at the first yield with the
   generator not resumed and no allocator release after the prompt loop, both
   wheels, same output pins. Neither banked window satisfies it: window B adds
   the post-yield release plus the next-step enqueue; window A removes those but
   keeps the first decode step + sync and changes the path. Verdict: neither.

### A7 - churn policy - YES (no verdict changes under the strict policy)

Recomputed per cell from every per-run file (56 cells: 51 attempt-3 + 5
attempt-2 preserved):

- steady-rep evictions = {0} in 56/56 cells. So restricting to eviction-free
  steady reps changes no median and no verdict class: FAIL stays FAIL, CLEAR
  stays CLEAR.
- cold-rep evictions = {138} on 16 cells: every mistral-7b and llama31-8b cell
  (attempt-3 pr-A-llama31-8b-r1 229.6253, -r2 230.1932, pr-A-mistral-7b-r2
  249.6659, pr-B-llama31-8b-r1 253.9344, -r2 254.2856, pr-B-mistral-7b-r1
  270.0213, -r2 270.3380, restored-A-llama31-8b-r1 223.8695, -r2 223.8259,
  restored-A-mistral-7b-r1 242.8657, -r2 242.5276, restored-B-llama31-8b-r1
  243.2006, -r2 242.7714, restored-B-mistral-7b-r1 258.0379, -r2 258.2685, and
  attempt-2 pr-A-mistral-7b-r1 249.2273 = 102.94 percent).
- under the strictest reading (any eviction in any rep voids the cell) those 16
  cells void. Affected verdicts: none flips; the published face-level claim "all
  six other faces clear the line in every cell and every window" LOSES its
  evidence for mistral-7b and llama31-8b (no surviving cell), which is a
  support-loss, not a pass-to-fail.
- phi4-mini: evictions zero in every rep of every cell, both wheels, both
  windows. The four-cell board and the recommendation are untouched by the
  policy change either way.
So the 12-22 relaxation did not rescue a single failing cell. It removed a gate
that had already killed one valid cell (attempt-2 pr-A-mistral-7b-r1) and it
carries no phi4 consequence. The claimed 12-19 grounding for it ("churn is a
STATE LABEL beside the wall") is banked as the attempt-3 order
(GATE-CHANGELOG.md:669); I could not locate a separate 12-19 row with that
sentence, so the grounding rests on the attempt-2 ruling's own recollection
(order/cloudy-r40r-attempt2-ruling.md, count 1). Not load-bearing tonight.

### A8 - GATE-CHANGELOG compliance since 2026-12-22 03:30Z - PARTIAL

Rows added in the window (commits 6a5bc1ac 04:00Z .. bd127852 05:44Z =
GATE-CHANGELOG.md:637-671):

- No previously published percentage was restated to a different value. The one
  deletion act is disclosed and attributed: 130.74044603854418 ms
  STRUCK_FROM_BOARD (GATE-CHANGELOG.md:645, :649) and the prior offset-added
  figures deleted with AUTHOR=CLOUDY (:663). Both name the author and the reason.
- The graded denominator was NOT changed: parity stays prompt_n/prefill_tok_s and
  the line stays 127.2232 in every row (:645, :648, :653, :656, :669).
- BUT window-A readings were published with gate words before the operator named
  the window: GATE-CHANGELOG.md:653 "Window A mean=136.1431843445947 ms=74.76
  percent of the frozen anchor"; :656 "N1 window A fast-state mean=122.03767651
  226372 ms=83.40 percent, above the 80 line by 5.1855 ms"; :669 "window A on the
  shipping wheel ... 106.05 percent CLEARS ... 102.94 percent CLEARS ... 75.60
  percent FAIL"; :671 "clears in fast/window A". My recomputation: 101.77852 /
  122.0377 = 83.40 and 127.22315 - 122.0377 = 5.1855 (both exact), so the
  arithmetic is right - but a percentage plus a CLEARS/FAIL word IS a graded
  reading, and it was printed while the same rows carry
  CANDIDATE_DENOMINATOR_NOT_YET_GRADED. The distinction he kept is the terminal
  (no percentage in terminal.md - verified, terminal.md:11 DECODE=FROZEN
  BUILD=NOT_RUN NO_PERCENTAGE_IN_TERMINAL), not the record.
- The 80-line gate is NOT invented: GATE-CHANGELOG.md:296 quotes the operator
  verbatim (12-19) "the target was 80% min across prefill first", alongside the
  12-17 parity bar ">=100%" (:22). No operator line restores or replaces either
  bar in tonight's rows.

---

## COPES FOUND

1. Mechanism story told as a measurement - A5. The 82.8-percent accounted figure
   is arithmetic over a term that is outside the gap (max_tokens=2 in a
   max_tokens=1 comparison). The corrected remainder is 42-45 percent and is
   labelled MEASURED_WITH_SMALL_REMAINDER (GATE-CHANGELOG.md:666); the remainder
   sentence ("progress callbacks, generator teardown, and extra stream and
   bookkeeping calls") has no counter, no profile, no arm behind it.
2. Wrong denominator - A6 item 1. The numerator carries 14.2-16.6 ms of
   generation work (banked in phase_ms) while the anchor's prefill_ms carries
   none. Recomputed on the anchor's form, the published shipping/window-A FAIL
   becomes CLEARS. Percentages on the wrong form are off by 7-12 pp.
3. Label that clears a failure (and its mirror) - A1/A8. "CLEARS the 80 line"
   published while the same gatekeeper labels the board
   CANDIDATE_DENOMINATOR_NOT_YET_GRADED; and the 80-line-only read hides that no
   cell, window, or wheel reaches the operator's standing 100 percent parity bar.
4. Self-graded pass - A1. The four-cell board, the "never a best arm" rule, the
   statistic (session means of round medians) and the CLEARS word are all authored
   by the ruler (analysis.json cloudy_arithmetic author CLOUDY, sent
   2026-12-22T05:37:36.042Z, i.e. his own fleet message is the arithmetic source:
   PROVENANCE.md CLOUDY_ARITHMETIC_SOURCE). The medians he grades on are the
   favourable central statistic in 8/8 right-skewed cells.
5. Stale number used as corroboration - A5. The window-A post-chunk clear figure
   (7.1316 ms, O2-O3) pressed against the window-B post-yield clear (7.5112 ms)
   as "off by 0.3796 ms" - two different sites in two different windows.
6. Skipped rollback - A1/A6. The state that beats the PR wheel on phi4 by
   11.4-16.6 ms in BOTH windows is the R40i restore (573233c9, "restore
   known-good attention kernel"), already built and measured tonight
   (window A 123.2748/123.7160 vs 134.2022/135.0640; window B 140.2122/142.6706
   vs 153.8610/154.4817). No row since 03:30Z puts that rebuild-from-known-good
   option beside the window-change option at the operator line.
7. Count inflated by one face - A4. "changes the answers on exactly five of seven
   faces" is 4 of 7 on answers (qwen35-4b's stream and token ids are identical).
8. Range narrower than its cells - A1. "each a cross-session range, never a best
   arm" is true of session means and false of the cells: all four published
   ranges sit inside the span of their own per-round medians.
9. Cleared (no cope found): the wheel labels are NOT swapped (shipping = PR wheel
   637ff91e, fast = restored 0af191d9 + R159) - I chased this as the prime
   suspect and the bank refutes the suspicion, in the gatekeeper's favour.

## ADDITIONAL FINDINGS

- The phase decomposition the recommendation needs was banked and never read:
  prompt_build_ms / first_decode_enqueue_ms / first_token_sync_ms sit in every
  window-A rep of 15 phi4 files across five banks. Zero-cost extraction; it is
  the difference between asking the operator to pick a window and telling him the
  form is wrong on both sides.
- attempt3 ran no pr-A-phi4-mini cell at all (it exists only in attempt 2, and
  pr-A-mistral-7b-r1 was never re-run after its void). So the shipping/window-A
  cell of the "complete" board is a single session plus a different design
  (r40m, whose round-1 cell carries a 62.08 ms spread and a mean 142.97 against a
  median 135.06). The board's 56/56 word is about rc and gates, not about
  per-cell dispersion.
- 16 pairs remain UNRESOLVED_PAIR in the same board that received ACCEPTED
  (terminal.md / analysis.json reads; fleet memory 1330). Unexplained dispersion
  in 16 of 56 cells while the phi4 verdict rests on a 3.73 ms margin.
- gemma-4-e4b and nemotron-e4b share one 8-token stream digest (983936ba9bae06ec)
  in every cell of every wheel. Their logits differ, so the faces are distinct,
  but two of the seven "clearing" faces agree to the token - worth a look before
  the operator treats the set as seven independent confirmations.
- The fast cell that clears requires a branch-only head plus an env flag
  (MLX_ROCM_R159=1). Read as "the PR clears if we change the window", the board
  overstates what the PR as filed can do.

## REFUTED BY EXAMPLE

- The anchor row itself (harness/pins/llama-anchors-9070xt-1209.json:30-35) next
  to the probe's own phase fields (r115_probe.py:296, :305, :310) refutes "window
  A measures prompt processing": prefill_ms is prompt-only by construction,
  window A is prompt + 14.2-16.6 ms of decode by measurement.
- The banked 12-18 correction (GATE-CHANGELOG.md:11, "the honest prefill wall =
  the measured wall - the 1-token step") is a prior, already-ruled example of the
  right basis - the same lane, five days earlier, on the same anchor.
- The R40i restore (573233c9) is the example that refutes "we need a new window
  to see a pass": a state exists that is faster than the PR wheel on phi4 in both
  windows, built and measured tonight, and it still does not reach the
  operator's 100 percent parity bar - so neither the window change nor the
  restore closes the parity gap; the board should have said that in the same line.

## THE GAP (asserted with no evidence at all)

- "window A ... the window that stops at the first generated token" being the
  right denominator for a prompt-evaluation anchor: no arm anywhere in the bank
  measures prompt-evaluation work on the product path. The window debate never
  included the form the anchor measures.
- the 7.17-7.63 ms A-vs-B residual (42-45 percent of the gap): UNPRICED by the
  record's own word (GATE-CHANGELOG.md:650) yet carried as "small remainder".
- the 7.1316-to-7.5112 ms "analogue" agreement: no arm isolates the two sites
  against each other.
- the "three independent sessions" for the CLEARS cell: true as three sessions,
  but they differ in design (a variant test, a token control, and the board) and
  the session means hide 6.5-16.4 ms of cross-session drift on the same cell
  (118.7601 / 122.0377 / 123.4954) against a 3.7278 ms margin.

## CHEAPEST NEXT TEST

Leg 1 (no GPU, 0 runs, 0 seconds, no card): recompute every phi4 window-A reading
as (wall - first_token_sync) and as prompt_build from the phase_ms fields already
in the 15 banked files, and print that band beside the wall - for all seven faces
if the board is to be republished. Expected outcome: shipping/window-A phi4 lands
80.5-86.8 percent (CLEARS) and fast/window-A lands 92.4-94.3 percent; if a
recompute lands instead at the wall values, my reading of the phase fields is
wrong and the recommendation stands on A1's numbers alone.

Leg 2 (the deciding arm, 2 runs, about 11 s of card at the measured cell cost of
5.5 s/cell - r40q 6 cells in 33 s, attempt3 51 cells in 327 s): phi4, 10 reps
each, the PRODUCT path (identity_run/generate_step) with the wall stopped at the
first yield and the generator closed, one cell on the PR wheel and one on the
restored wheel. Expected: if it lands 117-126 ms, the window question collapses
into the form correction and the shipping/window-A FAIL is void; if it lands
134-136 ms, the probe path and not the stop point carries the difference, and
window A is an instrument configuration rather than a product state.

The lane's card is parked pending the operator, so leg 2 needs his word before it
is spent; leg 1 needs nobody's word and should be run before the operator is
asked to choose a window.
