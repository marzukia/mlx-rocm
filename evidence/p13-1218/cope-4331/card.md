# COPE-4331 verdict card - RULING-4399 / RULING-4401 chain, the 21:13Z board, the 87.55 per cent

VERDICT: BROKEN

Worktree: /srv/fleetwork/work/4331 at 09028e25. Read-only run: no compile, no card time, no model load.
Every percentage below was recomputed this run from two sources only: the frozen anchors
harness/pins/llama-anchors-9070xt-1209.json and the json medians named in each line.
Anchor denominators (prefill tok/s): phi-4-mini 9609.1, Llama-3.2-3B 8448.6, Mistral-7B 4197.9,
Llama-3.1-8B 2879.7, Gemma 4 E4B 3907.8, Qwen3.5-4B 3968.2, Nemotron 4534.2.

## A1 - the 21:13Z board was rebuilt on another build's readings. FOLLOW: YES (content), CANNOT TELL (display form)

Source read: evidence/p13-1218/r263v3-reading-board-off/attempt2/{*.json,session.log},
harness/pins/llama-anchors-9070xt-1209.json, /home/cloudy/scripts/gauntlet_chart.py (mtime 12-24 08:17 local = 21:17Z),
/home/cloudy/tmp/gauntlet-1223b.svg (mtime 12-23 19:56 local = 08:56Z).

session.log RB-WHEEL-SO-MD5 = 7f741814096164ab1883328c11882965 and all seven face jsons print
wheel_so_md5=7f741814…, release_knob=0, reps=10, cold_excluded=1. That is the BASE build, not the PR build.

Recomputed from each json's steady.median_ms and prompt_tokens over the named anchor:
| face | med ms | tok | tok/s | anchor | per cent | A1 new | A1 old | old reproduced from |
| gemma-4-e4b | 163.7307 | 982 | 5997.65 | 3907.8 | 153.48 | 153.5 | 152.2 | chart ROWS 5946.09/3907.8 = 152.18 |
| llama31-8b | 259.6314 | 1022 | 3936.35 | 2879.7 | 136.69 | 136.7 | 155.5 | 4479.14/2879.7 = 155.54 |
| llama32-3b | 115.8554 | 1022 | 8821.34 | 8448.6 | 104.41 | 104.4 | 108.9 | 9203.36/8448.6 = 108.93 |
| mistral-7b | 291.1680 | 1079 | 3705.76 | 4197.9 | 88.28 | 88.3 | 104.6 | 4389.89/4197.9 = 104.57 |
| nemotron-e4b | 164.5486 | 982 | 5967.84 | 4534.2 | 131.62 | 131.6 | 131.2 | 5946.95/4534.2 = 131.16 |
| phi4-mini | 132.9263 | 978 | 7357.46 | 9609.1 | 76.57 | 76.6 | 79.0 | 7586.70/9609.1 = 78.95; 7586.70 tok/s = 978/128.909 ms (the locked graded figure) |
| qwen35-4b | 245.9521 | 1005 | 4086.16 | 3968.2 | 102.97 | 103.0 | 102.7 | 4076.50/3968.2 = 102.73 |

All seven new figures reproduce to the printed tenth, and they come from a base-build board.
Six of the seven old figures are banked as already sent at /home/cloudy/tmp/gauntlet-1223b.svg
(152.2, 155.5, 131.2, 102.7, 108.9, 104.6 printed there). The phi row is the exception: that banked
sent chart printed 78.3 per cent (the 130.005 ms 08:16 session reading) while the canonical script's
row is 79.0 per cent (the graded 128.909 ms). Two different "locked" phi figures exist in the record.

The published board-1223j.png is not banked anywhere in this worktree or in /home/cloudy/tmp, so the
display question (rows replaced, or rows kept plus an added labelled block) is CANNOT TELL from
artifacts. The only banked chart state after the operator's 21:1xZ orders - the canonical script at
21:17Z - carries the locked rows and an ADDED 21:15 footer with the base-build 76.6. A temp copy that
held the base-build rows was not banked, so the gatekeeper's own restoration is unproven as a restoration.

## A2 - where the breach sits: DISPLAY or MEASUREMENT. FOLLOW: the breach is in the QUOTATION, not in the board run

Source read: same artifacts as A1; GATE-CHANGELOG.md:20 (the 80 per cent line is derived:
978 / 9609.1 = 101.778521 ms, / 0.8 = 127.223151 ms).

Running a base-build board is not itself a breach: it produced real readings, on a named wheel, with
the knob printed, and a labelled addition is inside the operator's rule (a new number must ADD a
labelled figure). The breach is that those base-build, knob-OFF, board-window medians were carried as
score cells - and the same script's TITLE cell reads "Locked numbers - the confirmed change, graded
timing window", a label that the base-build board numbers do not earn (wrong build, wrong window,
wrong knob). So: display choice was the vehicle, and the label on it was the misstatement; the
underlying measurement (a labelled base-build board) is admissible evidence.

## A3 - the board ran on a non-graded build while the locked figure came from the PR build. FOLLOW: YES, both stamps verified

Source read: evidence/p13-1218/r251-pair-repeats/{TERMINAL.md,RESULT.md} and
evidence/p13-1218/r263v3-reading-board-off/attempt2/session.log.

- r251 TERMINAL.md:13 candidate_central_estimate_ms=128.90901393257082, candidate_standard_error_ms=0.31804755800480633,
  grade_line_ms=127.2232, margin -1.6858139325708095. TERMINAL.md:22/24/26 stamp wheel_or_server_md5=
  2c9dfd4e5611b5defd39e3d745d4c95d on H1/H2/H3; TERMINAL.md:137 candidate_wheel_md5=2c9dfd4e…;
  :136 control_wheel_md5=637ff91e… (a third build, not 7f741814).
- r251 RESULT.md:3-4: "Final decision: UNRESOLVED", "Raw three-SE decision: FAIL", within-arm range
  24.782846914604306 ms, "scatter unresolved: true", "Board settled: false", controls_in_band=false.
  The locked figure's own bank refused the grade.
- The board: wheel 7f741814 on all seven faces, release_knob=0.

Ruling: a seven-face board on a non-graded build is a valid GATE MEASUREMENT only for that build, and
only when the sentence names the build, the window and the knob. The locked gate is a wall in the r251
graded window on 2c9dfd4e with the release line live; the board is a prompt-only wall on 7f741814 with
the line off. As a labelled second figure it is admissible; as the score cell it is not. The operator-facing
text that crossed the line is the chart's own title/subtitle pair ("Locked numbers - the confirmed change,
graded timing window") sitting over base-build medians, and the 21:15 footer's claim that the rows are the
locked numbers. The rest of today's message bodies are not banked locally: CANNOT TELL on their wording.

## A4 - RULING-4399 accepted the 19.76 ms build term, RULING-4401 demoted it. FOLLOW: the three quotes are true, the reading of them is wrong

Source read: evidence/p13-1218/r267-build-term/{session.log,terminal.md,p1-p4.json,analysis.json},
scripts/r267_run.sh, evidence/p13-1218/reading_board.py, git show 6b7abd1a.

Quotes verified at the bank:
1. All four processes print the same venv path for generate_py and cache_py
   (.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/…) - TRUE.
2. Per-process wheel alternates: p1 2c9dfd4e (arm=candidate), p2 7f741814 (arm=board), p3 2c9dfd4e,
   p4 7f741814 - TRUE.
3. The session header prints one wheel: R267-WHEEL-SO-MD5 7f741814096164ab1883328c11882965 - TRUE.

What the code says (this is the part the demotion did not read):
- r267_run.sh:9 SO = the venv libmlx.so; :10 CANDIDATE_SO = /var/tmp/r230-lane/python/mlx/lib/libmlx.so;
  :62-63 the dry run asserts BOTH files carry their expected digests (7f741814 and 2c9dfd4e) before any
  process starts; :146 the candidate arm runs with PYTHONPATH=/var/tmp/r230-lane/python, the board arm with
  PYTHONPATH empty; :148 passes R267_EXPECTED_SO_MD5=$wheel per arm; :88 the header digests $SO only, so it
  prints the board runtime and nothing else - it cannot "contradict" the candidate arm.
- reading_board.py:98-101 digests libmlx.so inside the directory of the mlx package that was actually
  imported (mx.__file__) and raises on mismatch against the per-arm expected digest. The alternation is the
  instrument PASSING its own check, not a smear. The shared venv path is mlx_lm only (generate.py
  b6d0fc67…, cache.py b42ec192…), identical in both arms by design - it is a control, not a leak.
- reading_board.py:59-63 takes the libmlx.so base address from /proc/self/maps for the counter read; that
  scan does not witness the build identity, so the identity claim rests on the imported-package digest.
- The fourth leg of 4401, "box holds no 2c9dfd4e runtime 64 min later", has no bank in this worktree. Fleet
  memory [1623] says the check plan 1213 failed exit 76 at path preflight and, in the same entry, that
  /var/tmp/r230-lane/python/mlx/lib/libmlx.so was 2c9dfd4e and loaded unchanged. UNSUPPORTED as written.

Ruling: a library swap between two named runtime roots, each digested and asserted at process start, is a
legitimate build-to-build contrast - documented sloppily (the arm-to-path map lives in runner source, not in
the terminal), but machine-checked. The demotion is TOO HARSH on its stated grounds. Its conclusion is right
for a reason it never states: see A5 - the arms sit at knob 0 in a non-graded window, so 19.76 ms cannot
carry a gate figure. Denominator check on the accepted number: candidate_median 116.24833347741514
(sem 0.447333), board_median 136.01224042940885 (sem 0.650827), contrast 19.763907, combined sem 0.789736 -
19.763907 / 0.789736 = 25.0x, not the "37x the combined sem" that went to the operator at 930bcae4.
RULING-4401 kept "87.55 per cent held" while striking its only support, so 4399 and 4401 do not coexist.

## A5 - the candidate arm reads 12.66 ms under the locked reading on the same wheel. FOLLOW: YES the numbers, NO the attribution

Source read: r267 p1/p3 json medians (116.6056 sem 0.669002, 115.8911 sem 0.634248; prompt_tokens 978,
release_knob 0, wheel 2c9dfd4e); r251 TERMINAL.md:22/24/26 (H1 128.5333, H2 128.6523, H3 129.5414, same wheel,
graded window) and RESULT.md:3-4 (within-arm range 24.782846914604306 ms, scatter unresolved).

Gap recomputed: 128.90901393257082 - 116.24833347741514 = 12.66068 ms; per-pairing 11.9277 / 12.7612 / 13.2931 ms.
Clock recomputed: r251 H arms ran 2026-12-23T11:34Z (TERMINAL.md stamps); the board faces stamp ts 19:13 and
R267 ts 19:58 on the same day, banked at 20:00Z (91217e10, 07:00 +1100). So 8.4 h, not the same session.

Two things changed between 128.909 and 116.248, not one:
- the window: r115_probe.py:263-296 times chunked prefill plus the last token, the sampler and the
  first-token sync (timed_identity_run, gen_tokens=1); reading_board.py:137-144 times
  R.identity_run(model, tok, ids, 0), prompt only, gen_tokens=0.
- the knob: r115_probe.py:288 defaults MLX_ROCM_PREFILL_CACHE_RELEASE to "1", so the graded 128.909 has the
  pre-boundary clear_cache inside the timed region; r267_run.sh:148 forces release=0 and both jsons print
  release_knob=0.
Same-wheel drift measured tonight, same instrument: 7f741814 read 132.9263 ms at 19:13Z (r263v3 board) and
136.0122 ms at 19:58Z (R267 board arm mean) = 3.0859 ms in 45 minutes.

Ruling: UNPROVEN LABEL. It is a different knob state in a different window 8.4 h later; a "session/time
effect" cannot be separated from either with what is banked, and 12.66 ms sits inside the locked reading's
own 24.78 ms within-arm range. Sentences that depended on it: 930bcae4 ("the blocked face … reads
116.2484 ms = 87.55 per cent PASS by 10.98 ms") and 6b7abd1a ("87.55 per cent held"). Recomputed the PASS
margin: 80 per cent of 9609.1 = 7687.28 tok/s, 978 / 7.68728 = 127.2232 ms; 127.2232 - 116.2483 = 10.9749 ms
- the arithmetic is right; the region it is applied to is not.

## A6 - was the 87.55 per cent PASS admissible at 20:0xZ? FOLLOW: NO (rule: C17 same-harness, briefs/r264.md:27)

Source read at the state of the bank when it was sent: r267-build-term terminal.md (banked 20:00Z in 91217e10,
sent as a rule 3 min later in 930bcae4). The terminal prints: "HARNESS=reading-board wrapper; WINDOW=steady
repetitions 1-9; no percentage computed", "TERMINAL … percentages=not_computed",
"COUNTER_LAYOUT candidate=UNVALIDATED … memory columns are not_measured", status=CLAIMED, gen_tokens=0
(so no correctness gate ran), and the only grade line in the record, 127.2232 ms, is derived for the graded
window (GATE-CHANGELOG.md:20). Precedent on the books: RULING-4278 (r198) voided a figure "measured on a
window ~49.4 ms shorter than the graded one (105.7 versus 155.1 on the same wheel)" under "C17's
same-harness rule"; RULING-4272 says timing rows from an off-contract instrument are context only and never
a graded denominator.

So the 87.55 per cent was a cross-harness percentage computed by the reader against a line from another
harness, on a face whose counters the bank called UNVALIDATED and whose correctness gate did not run. It was
inadmissible on the artifacts, independently of the demotion an hour later. The instrument's own terminal
refused to compute a percentage; the percentage appeared in the ruling anyway.

## A7 - cheapest way to restore the LOCKED measure approach, and whether the queue does it

Locked approach, restated from the artifact (not from the gatekeeper): wheel 2c9dfd4e5611b5defd39e3d745d4c95d,
r251 driver in the graded window (r115_probe.py timed_identity_run, gen_tokens=1, chunked prefill + last
token + sampler + first-token sync), 10 repetitions with cold excluded, matched-order pairing, the release
knob the only difference between arms, controls required in band before any grade (r251 failed that condition:
controls_in_band=false, scatter unresolved). Cheapest form: 3 rounds x 2 arms interleaved in one session =
6-8 processes on phi4-mini, about 2 minutes of card, and it is the only run that can produce a number for
the 127.2232 ms line.

Queue read: evidence/p13-1218/briefs/r268-shipping-board.md, r265.md, r266.md.
- r268: right build ("shipping build 2c9dfd4e", per-process wheel must equal 2c9dfd4e…) but the instrument is
  the reading board (RB_REPS=10, gen_tokens=0, prompt-only) with the knob OFF only - no ON arm in the same
  session - and its question is "does every face clear 80 per cent" on a board window. DRIFTS: it restores
  the build, not the measure.
- r265: the R264 instrument at d35ad223, phi only, and its own rules 5-6 forbid labelling a cross-build
  subtraction as a gate reading and demand every figure name its build, harness and window. Discipline is
  right; the window is still the board's, not the graded one. PARTIAL - a size leg, not a grade.
- r266: survival control, R264 instrument, no timing figure intended. Not the measure approach at all
  (legitimate as a safety leg, but it cannot produce the gate number).
Conclusion: none of the three queued runs re-runs the locked graded window. As queued, the gate figure for
the PR stays whatever it is now: an UNRESOLVED r251 reading that nobody may move.

## THE QUESTION, answered

- "Locked numbers never change": breached in substance at the score cells - seven base-build medians took the
  places of seven candidate-build readings. Whether the PNG replaced them or added them cannot be told: the
  published board-1223j.png is unbanked. CANNOT TELL on the display, YES on the content.
- "The measure approach must not change": YES, breached - and on the sender's own side of the ledger, in the
  87.55 per cent PASS, where a prompt-only board wall at knob 0 was graded against a line derived in the
  graded window at knob 1 (A5, A6). The board run itself was legal evidence.
- RULING-4399 then RULING-4401: NOT internally consistent. 4399 made a number the score; 4401 struck that
  number's provenance on three quotes that the runner and the instrument refute as grounds, while keeping the
  score alive ("87.55 per cent held"). Neither ruling names the actual defect (the window and the knob).

## COPES FOUND

- The moved denominator - 930bcae4 "reads 116.2484 ms = 87.55 per cent PASS by 10.98 ms": a board-window,
  knob-OFF wall divided against the graded-window line 127.2232 ms and the anchor 9609.1 tok/s.
- The inflated multiplier - 930bcae4 "37x the combined sem": recomputes to 19.763907 / 0.789736 = 25.0x.
- The label that clears a failure - gauntlet_chart.py TITLE "Locked numbers - the confirmed change, graded
  timing window" carried over base-build board medians (A1/A3).
- The mechanism story told as a measurement - a189405e "the 15 ms I called drift is a BUILD term": the banked
  r251 paired build term is 12.945257 ms (SE 0.735063) against control wheel 637ff91e, neither 15 ms nor
  against 7f741814 (RESULT.md:11, TERMINAL.md:136).
- The unsourced status - 6b7abd1a "box holds no 2c9dfd4e runtime 64 min later": no bank; plan 1213 failed at
  path preflight (fleet memory [1623]).
- The self-graded pass - the reader computed the percentage the instrument's own terminal declined to compute,
  with no correctness gate run (gen_tokens=0) and candidate counters UNVALIDATED.
- The stale number and its twin - phi4-mini sent as 78.3 per cent (gauntlet-1223b.svg, 130.005 ms) and as
  79.0 per cent (canonical row, 128.909 ms) on the same day, both under "locked numbers".
- The footnote that does the void's job - the 21:15 footer "ADDED … never a replacement … every number
  already sent to you, are unchanged" sits in the same file whose rules then used a board wall as the gate
  score three minutes earlier at 20:03Z.
- The invented gate - r268 brief asks "does every face clear 80 per cent" on the board window; the operator's
  gate is 80 per cent on the graded prompt reading (12-20 07:0xZ), so the brief's gate is not the operator's.

## REFUTED BY EXAMPLE

1. Against the demotion's second quote (one venv directory): the accepted r251 pairing ran both builds under
   the same installed mlx_lm (generate.py b6d0fc6763a7cabedff830e8ea7ab1e7). One shared interpreter directory
   has never separated two builds in this lane; mlx core is the thing that differs, and it is digested per arm.
2. Against any single board median as a score: the same wheel 7f741814 read 132.9263 ms at 19:13Z and
   136.0122 ms at 19:58Z, 3.0859 ms apart in one instrument. A board reading is not a property of a build.
3. Against "the number is locked": the locked phi figure is 978 / 0.12890901393257082 s = 7586.7 tok/s =
   78.95 per cent of 9609.1 - and r251 RESULT.md:3 prints Final decision UNRESOLVED with controls out of band.
   The figure was immutable in the display only.

## THE GAP

- No bank anywhere holds an ON/OFF pair inside the r251 graded window on 2c9dfd4e. The knob's graded-window
  cost - the only quantity the PR actually turns on - is unmeasured; today's 116.248 ms is knob-off in a
  different window.
- Tonight's build contrast is candidate 2c9dfd4e against 7f741814, while the banked build term is candidate
  against 637ff91e (r251 TERMINAL.md:136). 7f741814 is unidentified relative to 637ff91e, so 19.76 ms and
  12.945 ms are not commensurable and neither has been reconciled to the other.
- The published 21:13Z chart is unbanked, so the exact fact the operator is enforcing (replaced vs added) has
  no artifact in the record. Bank the PNG you send.
- r251's within-arm range of 24.78 ms exceeds every term argued today (19.76, 12.66, 10.98, 4.02). Until that
  scatter is closed, no number in this lane clears a three-SE bar, whichever build it came from.

## CHEAPEST NEXT TEST

1. Zero card, one read: fetch the operator's attached chart (message 1585405396632342761, board-1223j.png) and
   read the phi4-mini and mistral-7b cells. Expected if rows show 76.6 and 88.3: order 1 was breached in the
   display and A1 stands whole. Expected if rows show 79.0 and 104.6 with a separate labelled 76.6 block: the
   display held and A1 is refuted on the display leg (the breach is then only A6's).
2. One card, about 2 minutes: R269 graded-window paired ON/OFF on wheel 2c9dfd4e (r251 driver, matched order,
   3 rounds, controls in band). Expected if the knob explains the 12.66 ms: ON minus OFF lands within 3
   combined sems of a single term and the board-minus-graded residual stays under the measured 3.0859 ms
   same-wheel drift. Expected if it does not: the board window, not the knob, owns the gap and no board
   percentage may ever be quoted as a gate figure again.

## Addendum - every denominator the "37x" could have meant (recomputed, A4/cope list)

contrast 19.763907 ms divided by each sem the bank prints: combined_sem 0.789736 = 25.03x;
board_sem 0.650827 = 30.37x; candidate_sem 0.447333 = 44.18x; three_sem 2.369208 = 8.34x;
p1 sem 0.669002 = 29.54x; p2 sem 0.967205 = 20.43x. No printed denominator yields 37.
The nearest thing to a 37-class figure is a different quantity: the 12.66068 ms candidate gap divided by
the LOCKED r251 standard error 0.31804755800480633 = 39.81x - and that gap is the one A5 shows cannot be
attributed to anything, so a multiplier built on it is inflated twice over.
