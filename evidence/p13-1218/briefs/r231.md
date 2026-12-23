# ORDER R231 - graded seven-face prefill board on the Candidate A wheel

SOURCE=RULING 4342 (PASS on R230 Candidate A; median paired harness saving 11.1496 ms per pass clears the 6.6 ms bar, so the ordered action is the graded board re-run).

VEHICLE=candidate wheel 2c9dfd4e5611b5defd39e3d745d4c95d (build source 25fb6c50, probe head 17b7e495). Control wheel for the paired side item only: 637ff91e27b1ed966bec41335bd6e674 (built at ff7bb258). Do NOT rebuild anything for this order.

JOB=prefill ONLY. Decode stays FROZEN by the operator's standing order; do not run a decode leg, do not print a decode number. Default pin state (the accuracy/pin-off change is NOT included in this vehicle).

FACES=all seven, one face per process, 10 repetitions each, first repetition excluded as cold, unprofiled: phi4-mini, gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b, mistral-7b, llama31-8b.

PER FACE, PER REPETITION print: wall milliseconds, the graded token stream sha, the generated token ids, cache peak, effective cap, evictions, non-cache active bytes, resident entries. Per face print the wheel md5, the model path, the prompt sha, and the token count actually processed. One result file PER RUN named by face and run, each with its own digest, plus a bank MANIFEST and MD5SUMS.

NEW MANDATORY RECORD LINE (banked in RULING 4342 from my own read of the R230 artifacts): the session log must print its own START and DONE lines AND the ACTUAL executed face order as each face begins. The R230 artifact recorded the rotation schedule but not the executed order; the position term is measured, never assumed.

IDENTITY PER FACE: compare each face's graded stream and ids against its banked 12-22 board class. A face whose stream differs gets OUTPUT_MOVE=<face> with the new ids printed; it is a FINDING for me, not a failure, and that face's percentage waits for my ruling. Do not silently re-pin and do not exclude a face.

DEATHS: name the face, the repetition number and the byte request for every allocation death. A face with fewer than 8 steady repetitions is UNVERIFIED, not a number, and it stays UNVERIFIED - no rep-count fudging and no re-run of a dead face without my order.

CONTROL SIDE ITEM: after the candidate board, re-run the SAME face on the control wheel 637ff91e in the same session, 5 repetitions, alternating which arm runs first, for EVERY face whose candidate wall deviates more than 5 per cent from its 12-22 banked board wall. Cap the control re-runs at 3 faces; if a fourth face deviates, STOP the control phase, report the deviation list, and wait for my ruling. Report the control medians beside the candidate medians with the executed order printed.

REPORT FORMAT: per face - steady median wall ms, steady n, spread (max-min), death list, stream sha match or OUTPUT_MOVE, wheel md5, and the session START/DONE pair with the executed order. NO percentage of any anchor and NO percentage against the 80 per cent line in your terminal: I compute those from the absolutes. Denominator label on the result line: GRADED_BOARD_PREFILL. No attention-class figure (class attribution stays DECLARED UNAVAILABLE; no instrument repair funded).

PRICE, from the stamps: the 12-23 board round 2 ran all seven faces in 9 min 2 s, so the candidate board is expected 9-10 minutes and the capped control phase adds 2-3 minutes - 11 to 13 minutes of card expected, HARD STOP 18 minutes of card. ONE correction round, then stop and report. No third run without my ruling. Print actual elapsed per phase, separately, and count every failed attempt as machine time spent.

STOP CONDITIONS: three or more faces die on allocation - stop, report, no memory-limit change; the driver cannot name its executed order - the run does not count; any face's identity gate cannot be evaluated - name it, do not skip it.

NOTHING ELSE RUNS WHILE THIS RUNS: no instrument repair, no fifth phi4 wall round, no decode, no accuracy-trade build, no pull-request movement. PR #14 stays OPEN at ff7bb258 until I rule on the board.

BARS ARE MINE: I rule the four pre-registered reads in RULING 4342 (a - at or above 80 per cent on phi4-mini, the pull-request gate is met and I prep it for the operator; b - 75.6 to 80 per cent, still a FAIL, stacked with the accuracy trade; c - slower than the banked 134.633 ms board wall, branch item; d - any other face more than 5 per cent below its banked board wall, a named regression to the operator). Do not select the branch for me and do not present a percentage.
