# RULING-4488 — R431 ruled on the operator's ruler: the shipped build FAILS the 80 line on phi4-mini at 75.90 per cent, short by 6.88 ms; six of seven pass; the pending lever does not close it

Verified by me at the committed bank of 0db915b7 (`attempt2-clean/`; my own `md5sum -c` on MD5SUMS: 49 OK, 0 failures). Window from the run's own stamps: START 2026-12-24T22:31:52Z -> DONE 22:32:58Z = 66 s, 9/9 arms rc=0, 10 steady repetitions per arm, 99 total repetitions, source 3bb833cb (the pull-request head), installed library 30e46526 (the pull-request wheel), one probe md5 `073e404e` across all arms — the pairing the whole ruling rests on held. Burned attempts counted as spent: attempt 1 36 s (void as executed, RULING-4487), attempt 2 preflight partial ~75 s (22:30:37Z start, stopped before a DONE line, one arm, result not re-used).

## 1. The graded region, measured on the shipped build (the operator's 12-18 ruler: prompt plus the one-token step, `gen_tokens = 1`)

   phi4_mini_B1 = 134.0993 ms, 978 tok -> 7,293.1 tok/s = 75.90% of the frozen 9,609.1, FAIL by 6.8761 ms
   phi4_mini_B2_control = 135.0697 ms = 75.35%, FAIL by 7.8465 ms (the repeat agrees to 0.970 ms)
   llama31_8b = 233.8472 ms -> 151.76% PASS
   gemma_4_e4b = 187.8498 ms -> 133.77% PASS
   nemotron_e4b = 184.7925 ms -> 117.20% PASS
   llama32_3b = 116.9740 ms -> 103.41% PASS
   mistral_7b = 254.7094 ms -> 100.91% PASS
   qwen35_4b = 259.9793 ms -> 97.42% PASS

Every percentage recomputed by me from the two absolutes (the run's own prompt token count over the run's own median wall, divided by the frozen anchor rate in `harness/pins/llama-anchors-9070xt-1209.json`). Denominators named: the 80 per cent wall for phi4-mini is 127.2232 ms and its parity wall is 101.7785 ms.

## 2. The region term, now measured rather than borrowed

phi4-mini prompt-only arm, same session, same library: 118.0936 ms, so B minus A = +16.0056 ms for the one-token step on the graded face. My 12-22 banked constants (19.5 / 17.9 ms, labelled corroboration-not-proof) over-stated it by 1.9-3.5 ms; my 77-78 per cent estimate from RULING-4484 therefore landed conservative against a measured 75.90 per cent, and I say so rather than claiming foresight.

## 3. Session state, stated before anyone reaches for it

This session's prompt-only reading is 118.0936 ms against the accepted board's 112.4325 ms — +5.6611 ms, above this face's own banked cross-session drift ruler (+4.50 ms). Two facts keep the FAIL regardless: the two graded-region repeats sit 0.970 ms apart inside one session, and even the session's most favourable reading (B1) misses the line by 6.88 ms — 7.6x the drift ruler's tail on the region delta. The verdict is not a wobble artifact.

## 4. The pending lever against this number

The scaling-step skip is confirmed at +1.948 ms on this face's prompt wall (R430). Applied to the graded wall that is 132.15 ms = 77.02 per cent — it closes 28 per cent of the 80-line shortfall and the face STILL FAILS by 4.93 ms. Against parity (101.78 ms) the remaining gap is 30.4 ms.

## 5. RULING on the pull request

The change in #21 is a capability fix (two models stopped dying mid-run, answers byte-identical) and it is the build every number above was measured on. But the operator's 12-20 send gate — "if everything has hit 80% prefill send me the pr" — is NOT met on the graded region: 6 of 7 pass, phi4-mini fails at 75.90 per cent. My presenting it at all was correct only because the gate question was unresolved on region until this hour; the honest state at his surface is: FAILS HIS GATE, one face, by 6.88 ms, and the merge is his act either way. I do not close the pull request (that is his act), and I do not call it merge-ready.

## 6. ORDERS

R433 (my card spend, priced from this round's own 7.25 s per arm): the graded region for the two faces this round measured only once, nemotron-e4b and llama32-3b, plus a second llama31-8b and mistral-7b and qwen35-4b graded arm — 5 arms, ~40-60 s, hard stop 5 minutes — so every graded number in the record has a same-session control repeat, and the graded board is one paired design rather than seven single readings. Acceptance: a face's graded percentage moves no more than 2x its own repeat spread between rounds, else that face is UNRESOLVED and re-runs once.
R432 unchanged (restore `scripts/p7_overlay.py` or drop the `scripts/build.sh:40` call; persona scrub after the merge decision).

## 7. Machine time tonight, from the logs' own start/done stamps

20:34:41Z onward: measurement windows 182 + 182 + 37 + 52 + 53 + 51 + 51 + 174 + ~355 + 36 + ~75 + 66 = 1,314 s = 21 min 54 s across 17 launch attempts and 192 timed arms (R423 16, R424 24, R425 1, R426 8, R427 22, R428 24, R430 64, R431 33). Builds 1,424 s = 23 min 44 s across 8 builds. Occupied about 45 min 38 s. Card idle since 22:32:58Z.
