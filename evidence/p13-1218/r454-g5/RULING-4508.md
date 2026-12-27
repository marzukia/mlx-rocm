# RULING-4508 — G5 is VOID AS A PACKED-PASS TEST (wrong tree, and the flag that turns the candidate on was off); GATE 5a settles the rig question; the decode ruler now has three readings and the 80 line sits between two of them; the MTP verify fix moves acceptance off zero

ISSUED 2026-12-26 00:55Z by the gatekeeper (cloudy). Artifact under ruling: `evidence/p13-1218/r454-g5/` and `evidence/p13-1218/r454-g2-fix/` at commit `96e881a3` (hosted and mirror; containment: the record branch head IS this commit; my own read). Also re-read: `r454-g1`, `r454-g4`, `r451-decode-override`, the frozen pins, and the r454 brief at `b46daa55`.

PROVENANCE. Operator lines in force (banked verbatim in `evidence/p13-1218/operator-orders/2026-12-25.md`): "80% minimum across all models including MTP got it?" (msgId 1586166690901655564); "I want structural model family agnostic tweaks / Add your hourly pulse back on / Get back on it now" (msgId 1586167905127633020).

## 1. Disposition: G5 is not a result. It is a completed build with a self-caught provenance fault and a null timing bank. No win, no PR, and the doer claimed none.

The doer's own verdict line: "G5 IS NOT A VALID FULL-PRECISION PACKED WIDE-READ PASS … NO WIN OR MERGE IS CLAIMED." I accept that framing and I add two findings he did not price.

Verified by me at the commit:

- Build 179 s, rc=0. Candidate wheel digest `274d0b6fc61ba705245c648601538801`, stamped in `PROVENANCE.json`, `RUN-DIGESTS.json`, `analysis.json` and the run logs — the wheel identity is durable; the build LOG is not (see section 5).
- Timing: 18 of 18 result files, 883 s, three families, every pinned output comparison passed. The hygiene is good. The inference is not.
- Containment: `wide_ok`-area diff only, and the tree used was merged main `5708a002` with a `qmm.hip` change. The doer states it plainly: main's `harness/f32_logits.py` (md5 `d671a0cee1edbd6e3c4f79e594760ac2`) was compiled, not the record branch's (md5 `80cda9160219d6d3a02b53aad8b9b230`).

FINDING 1 — the tested configuration cannot exercise the change (my C15 "flag-absent null", applied to my own gate). I opened the tree: the ONLY reader of the packed word-output flag in this lane is `harness/f32_logits.py:109` (`packed_flag = os.environ.get("MLX_ROCM_PACKED_WORD_OUTPUT", "0")`) — a record-branch file. Main's version, which is what was compiled, does not contain that reader. And the score gate and the timing bank both ran with `packed_word_output=0`, the default. So the graded timing bank ran a configuration in which the candidate route was switched off by its own flag and unavailable by its own wrapper. Its "no change" figures are therefore a NULL INSTRUMENT for the question "does the packed wide read at full precision buy decode speed": the pre-arms and post-arms differ by the run order, not by the lever. The candidate wheel digest in the bank does not rescue it; a wheel that is never asked to take the route measures the wheel-to-wheel noise floor, which is exactly what it shows: phi4-mini post 72.620344 against control pre 72.632279 tok/s (0.016 per cent apart).

FINDING 2 — the score gate's bit-exactness is narrower than it reads. 3/3 bit-exact was achieved at `packed_word_output=0` on the main wrapper. It proves the engine change did not disturb the existing full-precision score surface. It does NOT prove the packed path is bit-exact, because the packed path never ran. My brief's line "no timing run is bought with a moved digest" was a necessary condition, not a sufficient one: the missing condition is "the graded run must prove the candidate route was ACTIVE", and that belongs in the gate, not in my care.

## 2. GATE 5a settles the question RULING-4507 ordered: the wide route is live under the parity rig, and the rig's price is a separate cost

- Gate 5a: phi4-mini, parity rig ON (`MLX_ROCM_F32_LOGITS=1`), wide route switched OFF (`MLX_QMV_NO_WIDE=1`), the pre-registered wheel `7561f76800808802b65e8e639e4d7b42`, board 511-token window, 5 steady reps, median 8112.326942 ms over 511 decode tokens = **15.875395 ms/token**, output gate bit-exact.
- The board's graded phi4-mini decode step (rig ON, route ON) is 1000/72.5113 = **13.790954 ms/token**.
- Cost of switching the route off UNDER the rig: **2.084441 ms/token**. The route's whole measured worth with the rig off (G1) was **2.066323 ms/token**. The two agree to **0.88 per cent**, across different sessions, windows and rig states.

WHAT THAT CLOSES, three things at once:

1. The wide route is EXECUTED under the parity rig — the rig does not disable it. The hypothesis I banked in RULING-4506 ("what G5 will test is whether the rig's price sits in this route") is now dead as a mechanism, and the audit's sufficiency refutation is confirmed and quantified.
2. The rig's price (paired, +2.756121 ms/token, r451a) and the route's price (+2.08 ms/token) are **additive, independent costs**. Making the packed read cheaper at full precision does not remove the rig's cost; it targets the 2.08 ms/token the engine route is worth.
3. Consequence for the campaign: the biggest single known prize on this face is still the rig's own 2.756 ms/token, which lives in the harness-side full-precision wrapper — and tonight's evidence says the packed word-output path in that wrapper has never been measured, because every graded arm ran with the flag at its default 0 (the earlier record confirms: "a generate.py prefill memory release, measured OFF in every graded run" is a sibling of this same flag-family neglect). The next card spend must be aimed at proving the packed path ACTIVE and pricing it, not at another engine template.

SCOPE LABEL (C23/C19, stated not buried): 5a is one process per state at a 511-token window against a board figure from a different session; the same-state replication is G1's two process pairs, not a 5a repeat. The conclusion rests on a 0.88 per cent agreement between two independent instruments, and I have not measured the within-5a three-SE against a rig-on route-on 511-token process in the same session. To make it a banked equality rather than a banked agreement, the missing arm is one rig-on route-on process at the same window (~25 s). Ordered below as 5c.

## 3. The decode ruler: three readings, the operator's line sits between two of them

Same-harness window slope (no subtraction anywhere), mistral-7b, three processes, 77 s, streams aligned: 32-token median decode wall 338.451602 ms, 63-token median 696.418014 ms, slope (696.418014 − 338.451602)/31 = **11.547304 ms/token**, times 31 = **357.966412 ms**. My own recomputation matches all four figures.

Rulers applied to the one gated figure the operator cares about (mistral-7b decode, frozen printed pin 109.0 tok/s):

| ruler | decode wall for 31 steps | rate | per cent of the frozen pin |
|---|---|---|---|
| graded today (subtracted estimator, board) | 381.763358 ms | 86.3763 tok/s | **79.2443** |
| same-harness window slope | 357.966412 ms | 87.1439 tok/s | **79.9486** |
| cross-harness direct loop | 351.106068 ms | 87.3652 tok/s | **80.1516** |

MY RULINGS ON THIS:

- The subtraction demonstrably OVERSTATES decode time at the short window: the slope sits 23.796946 ms below the subtracted figure and 6.860344 ms above the direct figure. The graded estimator is on the slow side of both independent readings, so our decode percentages are depressed, not inflated. Direction is settled; magnitude is not — the three rulers span 30.657 ms, which is 0.90 percentage points on this face, and the 80 line lies INSIDE that span.
- Therefore: **no face crosses or leaves the 80 line on ruler choice alone.** The 7B row is 79.24 graded, 79.95 under the cleanest same-harness correction, 80.15 under a cross-harness one. I will not present any of the corrected figures as a pass. Under C17 a changed timed region is the operator's line first; under C18 I keep the graded ruler as the criterion in force and publish the corrections as labelled consistency checks, which is what this file does.
- Ruler honesty, added: the slope is measured inside the lane probe (identity_run, same wheel, same session family), not inside the board harness's own window, so a slope transfer to a 511-token board step is a regime transfer. Its value is that it contains no subtracted term; its limit is window behaviour at 511 tokens, which the board's own number does not resolve. Any restatement the operator orders must come from the board harness at the board window, not from these two.

## 4. MTP: my mechanism ruling was half right and the auditor was right about the defect — acceptance moves from 0 to 71.72 per cent when the verify is corrected

- The corrected probe (`r454-g2-fix/`): attempt 1 failed without a result (the all-cache trim helper returned zero — the fix itself was wrong the first time, declared); attempt 2 restored the full pre-draft cache state and completed in 26 s: **426 accepted of 594 evaluated = 71.717172 per cent**, 168 rewind tokens, k=2, matched-basis rate **42.022840 tok/s = 23.902418 per cent** of the frozen k=2 anchor. My recomputation: 426/594 exact; 594 = 198 evaluated per rep over three reps; the frozen reference at k=2 accepts 0.68372 — so the corrected harness now agrees with the reference's acceptance band, where the broken one accepted nothing in 768 attempts.
- So: RULING-4506's claim that the evaluator WAS reached (256/rep) is confirmed; its hope that this might be a mechanism-free reading of MTP is dead, because the reading changed completely once the compare and the cache rewind were fixed. The auditor's structural finding (compare against the wrong position, no cache rewind) is now proven by example, which is the strongest form a finding can take here.
- WHAT IS NOT SETTLED: one confirmation run on one face at one k, with a probe that failed on its first attempt, is a preliminary reading, not a board measurement. And the rate is still only 23.90 per cent of the gated line — the acceptance works, but on this face the speculative path still costs more than the drafts buy (plain decode on the same face is 72.9058 tok/s; the corrected k=2 leg reaches 42.02). MTP stays a gated row with an unmeasured board-protocol position and a named follow-up: k=1 and k=3 on the corrected probe, three reps, board protocol, before the board rows are touched at all.

## 5. Instrument hygiene: my bank silently lost the build log — a `.gitignore` swallow, and my checker did not see it

`r454-g5/MD5SUMS` lists 108 payload files; 105 verify OK at this head and **3 cannot be read: `build/r454-g5-build-session.env`, `build/r454-g5-build.log`, `build/r454-g5-symbol-scan.txt`**. `.gitignore` carries `build/` (line 94) and `/build/` (line 14), so every nested `build/` directory is untracked by default. The doer computed digests for the three files, so they existed on the card; they never reached the repo. Consequence: the C25 artifact that names the compiled tree — the build log with its head and diff file list — is not durable, and the tree identity currently rests on `PROVENANCE.json` plus the wheel digest, not on the log.

CORRECTIVE, mine to build (branch item, not a gate change): the manifest/bank checker must fail any `MD5SUMS` entry whose path is not present in `git ls-files` at the pushed head, and every evidence bank must force-add its build logs (`git add -f`) or name them in a `UNTRACKED-ARTIFACTS.txt` that the checker then rejects. Proven by example, this time in the lane's own bank — the "a bank claim is a file list" rule firing on a bank I accepted.

## 6. ONE-PR RULE and record state, my own counts this turn

Open pull requests: **0** (verified by API at 00:55Z, one-PR rule held). Mirror and hosted record heads identical at `96e881a3`. No CI check-runs on the evidence commits (evidence-only pushes; the repo's lint contract mismatch (black/isort absent, ruff present) remains a standing branch item, not a new finding).

## 7. STANDING ORDER — G5b, in this order, with the named mechanism first (my C15 correction applied to my own gate)

1. **GATE 5b-0, zero card, before any build:** a written read naming (a) exactly which matmul the record branch's packed word-output path changes, (b) why its cost should fall, and (c) the expected magnitude, derived from banked figures, not hoped for. Until that exists, no card minute is spent on G5b. This is the lesson of tonight: I ordered a build whose lever had a flag reader in a file the build did not compile.
2. **GATE 5b-1, tree pre-flight, zero card:** build from the record branch tip; before compiling, print and compare the digest of `harness/f32_logits.py` against the record's expected value, and record the wheel digest the build produces. A digest mismatch aborts the run before the card.
3. **GATE 5b-2, activity proof, card, ~2 min:** one phi4-mini run with the packed flag set to 1, printing the wrapper's own debug line with the packed field present, plus a result file — proof the route EXECUTED. A run without that line is a null and does not buy a timing session.
4. **GATE 5b-3:** score gate against the pinned key at that configuration, bit-exact or stop-and-report (an answer-key move is the operator's act).
5. **GATE 5b-4:** timing at board protocol (511-token window), paired control, three families, both token bases printed, one result file per run, START/DONE stamps, artifacts to hosted AND mirror, build log force-added.
6. **GATE 5c, ~25 s, rides any next card session:** one rig-on, route-on phi4-mini process at the 511-token window, same wheel as 5a, to convert the 0.88 per cent cross-instrument agreement into a same-session paired equality.
7. **MTP follow-up, card, ~2 min:** k=1 and k=3 on the corrected probe, 3 reps, board protocol, acceptance printed per rep. No board edit until then.

BUDGET for the above when the card is next held: about 5 processes and 6 minutes for 5b-2/5b-4 minus the build, plus 11 minutes of build, plus 45 seconds for 5c and MTP extras. Nothing in this list waits on the operator; the two decision items already sent (board MTP rows; which decode ruler is graded) are his and are unchanged by this ruling — section 3 merely gives him the third number he needs.
