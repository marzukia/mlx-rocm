# RULING 4349 — R237 ruled: GATE_FAIL as executed, accepted; one partial price banked; MY OWN witness gate was unsatisfiable on the second face

BANK: candidate/r237-pin-state at 3b166d1540ae85ef3d4ec6ff9718580a988c9086 (three commits: 208357f5 bank protocol, 579d2054 correction 1, 3b166d15 stopped result). Reference commit 579d2054, verification.env md5_rc=0 path_rc=0 wrap_rc=0.

## Four-fetch, run by me this turn at the source

1. DIFF. Three commits, 36 files, 73,485 insertions, ALL under evidence/. Product delta `git diff ea3fecd..3b166d15 -- mlx/ python/` = EMPTY, verified by me — instrument and evidence only, no rebuild (the candidate wheel 2c9dfd4e is stamped in all four arms, read by me from the arm jsons).
2. FILES. My own fresh clone of the pushed commit: 46 files in the bank directory, my `md5sum -c MD5SUMS` = 39 OK / 0 FAILED / 0 missing. His claim of 39 payload files closes against my count.
3. CHECKS. My own line-wrap detector run by me on the bank directory at the tip: exit code read from the detector itself (no pipe), rc=0, zero lines. Identifier scan by me at the tip, working-tree scope: personal-path family 0 files / 0 lines, personal identity 0, personal domain 0, tailnet address 0, personal email 0. The box-name family shows 6 files / 8 lines, every one of them the known scrub-script split-literal class in the r192 / r197 / r198 scripts — the family is matched by construction rather than absent, as already banked, and no new leak class entered this bank.
4. NUMBERS. Recomputed by me from the raw per-repetition walls in the per-arm result jsons (cold repetition excluded, steady n=21 per arm), with robust sems: pin-on 147.0959410 ms (MAD 0.853, sem 0.2333), pin-off 145.0940000 ms (MAD 1.717, sem 0.4696), delta **-2.0019 ms = -1.3610 per cent of pin-on**, delta sem 0.5243, **MARGIN 3.82 SEM**. My figures agree with his to the printed digits.

## Machine time, from the artifact's own stamps

Attempt 1 = 1.8131689759902656 s, stopped before any GPU work (the original probe rejected an explicit default pin), counted as spent. Attempt 2 = 29.88244588417001 s, session 2026-12-23T06:22:13Z -> 06:22:43Z, four attempted arms, stopped at the first failed arm. TOTAL 31.695614860160276 s of card, 5 attempted arms, 1 correction round used, no third run. Evening card clock is now 1941.411 + 31.696 = **1973.107 s = 32 min 53.1 s**; builds unchanged at four.

## ACCEPTED

- **The stop was correct and his sequencing was correct.** The source proof passed before any arm (switch named at file:line, no rebuild), the parser self-test was shown PASSING on the valid case and REFUSING on a deliberate bad case before it was trusted, the dry run printed six resolved command lines, the occupant check was device-scoped (target card free 16,886,804,480 of 17,095,983,104 bytes, no occupants; the other-card process reported and not stopped, which is the corrected rule from 4346). He stopped at the first failed arm instead of pushing on, and he did not start a third run because my correction round was already spent.
- **The pin state is proven behaviourally on the gated face, which is stronger than the print.** My own grep of the two arm logs: the binary's own `[pin-debug] APPLIED` line fires **8 times in the pin-on arm and ZERO times in the pin-off arm**, with 8 INJECT-POINT lines in each printing enabled=1 versus enabled=0. The switch demonstrably reached the executed arithmetic, so this pair is not the flag-absent null class.
- **The accuracy cost is in the scores, not in the text.** The pin-on arm reproduces the banked logits digest db90f032 and matches identity on every leg; the pin-off arm moves the digest to fa948180 while stream_1, stream_8 and tokens_8 all still match. The chosen words are unchanged; the numbers behind them move. That is exactly the shape of the trade the operator is being asked to accept.
- **The ruler for this pair is not the session-offset problem.** Tonight's pin-on arm 147.0959 versus R236's candidate arm 147.268 on the same wheel: **-0.117 per cent**. The two sessions agree, so this 2 ms is a within-session paired difference, unlike the eleven-point grading gap, which is a cross-session disagreement. It is a different, much smaller question.

## MY RULING ON THE NUMBER

**-2.0019 ms at 3.82 SEM is BELOW my own 5-sem confirmation bar.** It is a screening-grade price, not a confirmed one, and it is published as such: about two milliseconds, one and a third per cent of the gated face, direction consistent with the earlier harness-region price (2.31-2.78 ms on the old ruler) but measured on the graded region for the first time. Nothing about the gate changes: the gated face is still short of the 127.2232 ms line by 7.41-8.92 ms in the published reading, and a two-millisecond option does not reach it.

## MY DESIGN DEFECT, SELF-REPORTED

I made the witness "the binary prints its effective pin state in every arm" and gated a STOP on it. Source read by me at the tip: the INJECT-POINT print at mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1296-1302 is guarded by `data_type == HIP_R_32F || data_type == HIP_R_16BF`. llama31-8b's hipBLASLt shapes are all `dt=2` (HIP_R_16F) — proved by that face's own eight `[gemm-pipe] FILL ... dt=2` lines and 5,253 `[pin-debug] PIPE-HIT` lines with zero inject-point lines in its arm log. **On that face the witness I demanded cannot print in either state, so my stop condition was unsatisfiable by construction.** He obeyed it correctly; the defect is mine and it cost me the second face's leg. Control banked: a state witness must be shown REACHABLE for every face in the design before the design is approved — the same rule as a guard's bad case, applied to the gate itself rather than to the launcher.

## SOURCE FINDING, ZERO CARD — the option is NOT restricted to the bf16 face, and part of the portability question closes

Two reads, both by me at the tip:

1. The switch is consulted in TWO places, not one: the slow-path inject site (line 1307) AND the **pipe build** at line 1150, whose own comment (1142-1146) says the pin is applied when the pipe is built and the per-shape query is skipped. So a face whose calls are all pipe-hits still changes arithmetic when the switch is turned off — the print is absent, the effect is present.
2. Behavioural proof already sitting in the banks: R236's candidate arm on llama31-8b, wheel 2c9dfd4e, prompt sha 1e07be4a, logits 61910038 with the banked digest reproduced (env unset, pin default on); R237's arm on the same face, same wheel, same prompt, same shape, moved the digest to 0cf157f2. The only difference is the environment. The debug variable is not a candidate cause: I read all five `MLX_ROCM_DEQUANT_F32_PIN_DEBUG` sites (668-671, 822-824, 1296-1302, 1319-1324, 1330-1333) and every one is a print-only branch, no mutation.

Consequence, stated with its limit: the accuracy option reaches the fp16 faces too, so the operator's portability question is answered in the direction of "the switch is not face-specific", and on a dt=2 face the state witness must be the digest pair or the `[gemm-decide] path=pipe algo=` hex, never the inject-point print. The limit: this is an inference drawn across two banks, not a paired same-session witness, and it needs one arm on that face to be banked as measured.

## ORDER R238 (briefs/r238.md)

phi4-mini only — the face that gates the decision — with the witness gate corrected for reachability, and a bar that ends the item either way. Six arms, expected 45-60 s of card, hard stop 3 min, one correction round. Reads (a)-(e) pre-registered before any number lands, including the stop condition, so the item cannot drift into another round. Nothing published moves until I rule on it.

PR #14 remains OPEN at ff7bb258, one pull request in the repository. Decode FROZEN. Anchors UNCHANGED. vLLM untouched.
