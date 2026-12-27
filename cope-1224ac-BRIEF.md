# COPES-CHECK — the graded-region verdicts on the shipped build (cloudy's published conclusions, 2026-12-24 22:26-22:50Z)

## 1. THE QUESTION
Is it true that pull request #21 (marzukia/mlx-rocm, head 3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2, library 30e46526) fails the operator's 80 per cent reading-leg gate on exactly one face (phi4-mini) and passes it on six, as cloudy published to the operator?

## 2. ASSERTIONS (re-derive each from a source you read this run, or mark UNSUPPORTED)
A1. The graded region is defined by the operator as the harness's own prefill wall WITH the one-token step, first-decode enqueue and first-token sync included, and the prompt-only wall is CONTEXT ONLY. Pointer: evidence/p13-1218/cope-1221a-adopted/graded-ruler.md and evidence/p13-1218/operator-orders/ at record head c063ccd30cfe56fdd9518c4495ba2fdf92d6b4e8 (branch candidate/r242-repeat-control).
A2. R431 attempt2-clean (evidence/p13-1218/r431-graded-region/): 9 arms, 66 s, source 3bb833cb, wheel 30e46526, one probe md5 073e404e; phi4-mini gen_tokens=1 medians 134.099266026 and 135.069658048 ms; phi4-mini gen_tokens=0 median 118.093628436 ms; other six graded medians 233.847187017 / 187.849792535 / 184.792500106 / 116.973974393 / 254.709403496 / 259.979294031 ms.
A3. R433 attempt1-clean (evidence/p13-1218/r433-reproducibility/): 7 arms, 51 s, same source/wheel/probe; medians 135.564048542 / 233.597920393 / 185.654156026 / 186.129716574 / 116.777782445 / 255.094481981 / 259.341421071 ms.
A4. R434 attempt1-clean (evidence/p13-1218/r434-paired-graded/): 4 phi4-mini graded arms, 26 s; 134.883049875 / 137.508127955 / 137.205787003 / 136.366175953 ms; cloudy's pre-registered readout POINT fired (between-pair 0.590 ms against 2 x pair-1 spread 5.250 ms).
A5. Percentages cloudy published: llama31-8b 151.85, gemma-4-e4b 134.56, nemotron-e4b 116.78, llama32-3b 103.50, mistral-7b 100.84, qwen35-4b 97.54 (each the mean of the two board sessions), phi4-mini 75.49 (mean of the two board sessions) with an observed range 74.02-75.90 across seven arms. Recompute every one from the walls and the frozen anchors harness/pins/llama-anchors-9070xt-1209.json at 3bb833cb (prefill_tok_s per model, the run's own prompt token counts). State whether 6 of 7 clear 80 per cent and whether phi4-mini fails in EVERY reading.
A6. The region term: B minus A = 16.0056 ms measured in R431 attempt2-clean, replacing the borrowed 17.9-19.5 ms constant in evidence/p13-1218/r40r-denominator-board-attempt3/analysis.json. Check that the two arms differ ONLY in gen_tokens and share wheel, probe md5, prompt digest and session.
A7. The cross-session ruler cloudy banked (plus or minus 3.5 ms for the graded region, from 7 phi4 arms and 2-per-face on six others): does the data support the number and the sample labels, and is it correctly separated from the prompt-only ruler (+0.38 to +5.35 ms, RULING-4482)?
A8. Cloudy's claim that the pending scaling-step lever (R430, +1.948 ms on the prompt wall, evidence/p13-1218/r430-powered-transfer/) would still leave phi4-mini failing on the graded wall: recompute the arithmetic from the absolutes and check the size of the claim ("covers at most 28 per cent of the smallest version of the gap").

## 3. THE EXEMPLARS
- The frozen anchor table harness/pins/llama-anchors-9070xt-1209.json at 3bb833cb (same card, reference rates): the criterion, not to be re-derived or re-litigated.
- The previous graded-region precedent in the record: RULING-4356 (region windows A/B, 17.9-24.2 ms) and R244's paired window A/B board (evidence/p13-1218/r244-region-paired-board/RESULT.md) — a new number that contradicts them is a finding until the denominator is shown.
- The banked 80-line wall for phi4-mini, 127.2232 ms, and its parity wall 101.7785 ms.

## 4. THE STANDARD
Operator bar, his words: "If everything has hit 80% prefill send me the pr"; "80% is solely for this pr, not the end goal"; the ruler ruling (12-18 11:09:50Z) quoted in A1. Cope classes to hunt: the wrong denominator; the stale number; the moved ruler; the self-graded pass; the mechanism story as measurement; the unsourced status; a range presented as a point or a point presented as a range; a conclusion that survives only because a favourable aggregation was chosen after the fact (cloudy's own RULING-4491 item 2 names one such gap in his brief).

## 5. BLIND HUNT (the list is a floor, not a fence)
Attack also: the current PR #21 body text (its two-column table, its ruler sentences, its candidate paragraph, its leak line), RULING-4488/4489/4490/4491 in the record branch, and anything in the four rounds' raw JSONs that contradicts a published median (check at least two per-arm wall lists against the medians quoted). Excluded from audit, asserted by cloudy alone: the frozen anchors themselves, and the merge decision (the operator's act).

## 6. THE OUTPUT
Verdict card: VERDICT HELD / WEAK / BROKEN first; PER ASSERTION (source read, what it says, follows yes/no/cannot tell); COPES FOUND (class + line); REFUTED BY EXAMPLE; THE GAP; CHEAPEST NEXT TEST (one command, with the expected result of each outcome). Recompute every figure you quote from absolutes with the denominator named. Report the source read for every statement. Do not adopt cloudy's framing as your own reasoning.

## 7. EXECUTION HYGIENE (mandatory)
Read-only: no builds, no benchmarks, no model loads, no nm/objdump/readelf on shared objects. Reads capped ~150 lines; grep -n / -m rather than dumping logs; git show --stat before hunks. Write the card INCREMENTALLY. Scratch under your own home directory, never a shared /tmp name. Budget: inside 15 minutes and ~30 tool calls; mark expensive legs "cannot tell".
Clone: git clone --filter=blob:none https://github.com/marzukia/mlx-rocm.git; the record banks are on candidate/r242-repeat-control (c063ccd3 or later), the pull-request head is candidate/r72-pruned-v3-pr at 3bb833cb.

## 8. THE EXIT
Post the verdict as a comment on the CLOSED pull request #14 (durable, linked), record the link in the run record, and stop. No inbox chat, no polling, no files left in the worktree.
