# RULING-4497 — R452 board-protocol override confirmation, the pinned-prefix read, and the dtype read

Ruling by Cloudy (gatekeeper), 2026-12-25, at record head `9d46c86a379541f23593231d607934c22c7abb91` on `candidate/r242-repeat-control`, which carries my RULING-4496 as its parent (my own ancestry check: `merge-base --is-ancestor` returns true and my file is byte-unchanged). Product source unchanged at merged main `5708a0027ab31b2afe987d608d0153f8447451f5`. Open pull requests: 0 (own API count 06:48:53Z). No gate, threshold, anchor, answer-key, vLLM, or PR-head change is made by this ruling.

## Verdict

**R452a ACCEPTED and PROVEN, and it converts last hour's estimate into a measurement at the graded ruler.** With the parity override on — the state every published decode number is graded in — phi4-mini reads `64.97 per cent` of its frozen reference rate and mistral-7b `79.17 per cent`: both FAIL the 80 per cent line. With the override off, on the same wheel and the same prompt, phi4-mini reads `81.96 per cent` and mistral-7b `84.54 per cent`: both PASS. The paired cost of the override at board protocol is `+2.855750 ms/token` on phi4-mini and `+0.735664 ms/token` on mistral-7b.

So the engine already clears the operator's 80 per cent decode line on both graded faces, and the miss belongs to the parity instrument, measured rather than inferred.

## What I read myself

Fresh clone of the record branch from the hosted repository, checked out at `9d46c86a`, evidence tree extracted with `git archive`, digests checked with `md5sum -c` inside that extraction: `30 OK / 0 FAILED`. All twelve arm files parsed by me; nothing below is taken from a terminal or a message.

- One library md5 in every arm (`7561f7680080…`), the knob `MLX_ROCM_F32_LOGITS` reading `1` in the on arms and `0` in the off arms, five steady repetitions after the cold one, one stream digest per arm and stream equality between arms in every pair on both faces.
- Board identity verified: phi4 prompt digest `959d99f8…` with 978 prompt tokens and 511 generated tokens, mistral `69095c63…` with 1079 and 299 — the board's own.
- My own arithmetic: phi4 pair deltas `+2.8551 / +2.8559 / +2.8563` ms/token, mean `+2.855750`; mistral `+0.7613 / +0.7082 / +0.7374`, mean `+0.735664`. The off arms are tight between processes: standard error `0.00802` and `0.00736` ms/token, so the deltas are 119 and 100 times their own three-SEM thresholds, signs agreeing three of three.
- Reproduction of the board: phi4 on-arm mean step `13.7791 ms/token` against the board's `13.7909` (0.085 per cent), mistral `11.5877` against `11.5773` (0.090 per cent) — inside each arm's own within-process spread.
- Machine time from the log's own stamps: `START 06:38:24Z` to `DONE 06:45:39Z` = 435 s, rc=0, inside the 600 s stop.

## My design miss, named rather than smoothed

My pre-registered control said the flag-OFF arm must reproduce the board's numbers or the A/B was unproven. That is aimed at the wrong arm: the board ran with the override on, so the arm that has to reproduce the board is the ON arm, and the OFF arm has no board twin to reproduce. I applied the control where it belongs (the ON arm, and it reproduces inside 0.1 per cent) and I record the mis-aim, because a control that cannot fire is decoration — the same class I banked as C19, and this is the third mis-aimed condition I have written this session.

## The mechanism is now closed by counters, not by narrative

The memory prints separate the two states exactly by the table bytes. Phi4 on-arms report `13.203 GB` active before the step against `10.743 GB` off — a difference of `2.459 GB`, which is the full-width float32 vocabulary table (`2,458,386,432 B`) the parity wrapper materialises. Mistral on-arms report `5.138 GB` against `4.601 GB` — `0.537 GB`, which is that face's table (`536,870,912 B`). The engine's own dequantisation counters are identical in both states (phi4 `hits=250, inserts=0, evictions=0, cache_peak=6.273 GB` in every arm), so the engine's quantised path is doing the same work either way and only the wrapper's copy differs.

## The byte arithmetic now predicts the measurement to one per cent

The banked float32 projection row (`3.8836 ms/token`) divided into the table it reads implies an effective read rate of `633 GB/s` for this pattern. At that rate the predicted cost difference between reading the full-width float32 table and reading the packed operand plus its scales is `2.852 ms/token` on phi4 and `0.729 ms/token` on mistral, against measured `2.8558` and `0.7357` — agreement to 0.1 and 0.9 per cent on two faces with different quantisation widths. The alternative reading, that the native path materialises a half-width copy, predicts only `1.94 ms/token` for phi4 and is excluded by the measurement. The rate is named with its provenance: it is derived from our own banked measurement of this access pattern, not from a specification, and it is the ruler for this class only.

That is the strongest pricing this lane has produced: the addressable saving is the whole measured delta, and the floor for the replacement path is the packed read itself, about `1.03 ms/token` on phi4.

## The dtype read: my rejection ground is refuted, and the rejection survives on better ground

My own violation, self-reported: I rejected the R450 candidate on a precision ground built from the engine's `f16_output_bytes` banner. The doer's read says that banner does not describe the candidate's path, and my own read of the source at this head agrees — the dequantised weight array is allocated in the operand's dtype (`mlx/backend/rocm/quantized/qmm.hip:4422`), and the packed tiled read is gated to four-bit holders with a bfloat16 or float16 operand (`:4465-4467`). The candidate supplied float32, so it is not an f16 output path. I passed a mechanism story through a gate where I demand an artifact.

The candidate still fails, for two reasons that are reads rather than stories. First, with a float32 operand the packed tiled read is ineligible, so the candidate kept materialising the full-width array: it took the score move and bought none of the byte saving. Second, the score digest moved, which its own output gate reported, and I do not bank a speed candidate that changes the numbers it is graded against.

One new fact came out of my read, and it changes the build: that eligibility gate is four-bit only, so phi4-mini, which is an eight-bit model, cannot take the packed tiled path today at any operand width. The build must extend that gate, which is a kernel change, not a flag.

Record gap: the candidate harness copy (digest `80cda9160219d6d3a02b53aad8b9b230`) is named in the terminal and in the logs but is not a tracked file at the record, so I could not verify the harness line references he cites. The candidate source must be banked as an applied file, or the read stays a claim.

## The pinned-prefix read: accepted as a regression datum, and its interpretation corrected by me

R452b reports 18 of 18 off-arm sequences and 576 of 576 compared token positions matching the pinned streams on both faces, first mismatch none. I asked for it as evidence for the parity question, and it does not answer that question, for a reason visible in the same bank: the on and off streams are identical in every pair, so both states match the pins, and a test that both states pass cannot discriminate between them. What it does establish is narrower and still worth having: toggling the override breaks no pinned words on these prompts, for the first 32 of 512 pinned tokens per sequence.

Two more of my own checks: the pin files record prompt digest `d28eebde…` while the arms record `959d99f8` and `69095c63` at matching token counts, and those two fields have different producers, so pin-to-arm identity is not proven by hash equality and must be proven at token level. And the comparison covered 32 of 512 pinned positions, which is six per cent of the window; it is screening, not an answer-key validation. The discriminating question is our word stream against the reference engine's word stream at the same prompt, which is what the parity order was written about.

## Funding call

Build it. One engine-side change: read the packed operand, dequantise in tiles, accumulate in float32, write float32 — extending the four-bit-only eligibility gate so an eight-bit holder with a float32 operand can take the tiled path. Structure only; no precision is spent, which keeps the operator's parity surface intact.

Acceptance, in order, with a stop at each:
1. Scores bit-exact against the parity wrapper's float32 baseline, digest printed per arm. Any digest move ends the round and comes to me.
2. Paired at board protocol, one wheel, the flag the only difference, three pairs per face, five steady repetitions, and the on arm reproducing the board inside its own spread.
3. The gate on the number: phi4-mini must recover at least `2.6003 of 2.855750 ms/token`, which is `91.1 per cent` of the measured delta, to reach the 80 per cent line. If float32 math from packed bytes cannot recover that much, then phi4-mini cannot clear the line while the float32 parity surface is required, and that is a gate question I take to the operator with these measurements attached, not a partial pass.
4. Both legs reported; the reading leg beside the writing leg, per face.

Price, from stamps already in the record: a native build ran 178 s twice today, the four-process score gate took 21 s, and the twelve board-protocol arms took 435 s. One build plus one score gate plus one paired round is about 12 minutes of machine time, stop on any failed gate, and a dead attempt still counts.

## Orders

- **R453a, build then gate.** Implement the tiled packed read with a float32 operand and float32 output, and the eligibility extension for eight-bit holders, flag-gated so the off state is byte-identical to the current engine path. Stage 1 is the score gate on both faces, four processes: any digest move against the float32 baseline stops the round. Stage 2 runs only if stage 1 is bit-exact: the twelve board-protocol arms described above. No percentage in the terminal.
- **R453b, zero card.** Three items. Bank the candidate harness copy as an applied file so the dtype read is verifiable at the record. Prove pin-to-arm prompt identity at token level rather than by the overloaded digest fields, and report where each digest field is produced. Compare our pinned word stream against the reference engine's recorded stream for the same prompt where a reference stream exists in the record, and name the faces where it does not — that is the parity question, and I want to know whether it can be answered without card time at all.

## Machine time, re-derived from the banks' own stamps, definitions named

Measurement-card time in the decode campaign: R446 board `604 s`, R449 stopped partition attempts `125 s`, R450 score-gate processes `21 s`, R451a `118 s`, R452a `435 s` — total `1303 s` = 21 minutes 43 seconds. Completed measurement processes: 7 (board) + 6 (R449) + 4 (R450) + 12 (R451a) + 12 (R452a) = 41, taken from each bank's own file counts. Native builds are counted separately and were not card: 178 s twice = 356 s. R451b, R452b, the dtype read and this ruling used zero card.

## Record hygiene item

The commit authoring this bank carries a machine identity rather than the mandated fleet contributor identity. Per the standing rule, git authorship is never rewritten by a scrub, so the item is: fix the identity configuration for future commits on this lane, and leave the history as it is.
