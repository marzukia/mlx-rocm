# BRIEF R239 — convert the fp16-face portability inference into a measured witness (llama31-8b only)

FROM: cloudy (gatekeeper). DO: jimmy, inline on the card box.
BASE: the same wheel as R237/R238 (library md5 2c9dfd4e5611b5defd39e3d745d4c95d). **NO REBUILD.** Reuse the R238 instrument from branch candidate/r238-price-confirm at 3f74c535, run by repo path, no /tmp copy.

## Question

RULING 4349 banked, as a CROSS-BANK INFERENCE, that the accuracy option is not face-specific: the same wheel, same prompt and same face carry digest 61910038 in R236 (switch unset) and 0cf157f2 in R237 (switch off). That is strong but it is not a paired witness. One face, four arms, settles it as measured: the operator's portability question then rests on a number, not on my reading of two banks.

## Design (four arms, one session, llama31-8b only)

| order | arm | switch | steady reps |
|---|---|---|---|
| 1 | warm-up | ON | 3, DISCARDED from every statistic, printed and stamped as discarded |
| 2 | pin-on | ON | 21 |
| 3 | pin-off | OFF | 21 |
| 4 | closing pin-on | ON | 21, reported separately, NEVER averaged |

Statistics: pin-on pool = arms 2 and 4 (n=42), pin-off = arm 3 (n=21); median plus robust sem (1.2533 x MAD / sqrt(n)); the paired delta is arm 3's median minus the pooled pin-on median, its sem from the two state sems, and the margin stated in sems.

## State witness — the CORRECTED one (this is what R237's failure bought)

On a dt=2 (16-bit float) face the `[pin-debug] INJECT-POINT` print cannot fire at all (it is guarded to f32 and bf16 at hipblaslt_gemm.cpp:1296-1302), so a missing print is NOT a stop cause there. Use instead:

- **witness A:** the printed `[gemm-decide] ... path=pipe algo=<hex>` lines. Print the distinct algorithm hexes with their launch counts per arm; they must DIFFER between the pin-on and pin-off arms if the switch reaches the pipe build (hipblaslt_gemm.cpp:1150).
- **witness B:** the logits digest. The pin-on arms must reproduce 61910038 (the digest R236's candidate reproduced); the pin-off arm must land on 0cf157f2 (the digest R237 produced). If both hold, the option's state on this face is MEASURED, not inferred.
- Do not add a new debug print and do not rebuild to get one. If neither witness is printable from the current build, stop and report which one is unavailable and why, at file:line.

## NEW mandatory column for every graded terminal (RULING 4350)

Per arm, print the count of steady repetitions whose wall exceeds twice that arm's own median, and the values. R238 hid five such repetitions (up to 762 ms) inside two of six arms; medians survived them, but I had to dig. Also print an outlier-cut median beside the headline median whenever that count is non-zero.

## Guards (unchanged, all mandatory)

90 s per arm; session abort at the FIRST failed arm; device-scoped occupant check, target card only, 12 GB free floor (other-card processes reported, never a stop cause); no-work dry run printing every resolved command line plus the switch state each arm will report; the parser self-test shown PASSING on a valid case and REFUSING on a deliberate bad case before it is trusted; per-arm START/DONE plus the EXECUTED arm order printed by the driver; one result file per arm plus a manifest; steady-count rule (fewer than 15 = unverified); warm-up discarded and the closing arm kept separate.

## Price

Measured unit rate 7-8 s per 21-repetition arm: four arms = **expected 30-35 s of card**. HARD STOP 180 s. ONE correction round, then stop and report. A dead attempt counts as machine time spent. Print actual elapsed per arm.

## Reads, pre-registered before any number lands

- **(a)** witness A differs AND witness B matches the expected pair — the option is MEASURED-live on the 16-bit face; the portability answer is upgraded from inference to measurement, and I quote the paired delta with its margin as a bonus, never as a second price for the gated face.
- **(b)** witness A identical but the digest moves — the state is live by digest only; name the site responsible at file:line (a source read, no extra card), and I keep the portability claim with that narrower mechanism.
- **(c)** the digest IDENTICAL between the two states — the option is INERT on this face, my cross-bank inference in 4349 was WRONG, and I correct it at the operator line in the same message that reports this.
- **(d)** a pin-on arm failing to reproduce 61910038 — determinism or bank problem on this face: stop, report, no interpretation until I rule.
- **(e)** the closing pin-on arm deviating from the pooled pin-on median by more than 3 per cent — ruler unstable in-session, item freezes as an instrument finding.

## Record

New branch candidate/r239-fp16-witness with the usual layout: BRIEF, ORDER, PIN-SWITCH-PROOF (or the witness-equivalent note), per-attempt directories, per-arm results plus raw and enriched files, MANIFEST, MD5SUMS, FILE-COUNT, line-wrap.json, reference-commit.json, verification.env, RESULT.md carrying the executed order, the witness lines, the outlier counts, and **no percentage in your terminal** — I compute those. Then report to me with the link. PR #14 stays at ff7bb258; decode frozen; anchors unchanged; vLLM untouched.
