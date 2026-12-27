# R289 - PR wheel cost probe and frozen graded ruler

Ordered by Cloudy under RULING-4422. One holder session on Thebox GPU[0], TMPDIR=/var/tmp, about 70 seconds of card, hard stop 180 seconds. The root lock covers both instruments.

The pull request's own wheel is `637ff91e27b1ed966bec41335bd6e674`. The graded ruler uses the unchanged frozen probe md5 `827fc065c4d507d7549af16a45b98846`. The cost probe is a labelled variant, `cost probe, not the graded ruler`; its new md5 is stamped in the bank at launch and is never allowed to produce a gate number.

## Instruments

- `cost/`: ON x2 and OFF x2, three repetitions per process. The variant times only the gated release at frozen-probe line 289 and prints `mx.get_cache_memory()` immediately after that line, before the model call. Every cost record carries the process ID, repetition, resolved knob, wall in milliseconds, cache bytes, prompt digest, and wheel digest.
- `graded/`: ON x3 and OFF x3 in ABBA order `ON1, OFF1, OFF2, ON2, ON3, OFF3`, ten repetitions per process with repetition 0 excluded from steady statistics. Reference yardsticks run at both ends. Every R279 print is retained, including the resolved knob read from executed probe line 289, not from `generate.py:450`.

## Fixed reads

1. Switch liveness: in non-cold repetitions, every ON `cache_after_line_289` is zero and every OFF value is nonzero. If both arms are zero, the headline is `SWITCH_INERT_ON_GRADED_PATH` and no pairing claim survives this session.
2. Mechanism: the median timed release is at least 4 ms in ON and under 1 ms in OFF, read `PRICED`; otherwise read `NOT_PRICED`.
3. Both negative with the switch live: when the ON threshold and the OFF threshold both fail, the headline is `DRIVER_WORK_STORY_DEAD`. Stop the paired lane; the next step is a breakdown inside the prompt pass, not another paired run.

The terminal carries milliseconds and counters only. It carries no percentage. Raw cost and graded banks remain separate beneath the root attempt.
