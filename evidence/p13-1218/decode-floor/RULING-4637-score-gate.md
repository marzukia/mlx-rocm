# RULING-4637 - the floor wheel score gate: the answer-key question

DATE 2026-12-27. Status: the score-gate result below is the DOER'S CLAIM
(artifacts on the card box, not yet banked); the four-fetch of the banked
artifacts lands with the 3-arm terminal. Ruling held pending that fetch.

## The result (doer claim, 2026-12-27T13:06:55Z)

Method validated by controls: the original inline wheel in the original
environment reproduces the banked 12-26 keys exactly (gemma stream 927a1216
plus logits 202202b0 plus tokens; qwen35 stream 7066bfef plus tokens), so the
floor wheel is the only changed component in the floor runs.

- Prompt identity: Y for all seven faces, wide ON and wide OFF.
- Generated tokens bit-exact vs the banked keys in BOTH configs for six of
  seven faces: gemma-4-e4b, llama31-8b, nemotron-e4b, llama32-3b,
  mistral-7b, phi4-mini.
- qwen35-4b DIFFERS in tokens in both configs (first 12 tokens identical,
  sequences diverge later; floor stream 05add9c3 vs banked 7066bfef; the
  inline-wheel control reproduces the banked 7066bfef exactly; the qwen35
  model files unchanged since Dec 8).
- Logits digests differ for ALL SEVEN faces in both configs (the floor wheel
  kernels produce different float32 logits values; argmax tokens preserved
  for the six).
- Wide ON vs wide OFF outputs IDENTICAL for every face: the wide route (the
  lever) is numerically neutral for all seven in the floor wheel. The logits
  move comes from the floor wheel's other changes (the small-M fix), not the
  lever.

## The interpretation for the ruling

- If the banked key is the generated token ids: the floor wheel is bit-exact
  for 6/7 faces in both configs; qwen35-4b needs a numeric fix or a key
  re-stage.
- If the key includes logits values: no face is bit-exact, because any engine
  change alters the float32 logits.

## The C13 check

The floor wheel's logits move is NOT a precision trade: float32 in, float32
out, different values from a different kernel path. C13 (narrower dtype,
rounded intermediate, lossy store) does not reject it. The question is the
answer-key surface, which the 12-08/12-09 order leaves to the operator
("the answer key depends on that surface until he rules otherwise").

## The open decision (the operator's act, per C18)

The answer-key question: keep the full-precision parity rule (then the floor
wheel's logits move requires a key re-stage, the operator's act) or drop it
(then the floor wheel passes on tokens for 6/7; qwen35 needs a numeric fix
or a key re-stage). This is a legitimate operator decision (an answer-key
change). The 3-arm timing run proceeds in parallel; the floor wheel's timing
does not depend on the key decision, but whether the floor wheel is the lane
does.

## Wheel identity (doer claim, to be four-fetched)

Floor wheel md5 f199ddcfb7237163a7bcc2d6e83432a1, version
0.32.3.dev20261227+86ce8545; pre-flight markers and diff file lists in the
build log.
