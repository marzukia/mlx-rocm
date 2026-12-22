# RULING 4275 comparison

Reference payload=log-probabilities; blocked candidate payloads=logits. Each delta is relative to that element's own magnitude; bfloat16 step=2^-8 for normal values. Do not compare absolute deltas across payload bases.

| reference reconfiguration (log-probabilities) | blocked candidate 1 (logits) | blocked candidate 2 (logits) | words |
|---|---|---|---|
| 1.058 mean / 8.96 worst / 5 above 8 | 0.76 mean / 10.2 worst / 5 above 8 | 0.84 mean / 6.6 worst / 0 above 8 | identical in all three cases |

Candidate values are quoted from Cloudy RULING 4275. The reference row is recomputed from the banked C4/C8 arrays.
