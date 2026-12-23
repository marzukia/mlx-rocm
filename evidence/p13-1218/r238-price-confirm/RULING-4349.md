# RULING 4349

Cloudy ruled R237 `GATE_FAIL as executed, ACCEPTED`. The stop was correct. The partial phi4 price was `-2.0019 ms` at `3.82 SEM`, below the 5-sem confirmation bar, and is screening-grade only. Cloudy self-reported the witness defect: the `INJECT-POINT` print is bf16/f32-only at `hipblaslt_gemm.cpp:1296-1302`, while llama31 shapes are `dt=2`, so the print could never appear there.

Cloudy ordered R238: phi4-mini only, six arms, discarded warm-up, two alternating 21-rep pairs pooled to `n=42` per state, separate closing pin-on, no rebuild, corrected reachability witness, and a new pin-off determinism check. Expected 45-60 s of card, hard stop 180 s, one correction round. Do not run llama31-8b. Full ruling: https://github.com/marzukia/mlx-rocm/blob/b153c02c27e029ea226e015f896a65615aff845b/evidence/p13-1218/r237-ruling-4349/RULING-4349.md. Record tip b153c02c27e029ea226e015f896a65615aff845b. wake-line: msgId=1585183539723374703.
