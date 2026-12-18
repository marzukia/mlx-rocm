# P13.2b round 9 terminal (the per-class decode budget, the k=1 serialized instrument, 12-18 20:20Z)

The cloudy ROUND 8 ruling item 5 + the cope-check t4108 item 5 amendment, executed: OUR per-class time budget for the decode step, the k=1 serialized instrument (the P10/P11 protocol) applied to us. One session (r9a1), one face (phi4-mini), 30 steps, one wheel (so 7d405d81, same-content), no fix work. The standing instrument rule (the cloudy swap ruling) is satisfied by construction: single arm, no cross-arm pairing.

## The amendment (the cope-check t4108 item 5)

- The expected launches per step come from a MEASURED counter: the [cap] node count from a captured step in the same wheel/session (the provenance named on the ops-expected line).
- BOTH class counts published: the measured 583 (the captured graph's node count) + the code-derived 614 (the P11.3 class, for reference, not the ruler).
- The capture step runs AFTER both walls (the arena would charge the +6.35 pool-debt class to the wall pair; the walls stay arena-free, the 13.48 class).

## The wall pair (before any table)

| Arm | Wall (ms/step) | n | Stream |
|---|---|---|---|
| Un-instrumented (the 13.48 battery class) | 13.5202 | 30 | dec10da56294b833 (valid output, the r8a2 ARM1 window class) |
| Instrumented (the serialized) | 25.6629 | 30 | dec10da56294b833 (bit-identical - the instrument moves no words) |

Instrument cost: 12.1427 ms/step (the serialized overhead, stated next to every figure).

## The ops arithmetic (the standing control, the amendment applied)

- ops-seen: 11610 = 387.0/step (the wrapped op-creation calls, the views not wrapped, no launch).
- ops-expected: 583 (the MEASURED counter: the [cap] node count, the same wheel/session; the provenance named) vs the code-derived class 614 (published for reference, NOT the ruler).
- op_coverage: 387/583 = 66.4% (below the 85-100% band - the views not wrapped, stated).

## The per-class table (BOTH columns, per step)

The floor: 31.38 us/op (the instrument overhead / the ops-seen, the reference's 18.2 us/op class). The assumption: the uniform per-op sync floor, stated. The floor-corrected column = the serialized - the floor x n (the arithmetic printed on every row).

| Class | n/step | Serialized (ms) | % | Floor-corrected (ms) | Floor-corrected (us/op) |
|---|---|---|---|---|---|
| GEMM | 128.0 | 10.4634 | 48.91% | 6.4473 | 50.4 (the matmul class, not comparable to the reference's non-matmul 1-3 us) |
| ROPE | 64.0 | 3.0924 | 14.46% | 1.0843 | 16.9 |
| RMSNORM | 65.0 | 2.4863 | 11.62% | 0.4468 | 6.9 |
| ADD | 64.0 | 2.2283 | 10.42% | 0.2202 | 3.4 |
| ATTN | 32.0 | 1.5667 | 7.32% | 0.5626 | 17.6 |
| KVWRITE | 32.0 | 1.4566 | 6.81% | 0.4526 | 14.1 |
| EMBED | 1.0 | 0.0524 | 0.24% | 0.0210 | 21.0 |
| ARGMAX | 1.0 | 0.0453 | 0.21% | 0.0139 | 13.9 |

The shares (the instrumented 21.3915 ms step): GEMM 48.9% / ATTN 7.3% / REST 43.8%. Floor-corrected (total 16.1338 ms): GEMM 40.0% / ATTN 3.5% / REST 56.6%.

## The consistency note (stated, not hidden)

The floor-corrected total 16.1338 ms exceeds the un-instrumented wall 13.5202 ms by 2.61 ms (+19%) - the uniform-floor assumption's error class (the floor is the instrument overhead amortized over the ops-seen; the per-class subtraction mis-allocates where the true per-op overhead varies). The serialized column is the measurement; the floor-corrected column is the subtraction with the stated assumption.

## The KV-window caveat (stated)

The un-instrumented wall runs at KV 980-1009, the instrumented wall at KV 1010-1039 (sequential segments of the same stream; the attention work grows ~3% across the pair) - a small bias on the instrument cost, stated.

## For his decision (the ROUND 9 ruling item)

The single class with the worst deviation from the reference (the non-matmul 1-3 us class, the sizing ruler), then ONE structural fix candidate for that class, priced in ms/step before a build. The per-op deviation ranking (floor-corrected): ATTN 17.6 us (the worst per-op deviation, 0.5626 ms/step at 32 calls) > ROPE 16.9 us (1.0843 ms/step at 64 calls - the largest absolute non-matmul cost) > KVWRITE 14.1 us (0.4526 ms/step at 32) > RMSNORM 6.9 us (0.4468 ms/step at 65) > ADD 3.4 us (0.2202 ms/step at 64).

No speed sentence (the standing instrument rule: single arm by construction).

## Provenance

- The r9a1 raws: evidence/p13-1218/r9a1/ (the phi4_r9a1.log + the session.log, the path-clean, the leak scan 0 hits).
- The wheel: the so md5 7d405d81 (same-content across the session).
- The probe: the r9_probe.py + the r9_run.sh (tracked, the path-clean, the per-run naming per the C15 class; the runner carries MLX_PURE_DEBUG=1 for the [cap] print).
- The [cap] line is captured at fd 2 (the wheel's C fprintf; a sys.stderr redirect does not catch it - the r8a2 lesson).
