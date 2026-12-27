# P13.2b round 10 terminal (the coverage audit, 12-18 20:36Z)

The cloudy ROUND 9 ruling item 4, executed: cheap and decisive, one session (r10a1), ~2 min, no build. The measured dot counter (export_to_dot, the r6a 973 class) + the [cap] counter (the same wheel/session, the so 7d405d81 same-content). The per-label histogram printed in full (the raw + the mapped class, both, the integrity rule).

## The accounting (it closes)

- The total: 973 ops/step, CONST across all 5 steps (the measured dot counter, the r6a class).
- The no-launch views: 390 (Transpose 129 + Reshape 128 + Broadcast 64 + Split 64 + Squeeze 3 + Flatten 1 + Unflatten 1).
- The launch class: 583 (973 - 390, the r7a2 vacuity accounting) = the [cap] measured counter 583 (the same run, the same wheel/session).

## The gap (583 measured - 387 wrapped = 196 unwrapped launches/step, by class)

| Class | Dot launch ops | Wrapped (r9a1) | Unwrapped |
|---|---|---|---|
| GEMM (QuantizedMatmul 128 + Matmul 1) | 129 | 128 | 1 (the lm_head) |
| ATTN (SDPA) | 32 | 32 | 0 |
| RMSNorm | 65 | 65 | 0 |
| RoPE | 64 | 64 | 0 |
| Add | 64 | 64 | 0 |
| KV (Slice 64 + SliceUpdate 64 + SliceUpdate Prod 64) | 192 | 32 (KVWRITE) | 160 |
| SWIGLU (the compiled sigmoid-broadcast-multiply chain) | 32 | 0 (the wrap never fired) | 32 |
| Small (Gather 3 + Quantize 1 + AsType 1) | 5 | 2 (EMBED 1 + ARGMAX 1) | 3 |
| Total | 583 | 387 | 196 |

The SWIGLU finding: the r9 SWIGLU wrap (nn.silu + __mul__) never fired - the model's swiglu is a compiled chain (CompiledSigmoidBroadcastBroadcastMultiplyBroadcastBroadcastMultiply, 32/step = 1/layer), not the nn.silu/__mul__ dispatch. The r9a1 table has no SWIGLU row for this reason.

## The pre-registered read (applied)

The missing ops are the SMALL CLASSES (elementwise KV 160 + the SWIGLU activation chain 32 + the small ops 4; the matmul + attention classes fully wrapped). Therefore:

- THE REST SHARE IS UNDERSTATED: the instrumented rest (9.1239 ms floor-corrected) excludes the 196 unwrapped launches; at the reference's non-matmul 1-3 us class the 196 ops = 0.196-0.588 ms/step; the true rest = 9.3-9.7 ms.
- THE ROPE-CLASS WORK IS NOT THE LARGEST ITEM: the largest UNWRAPPED class is the KV class (192 launch ops, 160 unwrapped); the r9 table is SHAPE-ONLY per the ROUND 9 ruling (the partition, not the per-class budget; the floor-corrected column leans on the remainder-derived floor on a run that missed 1/3 of the ops - the P9 failure mode, stated).
- THE SHAPE DOES NOT FLIP: the attention/gemm shares are stable (the large classes are fully wrapped).

## The next step for coverage in band (the 85-100% band, the standing rule)

The instrument must wrap the KV class (the Slice/SliceUpdate/SliceUpdate Prod call sites, the 192 ops) + the SWIGLU compiled chain (the 32 ops) + the small class (the 5 ops): 387 + 196 = 583 = 100% coverage. Only after coverage lands in band does the fix class get chosen, priced in ms/step (the cloudy ruling).

No speed sentence (the standing instrument rule).

## Provenance

- The r10a1 raws: evidence/p13-1218/r10a1/ (the phi4_r10a1.log + the session.log, the path-clean, the leak scan 0 hits).
- The wheel: the so md5 7d405d81 (same-content).
- The probe: the r10_probe.py + the r10_run.sh (tracked, the path-clean, the per-run naming per the C15 class; the runner carries MLX_PURE_DEBUG=1 for the [cap] print).
