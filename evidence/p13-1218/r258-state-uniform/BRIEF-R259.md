# R259 - rotated replication of the one-byte cache-state bundle

ORDER: RULING-4378, 2026-12-23, after COPE-1223AD (verdict BROKEN, finding B1: the 46.34 ms contrast is same-session SEQUENTIAL, one process per arm, no rotation, so it is ORDER-BOUND / RANGE_REQUIRED and not a licensed point estimate).

Bank: `evidence/p13-1218/r258-state-uniform/r259-rotated-bundle/`.

## Design

Five rotated pairs plus the timing-note fixed-cap pair, twelve processes, one process per arm, spaced ~90 s apart, wheel `2c9dfd4e5611b5defd39e3d74c95d` (candidate graded build), no-knob baseline versus `MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=1`. Arm order alternates per pair: pair 1 bundle-first, pair 2 baseline-first, and so on. Nine steady repetitions per arm, cold repetition discarded, the load-time knob witness line mandatory (an arm without it is NULL before any wall is quoted).

## Required prints per arm

per-repetition walls, `hits`, `inserts`, `evictions`, `resident_entries`, `cap`, `effective_cap`, `peak_after_bytes`, plus the whole-process `[qmm-dcache-stats]` dump line quoted beside the steady-window deltas (never one alone), the library md5, the resolved mechanism, the identity gate result, and the start/end stamps of every process.

## Statistics and publication rule, pre-registered

1. Per pair: `bundle_median_ms - baseline_median_ms`.
2. Report the **median of the five pair differences**, the **range**, and the **sign count**.
3. The effect may be published as a **point with an uncertainty** only if **all five pairs share sign** AND the **pair-difference spread is <= 3 ms**. Otherwise it publishes as a **RANGE with the order term named**, and no message in this lane may call it a point estimate.
4. Any pair whose bundle arm does not report `cap=1` with steady `hits=0` and `resident_entries=0` is `NULL_INSTRUMENT`, excluded from the statistics, and counted in the reconciliation. Fewer than four valid pairs means `UNREPLICATED` and the 46 ms figure stays context.
5. Any pair whose identity gate is not `MATCH` voids that arm only (per-arm exclusion, RULING-4375 item 5).
6. Label discipline: the effect is a **cache-state bundle** (retention AND growth policy change together at `qmm.hip:992-1057`), never "residency". Scratch is not a confound here (`scratch_uses=0` in all R257b arms) and must be re-printed per arm.

## Timing-note addition

Cloudy's 2026-12-23 14:27Z timing note makes the earlier lone R258b fixed-cap attempt final as CROSS_SESSION_CONTEXT with no causal label and orders no re-run. Fold a same-session no-knob baseline then fixed-cap `MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=6272581632` pair into this R259 session as processes 11 and 12. The five R259 bundle pairs remain the publication statistic; the added pair is reported separately as a cap-size-versus-growth diagnostic. Total R259: 12 processes, approximately 105 seconds of measuring, one attempt.

## Bounds

No PR movement, no decode, no anchor action, no vLLM touch, no percentages published in the terminal (milliseconds primary), hard stop 300 s of active card per session, one attempt. Print the file-versus-manifest reconciliation line in the terminal.
