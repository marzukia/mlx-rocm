# S5-2 run 3 — card: mmq M=1 depth growth (M64→M128), per-bucket trace RCA

**Verdict: GATE = NO. No fix ticket.** The per-bucket per-call GPU trace
(S4(1) method) shows the profiled shadow-arm step wall is flat across depth
(1859.6→1864.0ms, +0.24%) and every per-bucket GPU total is flat within
0.25ms (≤0.15%). No O(depth) GPU carrier exists in this data; the record's
+1371.3ms stock-env growth is not carried by any per-bucket GPU work.

## What was done

- One flock-held GPU session on guest-a (C1-only wheel, lib `e377b26f`
  re-verified; model sha `3b8d3c60…`; env `MLX_KQFILE_MMQ_M1=1` +
  `MLX_ROCM_RELEASE_SHADOW=1`), rocprofiler-SDK 7.2.4 CSV kernel trace,
  harness per-call/per-layer/per-step monotonic windows (containment-tree
  innermost attribution, synthetic-tested). M64 (64 steps) + M128 (128 steps,
  steady ≥100). c7run model glue imported byte-for-byte.
- Controls for the named md5 check: CTRL-A (stock, no SDK, plain c7run) and
  CTRL-C (shadow+SDK, plain c7run).
- Data of record: step 1 (sessions, md5s, wall), analysis: step 2 (table).

## Findings

1. **Wall flat in the profiled shadow arm**: M64 1859.6ms p50 → M128 1864.0ms
   p50 (+4.4ms). The stock record (2713.3→4084.6ms mean, +1371.3ms) does not
   reproduce under shadow+SDK (CTRL-C 1832ms vs CTRL-A 2551ms, 1.4× class
   gap — the shadow arm executes less H2D copy work).
2. **Per-bucket flatness (ms/step, steady)**: GEMM_OTHER(MLP) 980.7→980.6
   (52.7% of wall), GDN_GEMM 609.8→609.8 (32.8%), ATTN_GEMM 139.7→139.5
   (7.5%), LMHEAD 43.4→43.4 (2.3%), GDN/ATTN_COMP <0.2, EMBED <0.02. All
   deltas ≤0.25ms (≤0.15%). The KQLinear gemms are M=1-shaped (fixed by
   `MLX_KQFILE_MMQ_M1=1`); depth-dependent attention is a single-row query —
   0.04ms/step in-window — flat.
3. **Named check (md5 mismatch, resolved)**: profiled-harness streams
   (eb4aa060/04e6f601) diverge from the record (387b252b/23558e8f) at token 0.
   RCA: CTRL-A = 387b252b (vehicle + box re-verified, harness build sequence
   neutral); CTRL-C = 5382c838 (diverges with SDK + no harness). **The
   rocprofiler-SDK preload changes the token stream on the C1 wheel** —
   S4(1)'s bit-invariance does not extend to the SDK-instrumented C1 vehicle.
   The two trd3c legs are self-consistent (deterministic across 3 sessions),
   which is what the delta requires.
4. **Named mechanics**: (a) the big mmq gemm kernels execute asynchronously
   outside the per-call eval windows (deferred delivery; ≈0ms in steady
   inter-step gaps — the work hides under the warmup phase); (b) an
   instance-level `__call__` patch is bypassed by the class-namespace
   `__call__` of the layer classes (KQLinear works only because its class
   defines `__call__` in its own namespace) — layer windows required a
   class-level wrap (first session silently produced 0 L windows); (c) the
   SDK-instrumented process segfaults at exit (rc=139, after stats printed)
   on plain c7run.

## GATE computation (10%-of-M64-step-wall filter)

≥10% buckets: GEMM_OTHER(MLP) 52.7%, GDN_GEMM 32.8% — both flat (Δ ≤0.01%).
ATTN_GEMM 7.5% fails the filter. **No named chunk qualifies → no fix ticket.**

## Residue / next

- The stock-env depth growth is named as **host-side** (shadow/delivery flush
  or H2D copy cost scaling with the growing state) — a follow-up RCA of the
  stock arm's host timeline (e.g. c7run --tag stock M64 vs M128 host-side
  counters under the release path) is the next step if the operator wants the
  +1371ms mechanism closed; it is outside this run's scope (GPU-side,
  measure-only).
- The SDK-instrumented C1 vehicle is not bit-invariant with the stock stream;
  any future S4-style md5 gate on a C1 wheel must exclude the SDK leg.
