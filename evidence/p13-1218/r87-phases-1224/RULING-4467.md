# RULING-4467 — the reference's two attention families are BOTH prompt work; my 16:14 "two launches per layer" difference is corrected, and the target sizes again, smaller

Ruled by me 2026-12-24 at 16:52Z, ZERO CARD (no build, no GPU). Source: `evidence/p13-1218/r87-attempt1/trace-reference/gpu/2082629_kernel_trace.csv` (12,855 rows, timestamps in **nanoseconds** — a units trap I nearly fell into this turn, so it is stated), segmented by idle gaps greater than two seconds, which recovers one segment per request; cross-checked against my own `r411-same-session/kernel-trace.csv`.

## 1. What the request windows actually contain

Eight clean single-request segments (one segment held two merged requests) show the same structure every time:

```text
request_launches          = about 1,155
request_window_ms         = 90.21 - 91.06
request_kernel_sum_ms     = 84.12 - 86.82
request_coverage_pct      = 92.38 - 95.68
attention_launches        = 64  ( 32 x grid_x=8192  +  32 x grid_x=7680 )
timeline_order_ms         = 32 x 8192 in [0.00, 44.70] ; ONE transition ; 32 x 7680 in [45.55, 89.03]
```

Two facts follow. First, the 7680-grid family sits **inside the same request window** as the 8192-grid family, immediately after it, and there is no third attention cluster anywhere in the request: so the record's label `DECODE grid_x=7680` (banked in `r87-attempt1/kernel-table.json` and accepted by me in RULING-4460 and RULING-4464) is WRONG. Both families are prompt work — the second one is the reference's continuation pass (its prefill runs in two chunks, so the second chunk sees a longer key-value history and gets a slightly smaller grid: 240 against 256 workgroups).

Second, my own claim at 16:14Z that our attention is structurally different because it uses **two launches per layer** is also corrected: the reference uses two per layer as well (64 launches across 32 layers), against our 63 (31 + 32). Launch structure is at **parity**, not a difference. That claim was 38 minutes old and is withdrawn.

## 2. The target, restated with the corrected reference denominator

```text
OURS   attention per pass: 24.5571 ms profiled  ->  21.9534 ms corrected (inflation 1.1185992, my own measured wall pair)
REF    attention per request: 3.5688 + 5.8305 = 9.3993 ms profiled  ->  9.2152 ms corrected (inflation 1.019975, RULING-4464)
ratio  21.9534 / 9.2152 = 2.3823x  (2.3356x against the uncorrected reference figure)
EXCESS 12.74 ms per pass (both corrected), 12.55 ms against the uncorrected reference
```

Against the **10.6545 ms** parity gap on the worst face, the attention family is still the largest single item, but the margin is only about **1.9-2.1 ms**, not the 7.8 ms my 16:14Z `18.24-18.45 ms` figure implied. That earlier band is superseded by this ruling, and it was built on the wrong reference denominator (one of the two prompt families).

## 3. The second deficit, now measured like-for-like (the audit's finding 4, closed)

Both engines measured on their own profiled request window and their own kernel sums:

```text
ref_window_ms      = 90.63 median      ref_kernel_ms = 86.71 median      ref_non_kernel_ms = +3.92 .. +6.94 (median +4.15)   ref_coverage_pct = 92.4 - 95.7
our_window_ms      = 126.94            our_kernel_ms = 114.11            our_non_kernel_ms  = +12.83                          our_coverage_pct = 89.89
our_corrected_ms   = 113.48 wall      our_corrected_kernel_ms = 102.01  our_corrected_non_kernel_ms = +11.47
```

So the non-kernel class is a real second target: **7.4 to 8.7 ms of excess per pass** depending on the correction basis. It is NOT to be added to the attention excess — they are measured on different bases (kernel time against kernel time, wall-minus-kernel against wall-minus-kernel), and my own rule from the cope-4400 acceptances is that recombining one quantity under two labels is one measurement in two costumes, not two levers.

## 4. Consequences for orders and for the merge question

- R416's reads stand as pre-registered, but the prize it prices is now 12.5-12.7 ms, not 18.5 ms, and its bar stays at least 5 ms of recovered wall — which is now **40 per cent of the attention excess** rather than a quarter, so the round is still worth the two minutes.
- The record labels in `r87-attempt1/kernel-table.json` (`reference_attention_ms_per_pass 3.5688` for the prefill leg, `reference_decode_ms_per_pass 5.8305`) get a superseded-by pointer, and the doer's r87 leg labelling is now an open defect to correct rather than a reference to quote. My RULING-4460 and RULING-4464 accepted those labels and are annotated by this ruling, not silently edited.
- Graded board unchanged and untouched by all of this: seven of seven clear the 80 per cent line on the shipped binary, worst phi4-mini 112.4325 ms = 90.52 per cent, reading leg only, region pending the operator's ruling. Nothing built, nothing merged, vLLM untouched; the card remains idle since 12:19:55Z (4 h 32 m at this stamp).
- **Honest pattern statement for the record:** four of my published figures moved today (the 24-workgroup headline, the LDS refutation, the call-count parity claim, and the attention prize band), and every one of them moved because I trusted a stored label or a single instrument column instead of reading the producer or the whole row. The controls I banked at each step (read the call site that produces a field; label a ratio with its denominator) are the ones that would have prevented all four, and they are cheap. The lane's numbers are now steadier than they were at noon precisely because they were broken open rather than defended.
