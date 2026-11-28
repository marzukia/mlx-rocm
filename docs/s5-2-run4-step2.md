# S5-2 run 4 — step 2: attribution of the +1371.3 ms stock-env depth growth, and the stock-vs-shadow per-step host cost at M64

The per-step host counter session (step 1) measures the host timeline on a fixed 7-entry
API surface. All percentages below are of the stock M64 step wall (2695.7 ms p50); the
10% threshold is 269.6 ms. The in-session walls reproduce the record: L1 2695.7 vs recorded 2713.3 (M64 stock), L2 4080.9 vs recorded 4084.6 (M128 stock, p50-all) — the recorded +1371.3 ms growth reproduces in-session as +1385.2 ms (0.9% above the recorded delta).

## Gate (a): the depth delta (L1 M64 → L2 M128, stock, p50 basis)

| class (ms/step, p50) | L1 M64 | L2 M128 (all-128) | Δ | L2 steady ≥100 (n=28) Δ |
|---|---|---|---|---|
| wall | 2695.7 | 4080.9 | **+1385.2** | +3974.3 (vs 6670.0) |
| H2D/flush class | 0.0 | 0.0 | **+0.0** | +0.0 |
| sync class | 993.2 | 746.0 | **−247.2** | −459.8 (vs 533.4) |
| inter-step gap | 3.3 | 6.3 | +3.1 | +8.6 |
| remainder (wall − measured host) | 1702.5 | 3334.9 | **+1632.4** | +4434.1 |

**The recorded +1371.3 ms step-wall growth is not carried by any named host chunk on the
measured surface.** The H2D/flush class is zero at both depths (zero host-staging
`hipMemcpy` / `hipMemcpyAsync` H2D or chunked-async D2D calls inside any step window,
in L1 and L2 alike); the sync class *decreases* with depth (−247.2 ms p50-all; the
per-step sync median falls 993.2 → 746.0 as the step wall grows 51.4%); the gap is
+3.1 ms. The growth is carried by the remainder class (1702.5 → 3334.9 ms, +1632.4 ms):
the GPU execution time and the launch/host time that does not pass the 7 interposed
entry points. This answers run 3's residue question directly: the stock-env depth growth
is **not** a shadow/delivery flush or an H2D-copy cost scaling with the growing state —
neither of those is present in the measured per-step surface at either depth (the 2 GiB
chunked-async flush pattern from the sanity run appears only in the buffer-resize class, not in the decode step windows).

The secondary copy classes are small and flat with depth (ms/step p50): the per-op
`hipHostMalloc` 11.7 → 11.8, the blocking D2D 9.6 → 9.6, the blocking D2H 7.5 → 7.8 —
each <0.5% of the stock wall.

## Gate (b): the stock-vs-shadow per-step host cost at M64 (L1 vs L3)

| class (ms/step, p50) | L1 stock | L3 shadow | Δ (stock − shadow) |
|---|---|---|---|
| wall | 2695.7 | 1579.1 | +1116.6 (41.4% of the stock wall) |
| sync class (1 043 in-step device syncs/step) | 993.2 | 17.1 | **+976.0 (36.2%)** |
| H2D/flush class | 0.0 | 0.0 | +0.0 |
| other copy (host-malloc 11.7 / 7.7; blocking D2D 9.6 / 8.4; blocking D2H 7.5 / 6.6) | 28.8 | 22.7 | +6.1 |
| inter-step gap | 3.3 | 0.3 | +3.0 |

**The named host chunk is the per-step sync class: 976.0 ms p50/step = 36.2% of the
stock wall, well above the 10% threshold (269.6 ms).** The mechanism is a wait-time
difference, not a call-count difference: the in-step `hipDeviceSynchronize` count is
identical in both arms (66 786 per 64 steps in-step; 84 784 whole-leg in both), but the
per-call wait is 952 µs in stock (993.2 ms / 1 043) vs 16.4 µs in shadow
(17.1 ms / 1 043) — a 58× ratio. `RELEASE_SHADOW` does not remove the sync call; it
makes the same 1 043 per-step syncs return in microseconds. The per-step flush on this
C1 wheel does not surface as an H2D copy in the decode windows (zero in all three
legs); the per-op staging work is carried inside the device-sync wait (the
managed-mapping completion), so the sync class is the measured face of the
shadow-state-dependent per-op wait. 87.4% of the stock-vs-shadow wall gap
(976.0 / 1116.6) is this one class.

Clock context (step 1): the decode sclk floors are 181 MHz (L1) / 96 MHz (L2) / 219 MHz
(L3) — the remainder class includes GPU execution at sub-200 MHz. The stock-vs-shadow
wall gap decomposes cleanly in-session: the non-sync (GPU/launch) share is
near-identical across the arms (1702.5 ms in stock vs 1562.0 ms in shadow, +8.9%),
and the wall gap is the 976.0 ms sync class plus a 140.5 ms non-sync share
(976.0 + 140.5 = 1116.6, the full wall gap) — the two arms run the same GPU work, and
the stock arm adds the 976 ms per-op sync-wait class on top.

## Gate computation (the 10%-of-M64-step-wall filter)

- **Gate (a)** — attribute the +1371.3 ms depth growth to a named host chunk: **no
  named host chunk qualifies** (H2D/flush 0.0 at both depths; sync class negative; gap
  +3.1 ms). The growth sits in the remainder (GPU/launch/unmeasured) class, +1632.4 ms.
- **Gate (b)** — the stock-vs-shadow named chunk at M64: the sync class, 976.0 ms =
  36.2% ≥ 10% (269.6 ms). **The named chunk qualifies → fix-ticket class** (not the
  config class / the OP-STANCE default-flip path).
