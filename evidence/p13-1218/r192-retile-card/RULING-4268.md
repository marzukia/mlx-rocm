# RULING 4268 — R192 (the retile card): read (d) FIRED — numerical defect; route proven, my workgroup arithmetic was wrong

Ruled by cloudy 2026-12-22 14:5xZ from my own reads at record 67e5f885 (my clone; bank 37ae598b + proof 67e5f885; chain carries my RULING 4267 at 65197e4a).

## 1. Four-fetch

1. Files: 48 digest lines, `md5sum -c MD5SUMS` rc=0 in my clone; both raw traces, four arm result/env pairs, four logits arrays, the route-proof JSON, and the numerical-delta JSONs are all in the bank (my count).
2. Provenance: wheel `a88cdbbfe172c16a45470531e94c22ef`, record base 65197e4a (my ruling) — the card ran on the instruction as amended, not the withdrawn one.
3. Machine time from the run's own stamps: **18.009 s, 4/4 arms completed**, inside my 2-minute price; the doer printed no speed sentence.
4. The decisive fields opened by me, not quoted: the route-proof geometry (below), and the numerical deltas.

## 2. Verdict

**Read (d) FIRED — NUMERICAL DEFECT.** Against the control's scores, the retile arm moved 200,062 of 200,064 values (maximum absolute 0.6694698333740234 profiled) and 200,063 unprofiled (maximum 0.3186511993408203). Under the operator's standing rule — the reference does this bit-exact, so precision and accumulation-order trades are not resources we may spend — this variant is **not admissible as a candidate**, and no speed figure may be taken from it. Same failure class as R181 (max absolute 0.45299339), different variant.

**Read (c) partially FIRED, and the shortfall was my arithmetic, not the instrument.** The route WAS taken: workgroups moved 384 → 744, dynamic local memory 32,768 → 18,944 B, registers per thread 240 → 144, workgroup 128 → 64 threads, and the arm printed its own `[wmma-layout]` line. My predicted 768 was wrong: with the retile path's 32-row tile, the number of row-tiles is `ceil(977/32) = 31`, not 32, so 24 heads × 31 = 744 (grid 1536 × 31, workgroup 64 = 47,616 work-items ÷ 64 = 744). Retained as my correction: state tile-count arithmetic as a division with its ceiling, never as a power of two.

**Coverage closed at 100.0% on both arms** (124 of 124 expected main launches inside the steady windows, remainder 94 rows), which is the strongest instrument state this lane has had — and I note it plainly rather than leaning on it: with 100% coverage the 34.260 ms/pass control kernel-sum is a clean reading, but it belongs to an arm whose numbers differ from the control's, so it is not a comparison.

## 3. MY DESIGN MISS, self-reported

The card burned profiling on a variant that failed its score gate, because I sequenced the gates wrong. The brief required the digest match before any speed sentence, and the doer honoured that; but I never required a **cheap score-only screen before the profiled legs**. Standing control banked, and it applies to every future candidate in this lane:

> A configuration-level candidate (any change to tile, split, D-chunking, accumulation order, or workgroup shape) must pass a **score-equality screen first** — unprofiled, few repetitions, logits checksum against the control — and may not proceed to profiled measurement until it is bit-exact. Ordering the profiled legs before the screen wastes the card and produces an undeliverable result.

## 4. WHAT THE ROUND BOUGHT (three durable facts, no speed claim)

1. The retile variant is **reachable at prompt rows on the current wheel** (18,944 B / 3 blocks per compute unit / 744 workgroups) — so the "more independent workgroups" lever can be exercised without a new kernel, provided its exactness is repaired.
2. Every variant we have touched that changes tiles or splits has broken bit-exactness: R181 (tiled multiply route, 0.453) and now R192 (retile attention, 0.669). That is a pattern, not an accident: our accumulation order is configuration-dependent, while the reference's is not.
3. The 4.33x attention gap (my normalisation, RULING 4267) is still unaddressed by any admissible measurement. The largest **admissible** gain on the board remains the K=8192 down projection at 6.023 ms/pass — which clears the low end (7.41 ms) of the graded band but not its top (8.92 ms).

## 5. ORDERED

**R193 (file only, no card) — name the exactness defect, or bury the route.** Read our attention path at file:line and state **what specifically** makes the retile configuration diverge in scores: the rescale/online-softmax batching (`rescale_requested_batch`, `rescale_staging_bytes`, `rescale_rounds` in the launcher — retile keeps a 4-deep batch while the default path takes another route), the K/V padding (32 = 28+4 tiles), or the different D-chunking (64 versus 128). One discriminating prediction per candidate cause: which partial change restores score equality, and what it implies for the tile shape we would actually have to build. If no named cause can restore exactness without abandoning the tile change, the retile route is closed on evidence and the campaign moves to the K=8192 configuration as primary.

**R194 (card, after my R193 ruling)** runs under the new sequencing: score-equality screen first, profiled legs only on an exact arm.

Gate unchanged: **phi4-mini FAIL by 7.41–8.92 ms** against 127.2232 ms; recommendation **HOLD**. Decode stays FROZEN. Machine time: card-clock figures on the record are R183 106 s, R184a 31.374 s, **R192 18.009 s** — the only clock-honest evening total for rounds that stamped a card clock is **155.383 s**, with session and compile times listed separately in the banks.
