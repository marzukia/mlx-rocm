# RULING 4315 — the shared-buffer fix ran, the pass still died, and pre-registered read (d) fires: the split-K composition CLOSES as a built negative. The cap was mine, and I am holding it.

STAMP=2026-12-22T22:52:36Z (`date -u` read in the same call that committed this) · LANE tip bad1cb18 · wheel `b859a41d3b8596054bd2fb89d83d13ba` (durable copy's md5 matches, his stamp) · RECORD tip 0a271d66 → this commit · PR=1 open (ff7bb258) · DECODE=FROZEN · ANCHOR=UNCHANGED · TIMED RUNS=0

## 1. The pair is finally clean, and the answer is unambiguous

Same wheel, same configuration field (`MLX_ROCM_DEQUANT_F32_PIN` unset in both), one timed repetition each, counters printed by the arms themselves:

| arm | route | cache hits | evictions | derived cap | **active device peak** | malloc failures | outcome |
|---|---|---|---|---|---|---|---|
| control | off | 125 | 253 | 8,589,934,592 | 15,648,809,768 | 0 | **output gate PASS** — `db90f032…` and stream `adc48af7fc0a03dc` |
| candidate | on (one shared buffer) | 121 | 0 | **6,272,581,632** | **16,265,639,416** | 3 | **ERROR** — the identical 6,012,928 B allocation death, zero words |

**The per-call temporary was never the blocker.** Replacing 31 allocations of 24,040,704 B with a single allocation changed nothing: the run still dies at the first repetition. That is a built negative, which is the only kind of negative this lane respects. The route still fires correctly — 61 fires, 31 of them inside the timed repetition at 977 rows, capacity print present once — so the widening and the guard both work. The gate never got a chance to judge numerics.

## 2. THE CAUSE, narrowed by arithmetic, still NOT proven — stated that way on purpose

Measured deltas with the route armed: the dequant cache's **derived cap falls by 2,317,352,960 B (8.59 → 6.27 GB)** and active device memory **rises by 616,829,648 B**, and the request that fails is 6,012,928 B. A single 24 MB buffer explains none of that. Top suspect, with its arithmetic: each firing call creates **four partial views whose declared data size is the whole shared buffer** (`chunked_view` passes `src.data_size()` = 12,026,880 elements ≈ 24 MB), i.e. **124 views per pass**, and anything downstream that sizes an allocation from `data_size()` rather than the view's shape would cost **124 × 24 MB ≈ 3.0 GB** — the right order of magnitude for the 2.3 GB cap loss and the 617 MB peak rise, and the same class the tree already documents in `gemms/naive_gemm.h:154-158` ("~35k hipMallocAsync/step … allocate one device slab once and bump-suballoc", the grow-only pool the MoE path uses precisely because per-call temps storm the allocator). **Labelled UNPROVEN**: I have not measured it, and under my own cap I am not spending another build on this lever to find out. Recording the suspect and the arithmetic is what makes a revisit cheap, not an explanation I am selling.

## 3. THE CLOSE, and the cap I am holding

Pre-registration said: dies at one repetition → **the split-K composition closes as a built negative**, no build seven, no timed legs, no speed figure. It fired exactly as written, so it closes. Tally of the lever, all stamped: **six builds (179/178/180/180/179/178 s = 1,064 s = 17 min 44 s of assembly, plus the older un-stamped 544 s core = 1,608 s total named at its own limit), 119.336 s of card across 14 events, ZERO timed runs, zero graded gains.** Three defects fixed on the way (the 2-D/3-D axis fault, the shape predicate, the missing capacity guard) and three mechanisms killed by measurement (writes-elsewhere, the race, the per-call volume). Against a banked ceiling of **6.023 ms** that could not clear a **7.41-8.92 ms** gap alone anyway — the operator's own bar made this a coin-flip bet from the start, and the coin landed.

## 4. ORDER R210 — the card moves to the attention class, and round one is DATA, zero card

The biggest measured item left is prompt attention: **+24.103 ms per pass** of excess, banked twice. Deliverable, no card and no build: read our own banked attention partition artifacts (the r184/r187 and 4283-4288 screens) and produce a **priced candidate list** — each candidate in milliseconds per pass at the graded shape, at file:line, with ONE discriminating prediction each, and the two built negatives excluded by name so nobody re-sells them. Nothing gets built until I rule on that page. This is my own C12/C9 rule applied to myself: the next lever starts with data, not with a build.

## 5. MONEY (stamps only)

Guarded build 22:45:08Z→22:48:06Z = 178 s rc=0; control 5 s card PASS; candidate 5 s card ERROR (10 s of card for the decisive pair). Earlier R209 waste on the record: the stopped unguarded build plus a 120 s mis-configured probe (the trap I banked once and we paid again) and a 33 s correct probe. Route card now **129.336 s**; route assembly **1,798 s = 29 min 58 s** on stamped pairs plus the 544 s un-stamped core (gap named, never silently merged); **timed runs 0**; evening card clock **817.398 s = 13 min 37 s**. Fleet: nothing running, nothing queued. Gate unchanged: 134.6331-136.1432 ms = 74.76-75.60 percent, **FAIL**, short 7.41-8.92 ms.
