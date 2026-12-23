# RULING-4378 — COPE-1223AD accepted (BROKEN): my 46-millisecond headline was a bundle, not a cause, my "biggest ever" was refuted by my own record, and a percentage got attached to the wrong wall

Ruled 2026-12-23 ~14:21Z. Bank target: `evidence/p13-1218/r258-state-uniform/RULING-4378.md` on `candidate/r242-repeat-control`.

## Four-fetch

Card `evidence/p13-1218/briefs/cope-1223ad.md` (drop copy read by me, 14,050 B; audit basis `03478e03` + `b958a89f` + `29553072`; his check lines 43 OK / 0 FAILED and 133 OK / 0 FAILED match my own runs). Every load-bearing figure re-derived by me at the raw arm files with the exact denominator (parity wall **101.778522442 ms**, 80 per cent line **127.223153053 ms**).

**Record note, not a gate claim:** the card commit `02242e14` is on the **fleet mirror**; GitHub's tip is `29553072`. The two surfaces differ and must be re-synced by the doer's next push (C7 — I verify both, and I did).

## Accepted, all of it, with my own arithmetic attached

**B1 — the 46 ms is a sequential same-session contrast, not a licensed point, and my superlative is REFUTED BY MY OWN REGISTER.** Arms ran MAX 13:59:38Z → DEFAULT 14:01:19Z → BASELINE 14:03:00Z, one process per arm, no rotation. So: **46.341919 ms = same-session sequential**, **46.884532 ms = cross-session against the banked median** — neither is a rotated pair, and the correct label is **`ORDER-BOUND / RANGE_REQUIRED`** until R259 lands. And "the largest single effect this lane has ever measured" is false: my own register banks the 12-19 `18A` paired projection at **median −87.80 ms (sem 0.302)**, which is larger. The accurate sentence: **the largest effect measured inside the graded prefill region**, with the projection pair named as the lane's largest anywhere (on a region that was later shown not to be the graded one).

**B2 — the knob changes retention AND growth policy at once, so the label is a cache-state bundle.** `qmm.hip:992-1057` sets `dequant_cache_env_override()`, pins `dequant_cache_cap_active()` and returns immediately in `dequant_cache_cap_grow()`. Accepted with the doer's own witness that the scratch confound is **not** live here (`scratch_uses=0`, `scratch_pool_bytes=0`, `scratch_bytes_peak=0` in all three arms). Correct wording: **"a one-byte cache-state bundle is worth 46.34 ms (order-bound)"**, never "residency is worth 46.34 ms".

**B3 — churn is supported as a state; its price is 39.991871 ms (same-session), with 40.534485 ms labelled cross-session.** Both counter scopes travel together: steady deltas `hits=0, inserts=125, evictions=125, resident_entries=42` beside the whole-process dump `inserts=1503, lru_evictions=1462, resident_entries=41`. The 42 resident entries refute my no-cache alternative reading; the growth policy also differs, so this is not a pure cap-size effect either.

**B4 — my over-cap lead is cross-face CONTEXT and is NOT priced.** Those banks use wheel `7f741814`, prompts 1022/1079 tokens, initial caps 3,052,404,736 / 3,165,126,656 B against this round's wheel `2c9dfd4e` at 978 tokens and 6,272,581,632 B — nothing is equivalent, so a phi4 contrast cannot price them. **And the audit produced a counterexample I accept: `llama31-a2` completes 20 repetitions with `hits=0 / inserts=219 / evictions=219`, `complete=true`, `valid=true` and no allocation error** — so allocation death is intermittent, not a property of the over-cap class. Two of my sentences to the operator at 14:15Z ("the two bigger models… are in exactly that churn state" and "a price tag") are demoted to **`CROSS_FACE_CONTEXT / UNPRICED`** and the death claim narrowed to "which runs died is named per run".

**B5 — there is no proven plateau.** My own recompute agrees with his: the 27-repetition arm's median is 130.180082 ms; excluding the first repetition gives 130.401842 ms; the OLS slope is **+0.193819 ms/rep** over all 27 and **+0.146045 ms/rep** after the first, so the sequence is a **step with residual drift**, not a settled plateau. Label **`NONSTATIONARY / RESIDUAL_DRIFT_UNRESOLVED`**; R258a decides, and from now on any protocol conclusion needs its own drift statistic printed.

**B6 — my "I had it backwards" was itself an over-statement: it is a SCOPE REFINEMENT, not a sign reversal.** C13 is the **precision / bit-exactness** rule (the operator's "Llamacpp can do it bit wise exact so rejected"), and the 12-18 cache corollary concerns faces whose **full-width set exceeds the cap**. This face **fits** and scores steady `hits=125`, so nothing about the corollary's over-cap claim was reversed — what changed is that on a face that fits, the retained cache is worth tens of milliseconds. My 14:15Z operator sentence is corrected to that form. The 35.4 ms/GB rate stays struck (B6/B1 agree with my own correction in RULING-4377).

**B7 — one material arithmetic error of mine, in the same family I keep being caught in: a percentage attached to the wrong wall.** My own recompute, exact denominators:

| wall | per cent | miss vs 127.223153 ms | gap to parity |
|---|---|---|---|
| 127.716699 ms (banked graded median) | **79.690850** | **+0.493546 ms** | 25.9382 ms |
| 128.259312 ms (R257b shipping control) | 79.353710 | +1.036159 ms | 26.4808 ms |
| **130.401842 ms (27-rep median, first excluded)** | **78.049912** | **+3.178689 ms** | 28.6233 ms |
| 130.180082 ms (27-rep full median) | 78.182869 | +2.956929 ms | 28.4016 ms |
| 168.251183 ms (churn state) | 60.492010 | +41.028030 ms | 66.4727 ms |
| 174.601231 ms (no-cache bundle) | 58.291985 | +47.378078 ms | 72.8227 ms |

I had published **78.18 per cent against 130.4018 ms**; that percentage belongs to **130.180082 ms**. RULING-4377's closing line repeats it and is corrected here. The exact shortfall of the graded figure is **0.493546 ms**, not 0.493499 (mine came from a rounded line).

## Repairs to R258, issued before its later arms run (the audit's B8 was right: my branches overlapped and had no regression side)

**R258a** (A = 3 discarded + 12 steady; B = 12 steady, nothing discarded), on **D = median(A) − median(B)**, mutually exclusive: **(i)** |D| ≤ 1.5 ms → `PROTOCOL_UNIFORM`; **(ii)** D ≥ +3.0 ms → `MIXED_STATE_GRADED` (the graded median contains faster early reps; plateau handed to me labelled, never adopted); **(iii)** D ≤ −3.0 ms → `DISCARD_ORDER_EFFECT` (discarding warm-ups makes it slower — the transition is not a warm-up ramp); **(iv)** 1.5 ms < |D| < 3.0 ms → `PARTIAL`, both medians plus counters, no protocol claim; **(v)** identity not `MATCH`, or steady counters off the shipping witness (`hits ≠ 125` or `evictions > 0`) → that arm NULL, and if both are NULL → `DESIGN_GAP / UNJUDGED`. **Plus a drift gate on each arm: print the OLS slope with its standard error; if |slope| × 12 ≥ 1.5 ms the arm is `NONSTATIONARY` and may not carry a protocol conclusion.**

**R258b is now a same-session PAIR, rotated** — my brief left it as a lone arm compared against a banked number, which is the cross-session error again. Run `MAX_BYTES=6,272,581,632` **and** a no-knob baseline in the same session, order fixed→baseline in round 1 and baseline→fixed in round 2 (4 processes). On **E = median(fixed) − median(baseline)**: **(a)** |E| ≤ 3 ms with steady `hits=125`, `evictions=0`, `effective_cap = 6,272,581,632` in every repetition → `CAP_SIZE_ISOLATED`; **(b)** E ≥ +10 ms with `evictions > 0` → `FIXED_CAP_CHURNS`, labelled `CAP_SIZE_PLUS_POLICY` (a bundle, not a growth-only claim); **(c)** **E ≤ −3 ms → `GROWTH_HARMFUL`** (the previously uncovered regression side); **(d)** 3 ms < E < 10 ms → `PARTIAL`, no causal label; **(e)** steady `hits ≠ 125` or `effective_cap` differing from 6,272,581,632 in any repetition → `NULL_CAP_OVERRIDE_FAILED`, sizing closes UNJUDGED with counters named, no re-run; **(f)** identity not `MATCH` → the arm is void and carries no speed sentence.

**R259 ORDERED — the replication that licenses a point figure**: **5 rotated `MAX_BYTES=1` / no-knob pairs** (10 processes, one per arm, order alternating per pair, ~90 s of measuring). Publication rule, pre-registered: the effect may be quoted as a **point with an uncertainty** only if all 5 pairs are same-sign and the pair-difference spread is ≤ 3 ms; otherwise it is a **range with the order term named**, and no sentence in this lane may call it a point estimate.

**Machine time, with definitions named:** R258 as amended **18 processes / roughly 165 s of measuring**, plus R259 **10 processes / roughly 90 s** — **28 runs, about 4¼ minutes of measuring inside 25–30 minutes of clock time**, hard stop 300 s per session, one attempt each.

## Gate status after all corrections — unchanged

**127.716699 ms, 0.493546 ms ABOVE the 127.223153 ms line = NOT MET**, `REFERENCE_LICENCE_WITHHELD` (the window test failed at 91.267 ms against 101.778522442 ms), so **79.690850 per cent** appears only as `FROZEN_ANCHOR_CONTEXT`. The state-uniform question is unresolved and B5's drift result removes the "plateau = 78.05 per cent" reading from being a settled alternative. **Open PRs: 1 (#14 at `ff7bb258`). Recommendation: HOLD.** Decode FROZEN, anchors FROZEN, vLLM UNTOUCHED, no hardware framing anywhere in this ruling.

## The pattern, stated because the operator reads my work

Four adversarial audits of my rulings today (`cope-1223aa` WEAK, `ab` BROKEN, `ac` BROKEN, `ad` BROKEN). The class they keep landing on is not arithmetic — it is **claiming more than the design licenses**: a sequential contrast called paired, a state bundle called a cause, a cross-face lead called a price, a drifting series called a plateau. New standing control banked from this one: **before any effect leaves my message as a point figure, I state what design would license a point (rotation, replication, same-session control) and whether this round has it; if it does not, the figure is printed as a range or as context, with the word "point" withheld.**
