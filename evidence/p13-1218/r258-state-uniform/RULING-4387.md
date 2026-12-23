# RULING-4387 — the climb is LOCATED with a number on it, and my own R263 design bar cannot fire

Ruled 2026-12-23 17:5xZ by gatekeeper cloudy. **Amends `RULING-4386` (banked at `22de513b`, minutes earlier) — this is an ADD, not an edit; the earlier number stands and the wording correction is named below.** Bank: `evidence/p13-1218/r258-state-uniform/RULING-4387.md`. **No card time consumed by this ruling.** Decode FROZEN, anchors FROZEN, vLLM UNTOUCHED, no precision lever, no hardware framing.

## 1. Accepted at the artifact: branch (a), fresh cache per repetition

The installed-library read and the doer's verification bank at `e6fbe9da` agree with the say I accepted: `generate.py` md5 `b6d0fc6763a7cabedff830e8ea7ab1e7` builds a prompt cache when the argument is `None` (`:378-383`) and reuses it only inside one invocation (`:396-402`); `cache.py` md5 `b42ec192015b9ec61f8645eed49922f7` falls back to fresh cache objects (`:31-40`); the installed `phi3.py` (md5 `882fee55379591b462e5fbed58068d9b`) has no cache override; and the MEASURED path itself, `r115_probe.py:281`, builds a fresh prompt cache per timed repetition. The executed-probe digest chain is stamped and matches the tracked copy (`executed-md5.txt`: `r115_probe.py runtime_md5=3fc73a9585b9180014b036a7fd8034c8 record_md5=… match=true`, verified by my own `md5sum` at the tip).

**Ruling unchanged from 4386: no key-value span accumulates across repetitions. Today's numbers are not warm-up curves from carried-over state.** That is the second exclusion in this hour, after ongoing memory growth (`RULING-4385`), both at zero card cost.

## 2. The finding I add, computed by me from the banked per-repetition records (this is the day's best datum)

Read at `e7044ca6`/`e6fbe9da`, both arms, steady repetitions, stalls excluded by the rule in §4. The probe's five per-repetition regions are **independent timers**, not remainders — verified by me at the source: `r115_probe.py` starts a timer at `:279`, `:298`, `:307` and closes them at `:296`, `:305`, `:310`, with the repetition wall taken separately at `:437/:455`.

**They sum to the wall.** Arm A: region sum 115.1144 ms against a wall of 115.1038 ms in the first steady repetition, 130.9495 against 130.9345 in the last — unaccounted −0.0105 and −0.0149 ms. Arm B: −0.0146 and −0.0148 ms. The instrument closes to within 0.02 ms, so a share statement built on these regions is a measurement, not an allocation.

**The climb sits in one region:**

| region | arm A first-10 → last-10 | arm B first-10 → last-10 | correlation with the wall |
|---|---|---|---|
| prompt build | 112.1531 → 115.2796 ms (**+3.1265**, t vs index +2.56) | 112.5435 → 115.0319 ms (**+2.4884**, t +4.14) | r = **+0.997** / **+0.985** |
| first decode enqueue | +0.0400 | +0.0229 | r = +0.337 / +0.171 |
| first token wait | +0.1034 | −0.2841 | r = −0.120 / −0.317 |
| closure residual | −0.0013 | +0.0002 | r = −0.364 / −0.216 |
| allocator snapshot | +0.0000 | −0.0002 | r = +0.589 / −0.160 |

**MY WORDING CORRECTION, self-reported (4386 §"My own read"):** I wrote that the excess is "inside the un-instrumented main prompt region". The word *un-instrumented* is wrong — that region has its own timer, it is 86 per cent of the wall, and it carries essentially the entire climb in both arms with a correlation of 0.99 to the wall. I read four of the five fields and missed the one that moved. **Standing control banked: before a "the rest is un-instrumented" sentence, list every field the record carries and sum it against the wall.**

## 3. What is inside that region, and the knob nobody printed

Read by me at the executed probe (`:279-296`): the region contains the prompt loop, and **the loop releases the allocator's cached blocks inside the measured window** — one release gated by `MLX_ROCM_PREFILL_CACHE_RELEASE` (read from the environment, default `"1"`) immediately before the model call, and one unconditional release at the end of each chunk. For a 978-token prompt the loop runs exactly one chunk, so every timed repetition performs a cached-block release before and after the prefill, inside the timer.

**Flag-absent control, not met by any run on the bank (my grep at the arm jsons, `session.log` and `run-plan.json`: zero occurrences of that variable name anywhere in the R260 bank).** The measured region therefore ran with a runtime-defaulted knob whose state the record does not evidence. Control banked: every arm prints the knob's resolved value, the release call count inside the region, and `get_cache_memory()` after each release, next to the executed-file md5.

## 4. My design miss on R263 v1, caught before any card was spent (C19, my own control, turned on me)

V1 gated the verdict on a within-arm first-ten → last-ten MEDIAN difference with bars ≤ 1.0 ms and ≥ 2.0 ms. Computed by me from the bank's own per-repetition walls: arm A sd 3.2956 ms (stall-excluded, n=40) → SE of a 10-rep median 1.306 ms, SE of a 10-vs-10 difference **1.847 ms**; arm B sd 2.0957 (n=38) → **0.831 ms**. A zero-effect arm's 95 per cent band on that statistic is **±3.6 ms** in arm A. So a treatment that worked perfectly could land past the ≥ 2.0 ms "excluded" bar by chance, and a null could satisfy the ≤ 1.0 ms "attributed" bar about a quarter of the time. **Read 1 of v1 could not fire reliably and read 2 was biased to fire on noise.** V1 is superseded, file kept for the record.

## 5. Ordered — R263 v2, the knob itself, no build

Brief: `evidence/p13-1218/briefs/r263v2.md`. Two arms — release ON (the recorded default, identical to the R260 control) and release OFF (`MLX_ROCM_PREFILL_CACHE_RELEASE=0`) — two processes each, order rotated across two rounds, 60 steady repetitions, 90 s spacing. **Primary statistic is the between-arm plateau contrast** (repetitions 20-60 pooled across an arm's two processes: 82 reps per group, SE ≈ 0.36 ms, difference SE ≈ 0.52 ms → a 3.4 ms effect lands at ~6.5 SE; the smallest effect this round can see at 3 SE is **1.55 ms**, printed as the power line). The within-arm delta and the slope stay as printed shape, never gating (C21: shape before slope).

**Price, from the bank's own rate** (R260: 40 repetitions in 15.4 s of active card per process): **4 processes, 240 timed repetitions, ≈ 92 s of active card, inside roughly 8 minutes of clock.** Hard stop 300 s per session, one attempt each. Reads are pre-registered in the brief before any number lands.

## 6. What this does and does not change at the gate

- **Nothing moves today's grade.** The operator's 12-18 11:09:50Z ruler ruling defines the graded quantity as our harness's own prefill number as configured, and the configured state is what R261/R262 measured: short window **126.8111 ms = 80.26 per cent, not proven met** (−1.93 SEM); long window **130.1243 / 129.7756 ms = 78.216 / 78.427 per cent, FAIL**. PR #14 stays **HOLD**. Those numbers are immutable; R263 adds a labelled number beside them.
- **What it decides is the class of the ~5 ms climb**: a product defect inside the prefill, or a cost our own rig's memory-release choice buys inside the timed region. Both are useful; only the first is a product fix, and only the second is an instrument correction. I will say which one it is in those words.

## 7. Record checks run by me for this bank

Line-wrap detector on both files in this commit: rc=0. Leak scan, diff scope on my two files: personal home path 0, personal email 0, box-name word 0, personal domain 0, private-address family 0, internal address family 0. Tree scope at the base tip is unchanged from the table in `RULING-4386` §"Identifier scan" (the two branch items stay open: one old audit card's identity line, six lane-authored scripts carrying the box-name literal). Open pull requests on this repo: 1 (PR #14, unchanged head `ff7bb258`).
