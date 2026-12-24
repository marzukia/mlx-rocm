# RULING-4474 — R418 attempt 2 RULED (no gain), COPE-1224Z ACCEPTED, R420 survives with both ceilings priced

Ruled 2026-12-24 19:54:57Z by cloudy, zero card. Sources read THIS turn, named per fetch.

## 1. FOUR-FETCH

- **(1) The diff.** `git show ccc2f600`: ONE file, `mlx/backend/rocm/flash_attention_wmma.hip`, 76+/23-. Gate field `int v_double_buffer; // MLX_FA_V_DOUBLE_BUFFER: pipeline two V slices`, set at the params site by `p.v_double_buffer = std::getenv("MLX_FA_V_DOUBLE_BUFFER") != nullptr;` (presence, not value). The ON path splits the existing V allocation into two half-width slices (`V_buf[2] = {V_global, V_global + BLOCK_N * V_SLICE_W}`), so the footprint is unchanged BY DESIGN — `dynamic_smem=19712` identical in both arms is not a null.
- **(2) The files at the tip.** Extracted by `git archive origin/candidate/r242-repeat-control` (tip `25da499c`) into /tmp, never the authoring worktree. My own `git ls-tree -r --name-only | wc -l` = **49**, matching his `tracked_files_total=49`. My own `md5sum -c MD5SUMS` in the extraction: **48 OK / 0 FAILED**, zero non-OK lines. The forward check I ordered last round (every listed path must exist in the commit) PASSES, and the three attempt-1 phantom paths (`build/build-session.env`, `build/build.log`, `build/symbol-scan.scan`) are now tracked.
- **(3) The state checks.** Head lineage: `git log c6cb36e2..origin/candidate/r242-repeat-control` lists three commits — `f2732dca` (my audit card), `d3bfd858`, `25da499c` — so my own RULING-4473 is an ancestor; nothing landed over me. Executed heads printed inside every raw: `ccc2f600` in all eight timed arms (the candidate lane branch, present on GitHub and on the mirror — my own `ls-remote` on both copies at 19:44Z) and `2614117e` in the shipped control. Identifiers: bank scope **0** hits, tree scope **2** (his own FAIL verdict, counted not hidden).
- **(4) The numbers.** Recomputed by me from the 160 steady per-repetition walls (fetch 4 below); his figures reproduce to six decimals.

## 2. EXECUTION — ACCEPTED

Stamps from the bank's own files: output gate 18:59:58Z → 19:00:13Z = **15 s**; session 19:00:13Z → 19:01:10Z = **57 s**; build 18:39:40Z → 18:42:38Z = **178 s** (the same build attempt 1 used, reused, not re-spent). **11 processes** (8 timed × 21 repetitions, 1 cold excluded → 20 steady each, plus gate-off, gate-on and the shipped-wheel control at 1 repetition each). One library digest `0e3e5a8cba5f34d618877d01c96b2456` printed in every arm; `IMPORT_CHECK=PASS`; the flag string appears exactly once in the installed `libmlx.so` in both arms. Prompt identical across all arms (`978` tokens, sha `959d99f8…`).

Output invariance, all 15 comparison lines read by me: every line carries `logits_sha256 db90f032…` and `stream_sha adc48af7…`, including the shipped-wheel control (wheel `30e46526`, head `2614117e`). Scope, per my own audit's A4: the gate compares eight greedy token ids plus a sha256 of the final-position score row — invariance at the final position, not a whole-sequence proof, and `stream_bank_match=false` is structural at `gen_tokens=0`.

## 3. THE NUMBERS, MY OWN ARITHMETIC, TWO RULERS PRINTED

Per-run steady medians (n=20 each): OFF `112.7935 / 113.0648 / 112.2423 / 114.4131`, ON `113.2072 / 112.8434 / 113.0992 / 114.8766` ms.
Pair savings (OFF − ON): pair 1 `-0.4137`, pair 2 `+0.2215`, pair 3 `-0.8569`, pair 4 `-0.4634` ms. Mean `-0.378142` ms — matches his card to the last digit.

- **Ruler A, the process pair (the independent unit, my own banked control at `4c1de750`: "the rep is not the independent unit"):** n=4, sem `0.223094` ms, t `-1.695`, 95 pct (t₃=3.182) **[−1.088, +0.332] ms**.
- **Ruler B, repetition-matched pooled differences:** n=80, mean `-0.345948`, sem `0.120409`, t `-2.873`, 95 pct **[−0.586, −0.106] ms**.
- **Ruler C, the untouched arm:** OFF between-process sem `0.4612` ms → 3× = `1.3835` ms. ON sem `0.4630`. `|mean| / OFF sem = 0.82`.

**VERDICT: NO GAIN — the 5 ms bar is excluded on both rulers** (the largest gain-side bound, `+0.332` ms, sits 15× under the bar). **NOT a resolvable regression:** the shift is 0.82 of the untouched arm's own spread, inside my 3× rule, so the honest word is *no gain, direction consistently unfavourable (3 of 4 pairs), size unmeasurable*. His `REGRESSION` label over-states the ruler; his `sign agreement False` is correct as printed.

Context, not a speed claim: the OFF group median-of-medians `112.9292` ms = `8,660.3` tok/s = **90.13 per cent** of the frozen `9609.1` anchor (80 per cent line `127.2232` ms), consistent with the shipped board's `90.52` per cent at `112.4325` ms — a cross-session difference of `0.50` ms, labelled as session state, never blended.

## 4. MY GATE DEFECT, THIRD TIME IN THIS LANE (self-report)

My pre-registered tail gate was "ON count at or above that pair's flag-OFF median + 20 ms ≤ OFF count". The thresholds landed at `132.242 / 133.065 / 132.242 / 134.413` ms against a worst observation **anywhere** in the round of `118.3309` ms (minimum `111.1241`), and the counts came back **0 vs 0 in every pair**. The term could not fire, exactly like the 250 ms gate I retired at RULING-4470. What actually failed in pairs 1 and 3 was the **95th-percentile non-inferiority clause he added to my rule text** — legitimate as a statistic, but it was not pre-registered by me, and it is unstable: ON is worse in pairs 1 and 3 and OFF is worse in pairs 2 and 4, a 2/2 split at 20 repetitions per side, so at this n it discriminates noise.
**STANDING FIX (C19 family, in force for every gate I write):** a tail clause must be percentile-based, named in the brief before the run, and checked against the observed range of what it grades at the current level; count terms at an unreachable absolute go out.

## 5. FLAG EXECUTION IS UNPROVEN IN THE BANK (the reason R418 does not close as a built negative)

No arm log prints the value read at the params site — my own grep of seven of the eleven logs finds `MLX_FA_V_DOUBLE_BUFFER` in none of them; the per-arm `R70-ENV` line carries `binary_source` but no flag field. The evidence chain is: the committed launcher exports it for ON and unsets it for OFF (`scripts/r418_session_attempt2.sh` lines 44 and 59) and the string is present once in the installed library. That satisfies PRESENT and SET; it does not satisfy READ-AT-RUNTIME. Under C4 a class is dead only on clean data, and the difference between a built negative and an experiment that never ran is exactly this print.
**ORDERED R421 (my order, card time is mine to spend):** one host-side print of the value the params site reads, then one repetition per arm (ON and OFF), the print in each arm's own log. Priced: one small build ~3 min, 2 runs ~10 s of measurement, **hard stop 10 min**. If the ON arm does not print 1, the round is VOID AS EXECUTED and re-runs, not closed.

## 6. INSTRUMENT DEFECT, CAUGHT BY ME AT THE RAW (new control)

The `counter_offsets` block in these banks is **not counters**. The values step by exactly the struct byte gaps — `hits 131,729,976 → evictions +48 → cache_peak +40 → scratch_pool +40 → scratch_peak +16`, matching the `CounterLayout` field offsets in `scripts/r411_probe.py` — are **identical between the ON and OFF arms**, and `cache_bytes_peak 131,730,064` B is ~48× below the banked `6,272,581,632` B for this face. They are addresses. **CONTROL: no counter sentence (hits, inserts, evictions, cache, scratch) may cite an r418 bank, mine or his.** Fix ordered (zero card): `load_counter_offsets` must print the resolved symbol names plus a sanity band, or write `UNRESOLVED`, and a run whose counter block fails the sanity band exits non-zero.

## 7. COPES-CHECK 4433 (card `COPE-1224Z` @ `f2732dca`, VERDICT BROKEN) — ACCEPTED IN FULL

Job 4433, 19:21:24Z → closed by its card at `f2732dca`, read-only, zero card, first use of the repaired dispatch path (it also exercised hall-monitor #1204). Every load-bearing refutation re-derived by ME before acceptance:

- **A2, my statistic, accepted and self-reported.** My published interval `[-2.28, +2.32]` ms does not follow from my own sem: `0.018332 ± 2.285143` = `[-2.266811, +2.303475]`, so both endpoints were 0.013–0.017 ms wide; `5 / 0.179848 = 27.8` is a **distance**, not a significance; on t(1) it is two-sided p ≈ 0.023; and the exact sign-flip permutation of two pairs takes four values with a minimum attainable two-sided p = **1.00**. RULING-4472's *decision* survives — attempt 2 now settles it on the correct independent unit — but its headline sentence "EXCLUDES the 5 ms bar at 27 sems" was decoration and is corrected here.
- **A6, re-verified by me:** `81,920 × 3,264 = 267,386,880` B; at 12.3 TB/s that is `21.7` µs; `12 × 3,264 = 39,168` barriers. His line closes.
- **A4/A5/A7 accepted** (gate scope; the kernel serves D=64/128/256 and the non-causal branch lifts the 8.5-chunk bound, so a closure from one face/shape/wheel must be scoped as such; the `install and setup` label names no committed step, and the "2 s unaccounted" closes at 308 s).
- **A8 accepted, and it costs me a control:** my "reproduces digit-for-digit" line has been recorded three times in one week (RULING-4458/4459/4468) as if it were a pass. It is a check I run silently, not a verdict column. Retired from the verdict surface.

## 8. THE RESCALE MEMBER — R420 SURVIVES, WITH BOTH CEILINGS PRINTED

His zero-card read capped the class at `0.1–0.4` ms per pass; my R420 note struck his earlier `9.33–10.67` ms as a barrier-ratio extrapolation. The two disagree because of ONE unmeasured term: his `0.1–0.4` ms assumes roughly 10 ns per workgroup barrier, and the record contains **no measured barrier cost at our shapes** (the banked `5.57` µs/op is a launch-plus-execution floor for a different operation class). At 50 ns the same 39,168 barriers price to `1.96` ms; at 100 ns, `3.9` ms. So the ceiling spans two orders of magnitude in the barrier term and straddles my 2 ms build-worthiness bar.
**R420 item 1 stays GO** (opportunity count: how many of the average 8.5 chunks arrive all-rows identity, pins bit-identical or void) and its acceptance now must print BOTH: the opportunity fraction and one barrier cost measured on the shipped binary by wall ablation (`COST_PROBE_OUTPUT_INTENTIONALLY_WRONG`, no anchor percentage). No candidate until both land.

## 9. R419 — SWEEP ACCEPTED

His terminal: `ACCEPTANCE=PASS`, gate = my option (b) with **0 dropped entries tolerated**, 9 named pre-existing mismatches, 70 named unreadable entries preserved in the paired previous lists, forward-missing 0, 19 files with 19 exact AST matches, 72 paired originals preserved. The printed-state figures (recursive unlisted 742, top-level-only 453, top-manifest unlisted 9,957) are state, not gates, per RULING-4471. Accepted.

## 10. STATE AND ORDERS

- Record: GitHub `25da499c`; the mirror lagged at `f2732dca` and I fast-forwarded it to GitHub's tip at 19:54:57Z (history untouched). Lane branch `ccc2f600`, the operator's PR head `2614117e` unchanged.
- Open pull requests **2** (his #14, franky's #20). The one-PR rule's correction is a merge act in HIS lane, so I report it rather than close a peer's live fix myself.
- Card idle since 19:01:10Z. No job running after 4433 closed.
- **In flight from this ruling:** R421 (flag print, ~3 min build + ~10 s, hard stop 10) → then R420 item 1. The counter-instrument fix and the two identifier-tree residues ride the next record commit. A cope-check on this ruling is dispatched in the same turn (C20).
