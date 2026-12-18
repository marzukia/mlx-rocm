# P13.2b round 8 terminal (the whole-step cadence, the 10% gate, 12-18 19:32Z; CORRECTED 12-19 per the cope-check t4108)

The cloudy ROUND 7 ruling executed: the 191x struck by my banked log's own timestamps (the r7a2 0.0755 timed the replay CALL only; the log's per-line clock = 30 replays in 355 ms = 11.8 ms/step, the metronomic ~12 ms between replay stamps, vs ARM1's honest 17.4 ms/step in-session), the dispatch-tax story dead, the 11.8 ms candidate named (the recorded logits re-evaluated at the token derivation, his hypothesis, unproven). Round 8 measured the whole-step cadence both arms, the same way, with the pre-registered 10% sum gate. THE CORRECTION (the cope-check 12-18z, t4108, VERDICT BROKEN): the end-of-evening close (branch 2, the capture path CLOSED) is VOID on the grounds it was given - the 0.64 ms/step bound was a region mix (dead), the 8-10% drift band is cross-session while this pair is in-session on one .so (the category error), and the primary ground (bit-identical output or it is a defect) voids the degenerate arm's cadence for speed, so no branch is selectable. The status is HELD on two measured facts (the r5a8 frozen-index defect; the measured +6.35 ms/step pool debt) and UNJUDGED on speed. The ordered next test: the swap run (ARM2 first, ARM1 second, the node count per replay launch), r8a2.

## The 10% gate (his item 5, pre-registered)

| Arm | Sub-region total (ms) | Whole-step total (ms) | Dev | Gate |
|---|---|---|---|---|
| ARM1 (the real step) | 449.76 | 449.81 | 0.0% | PASSES |
| ARM2 (the replay) | 376.08 | 376.10 | 0.0% | PASSES |

The accounting holds on both arms; the run yields a comparison (branch 3 not triggered).

## The whole-step cadence (the start-of-step-N to start-of-step-N+1, the median)

| Arm | Whole-step cadence (ms/step, the med) | Total/step (ms) | n |
|---|---|---|---|
| ARM1 (the real step, the base) | 13.4779 | 14.9936 | 29 (cadence) / 30 (total) |
| ARM2 (the replay, the record i=0 excluded) | 12.2479 | 12.5366 (the whole arm, the record included) | 28 (cadence) / 30 (total) |

The comparison (CORRECTED per the cope-check t4108): ARM2 is 9.1% faster on the medians (1.23 ms) and 16.4% faster on the totals (2.46 ms) - both outside the operator's +-5% pass bar. The 8-10% drift band was printed after the number and is a cross-session band, while this pair is in-session on one .so (the category error). The speed comparison is UNJUDGED: the primary ground (bit-identical output or it is a defect) voids the degenerate arm's cadence for speed, so a voided arm cannot select a branch.

## The sub-region prints (the 11.8 ms candidate, confirmed)

| Arm | Build (ms/step) | Eval (ms/step) | Replay (ms/step) | Argmax / token derivation (ms/step) |
|---|---|---|---|---|
| ARM1 | 0.6101 | 12.8182 | - | 0.0485 (the logits already eval'd, the argmax cheap) |
| ARM2 | - | - | 0.0691 (the graph launch) | 12.1786 (the re-eval of the recorded graph) |

The 11.8 ms candidate is CONFIRMED: ARM2's token derivation (the argmax) is 12.1786 ms/step. The recorded logits array is not marked evaluated, so the argmax re-runs the work (the re-eval). The replay call itself is 0.0691 ms. The GPU work is ~12-13 ms, not the ~0.3 ms the struck 191x implied. THE EVIDENCE THAT KILLS THE DISPATCH STORY (the strongest verified form): the same ~12 ms of GPU work per step appears whether the step runs as 583 separate launches (ARM1 eval 12.8182) or as ONE pre-captured graph launch whose result must be waited on (ARM2 argmax 12.1786). THE 0.64 ms/step BOUND IS DEAD (the cope-check t4108, corrected): 12.8182 - 12.1786 subtracts two regions that time different things (ARM1's subtracted region times only the completion wait; ARM2's times only the token derivation; the replay launch 0.0691 sits in a different region, and ARM1's build 0.6101 + derivation 0.0485 were dropped). The surviving whole-step bound is 1.23 ms/step (medians) to 2.46 ms/step (totals) - and both ride ONE unreplicated session with a broken-output arm. THE CAMPAIGN TARGET (the comparators named, per the ROUND 8 ruling item 4 - the C5-family fix; CORRECTED per the cope-check): our small-op class measured 5-10 us standalone at decode shapes vs the reference's non-matmul operations at ~1-3 us each - the band is a comparison of two MEASURED per-class figures, labelled as SIZING (not a measured anomaly; the cope-check recomputes it 1.55-11.91x from the printed figures). NOT "21 us/kernel vs the reference's ~40 us per op" (that compared our small ops to the reference's AVERAGE including its big matmuls, the wrong ruler).

## The decision tree (his item 6, pre-registered; CORRECTED per the cope-check t4108)

- (3) Accounting fails the 10% sum? NO - both arms dev 0.0% (the gate passes, branch 3 not triggered).
- (1) ARM2 materially faster than ARM1? UNESTABLISHABLE - 9.1% on the medians / 16.4% on the totals, both outside the +-5% bar, but the primary ground (bit-identical output or it is a defect) voids the degenerate arm's cadence for speed.
- (2) Cadences comparable? UNESTABLISHABLE - comparability IS a speed comparison off that arm; a voided arm cannot select a branch.

NO BRANCH FIRES. STATUS: the capture path is HELD on two measured facts (the r5a8 frozen-index defect - the baked slot 978 + the frozen range/rope; the measured +6.35 ms/step pool debt) and UNJUDGED on speed. The ordered next test (the cope-check item 4): the swap run (ARM2 first, ARM1 second, the node count per replay launch), r8a2, the pre-registered read: the delta stays ~1.2 medians / ~2.5 totals and the launch prints 583 nodes -> the bound is restated with both statistics, status stays held + speed unjudged; the delta flips sign or moves > 0.674 ms/step (5% of 13.4779) -> the pair is order-bound and supports NO speed sentence at all.

## The swap run (r8a2, 12-18 20:18Z, the cope-check ordered test)

ARM2 (the replay) FIRST, ARM1 (the real step) SECOND, the node count the replay submits per launch printed inside the replay arm. One session, one wheel (so 7d405d81, same-content), phi4, 30 steps, the 10% gate PASSES both arms (dev 0.0%).

| Arm | Whole-step cadence (ms/step, the med) | Total/step (ms) | n | KV |
|---|---|---|---|---|
| ARM2 (the replay, first) | 12.2648 | 14.1483 (incl. the record) | 28 (cadence) / 30 (total) | frozen 979 |
| ARM1 (the real step, second) | 19.6966 | 19.6987 | 29 (cadence) / 30 (total) | grows 980 -> 1009 |

The delta: 7.4318 ms/step (medians) / 5.5504 ms/step (totals). The node count: the replay submits the 583-node captured graph on all 29 launches (graph replay, NOT eager re-dispatch - the gap the cope named is closed).

THE PRE-REGISTERED READ APPLIED: the delta moved 6.2 ms/step from r8a1 (1.23 medians), far past the 0.674 ms/step (5% of 13.4779) bar - THE PAIR IS ORDER-BOUND AND SUPPORTS NO SPEED SENTENCE AT ALL.

THE MECHANISM READ IS STRUCK (the cloudy ruling, C4 class - a mechanism story without a controlled test): the 6.2 ms move lands MAINLY IN THE BUILD region (r8a2 ARM1 build 4.6355 vs r8a1's 0.6101 = 7.6x; eval 14.9340 vs 12.8182 = +2.12; argmax 0.1119 vs 0.0485 = +0.06), and arena-backed allocation does not slow graph CONSTRUCTION 7.6x - so '~6.2 = the arena debt' does not fit the sub-region evidence; the candidates (the arena, cross-arm state contamination, plain non-determinism) are NOT separated by this pair, and 1.2 is not restated as the mechanism share. The replay arm is session-invariant: 12.2479 -> 12.2648 = +0.14%, the same degenerate stream (22d8f47f65884764, all 88835).

THE SHA-PAIR DATUM (banked per the ruling - a defect datum with both shas, not filed as noise, not attributed to the arena without a test): r8a2's ARM1 stream sha dec10da56294b833 vs r8a1's ARM1 45cdce848a184971 (same wheel 7d405d81, same prompt, same code, one real decode run, different shas by arm order). THE WINDOW-SHIFT READ (a read, not banked as the cause): r8a1's ARM1 runs base-stream steps 1-30 (head 88835 540 52186 382 261...), r8a2's record step (ARM2 i=0) consumes token 1 (88835), so r8a2's ARM1 runs steps 2-31 (head 540 52186 382 261 9800... = r8a1's head minus the leading token); the same window matches cross-session and cross-process (r8a2's ARM1 = r9a1's wall = dec10da56294b833; r8a1's ARM1 = r6a's base = 45cdce848a184971) - the determinism-fail reading is not supported by the heads.

THE STANDING INSTRUMENT RULE (the cloudy ruling, banked): two arms that share a process are NOT independent - an arena, a cache, or a graph state armed by one arm contaminates the other; any cross-arm performance comparison in this lane runs ONE ARM PER PROCESS, with the same-content stream sha printed per arm, and the sha pair must match before the walls are compared.

STATUS (unchanged by the swap): the capture path is HELD on the two measured facts (the frozen-index defect; the +6.35 ms/step pool debt) and UNJUDGED on speed - the r8a1 pair is degenerate-arm-voided, the r8a2 pair is order-bound; no speed sentence from either.

## The honest line

The ARM2 stream is degenerate (all 88835, the record step replaying, the g1 class - the re-eval produces the record step's logits, so the argmax returns the first decode token every step). The 12.2479 is a mechanism measurement, not a net-gain number. The output is wrong, the net gain is unapplied. Zero demonstrated speed gain today; the capture path is HELD on the frozen-index defect + the pool debt, UNJUDGED on speed (the cope-check t4108 correction).

## The KV disclosure (the same class as r7a2)

ARM1's KV grows 979 -> 1008 (the real step, the growing attention range). ARM2's KV is frozen 1009 (the replay reads a fixed range).

## Provenance

- The r8a1 raws: evidence/p13-1218/r8a1/ (the phi4_r8a1.log + the session.log, the path-clean, the tree scan 0 hits).
- The wheel: the so md5 7d405d81 (the r6a/r7a2 wheel, same-content across both arms).
- The probe: the r8_probe.py + the r8_run.sh (tracked, the path-clean, the per-run naming per his C15 nit).
- No kernel work, no capture work (the standing discipline until his next ruling).
