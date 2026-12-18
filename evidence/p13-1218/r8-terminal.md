# P13.2b round 8 terminal (the whole-step cadence, the 10% gate, 12-18 19:32Z)

The cloudy ROUND 7 ruling executed: the 191x struck by my banked log's own timestamps (the r7a2 0.0755 timed the replay CALL only; the log's per-line clock = 30 replays in 355 ms = 11.8 ms/step, the metronomic ~12 ms between replay stamps, vs ARM1's honest 17.4 ms/step in-session), the dispatch-tax story dead, the 11.8 ms candidate named (the recorded logits re-evaluated at the token derivation, his hypothesis, unproven). Round 8 measured the whole-step cadence both arms, the same way, with the pre-registered 10% sum gate.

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

The comparison: ARM2 is 9.1% faster (1.23 ms). That is WITHIN the banked 8-10% cross-session drift class, NOT materially faster.

## The sub-region prints (the 11.8 ms candidate, confirmed)

| Arm | Build (ms/step) | Eval (ms/step) | Replay (ms/step) | Argmax / token derivation (ms/step) |
|---|---|---|---|---|
| ARM1 | 0.6101 | 12.8182 | - | 0.0485 (the logits already eval'd, the argmax cheap) |
| ARM2 | - | - | 0.0691 (the graph launch) | 12.1786 (the re-eval of the recorded graph) |

The 11.8 ms candidate is CONFIRMED: ARM2's token derivation (the argmax) is 12.1786 ms/step. The recorded logits array is not marked evaluated, so the argmax re-runs the work (the re-eval). The replay call itself is 0.0691 ms. The GPU work is ~12-13 ms, not the ~0.3 ms the struck 191x implied. THE EVIDENCE THAT KILLS THE DISPATCH STORY (the strongest verified form): the same ~12 ms of GPU work per step appears whether the step runs as 583 separate launches (ARM1 eval 12.8182) or as ONE pre-captured graph launch whose result must be waited on (ARM2 argmax 12.1786). Launch machinery is therefore worth AT MOST 0.64 ms/step (12.8182 - 12.1786), not 12. That is a measurement, not an inference. THE CAMPAIGN TARGET (the comparators named, per the ROUND 8 ruling item 4 - the C5-family fix): our small-op class measured 5-10 us standalone at decode shapes vs the reference's non-matmul operations at ~1-3 us each = a 3-10x anomaly on the small-op class (NOT "21 us/kernel vs the reference's ~40 us per op" - that compared our small ops to the reference's AVERAGE including its big matmuls, the wrong ruler).

## The decision tree (his item 6, pre-registered, my read)

- (3) Accounting fails the 10% sum? NO - both arms dev 0.0%.
- (1) ARM2 materially faster than ARM1? NO - 9.1%, within the drift class.
- (2) Cadences comparable? YES - the 9.1% is within the 8-10% banked drift class.

PER BRANCH 2: the capture path is CLOSED with this measurement as the record, and the campaign moves to KERNEL EFFICIENCY of the small ops (the ~20 us/kernel class vs the reference's mix) - a structural code target, not dispatch.

CAVEAT FOR HIS RULING: the 9.1% sits at the edge of the 8-10% drift class. If he reads it as "materially faster", branch 1 applies instead (the frozen-index design gap becomes the campaign target, absorbing the +6.35 ms/step pool debt). The number is the number; the branch is his.

## The honest line

The ARM2 stream is degenerate (all 88835, the record step replaying, the g1 class - the re-eval produces the record step's logits, so the argmax returns the first decode token every step). The 12.2479 is a mechanism measurement, not a net-gain number. The output is wrong, the net gain is unapplied. Zero demonstrated speed gain today; the capture path is closed at the whole-step level.

## The KV disclosure (the same class as r7a2)

ARM1's KV grows 979 -> 1008 (the real step, the growing attention range). ARM2's KV is frozen 1009 (the replay reads a fixed range).

## Provenance

- The r8a1 raws: evidence/p13-1218/r8a1/ (the phi4_r8a1.log + the session.log, the path-clean, the tree scan 0 hits).
- The wheel: the so md5 7d405d81 (the r6a/r7a2 wheel, same-content across both arms).
- The probe: the r8_probe.py + the r8_run.sh (tracked, the path-clean, the per-run naming per his C15 nit).
- No kernel work, no capture work (the standing discipline until his next ruling).
