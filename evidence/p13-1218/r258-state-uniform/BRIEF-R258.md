# R258 - rotated environment, state-uniform protocol, and cap dynamics

ORDER: RULING-4377, 2026-12-23. Bank: evidence/p13-1218/r258-state-uniform/. Total: 15 processes, approximately 135 seconds of measuring inside 15-20 minutes, hard stop 300 seconds per session, one attempt.

## Sequence

R258c zero card first, then R258d, then R258a, then R258b.

## R258c zero card

Read file:line definitions of cache_bytes_peak, max_bytes_effective, effective_cap, and peak_after_bytes, and determine whether per-repetition hits, inserts, and evictions are deltas or cumulative. Record one falsifiable prediction for R258b. Preserve steady-window deltas and the whole-process dump beside each other.

## R258d rotated environment pairs

Five rotated ON/OFF pairs, ten processes, one per arm, alternating order per round. Reads: (a) paired median difference at least 2 ms and every round same sign means the environment term is real and moves the number more than the 0.493499 ms shortfall; (b) within plus or minus 1 ms or sign-split across rounds means NO_ENVIRONMENT_TERM, closed with no re-run; (c) any non-MATCH identity or counters diverging beyond their own scatter voids that pair, with per-arm exclusion. Either outcome is a measurement-environment finding, not a product gain; nothing in the library changes.

## R258a state-uniform protocol

Arm A: three discarded plus twelve steady repetitions for the state-uniform plateau. Arm B: twelve steady repetitions with nothing discarded, extending the nine-repetition protocol so the mixture is measured directly. Both use shipping state with no knob on wheel 2c9dfd4e5611b5defd39e3d745d4c95d, one process per arm, order A,B then B,A across two rounds. Reads: (i) agreement within 3 ms means the nine-repetition median is uniform enough and S2 is the outlier; (ii) A at least 1.5 ms above B means the graded median is MIXED-STATE and the plateau is the state-uniform value, handed to Cloudy labelled without adoption; (iii) outside both bands means the denominator problem outranks every lever.

## R258b fixed-cap arm

One arm with nine repetitions and MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=6272581632 exactly, so growth stays disabled. Reads: (a) median within 3 ms of baseline 128.26 ms with hits=125 and evictions=0 means cap size matters and growth is innocent; (b) median at least 10 ms slower with evictions>0 means the growth policy is load-bearing; (c) hits not steady at 125 means the arm is NULL and the sizing question closes as UNJUDGED with counters named, with no re-run.

## Publication controls

R258a and R258b must run in rotated arm order across two rounds. If rotation flips any pair by more than 3 ms, label the pair ORDER-BOUND and report the 46.34 ms effect as a range. No percentages in the terminal, no PR movement, no decode, no anchor change, and no vLLM touch. Millisecond figures are primary, REFERENCE_LICENCE_WITHHELD is stated, and 79.6909 per cent appears only as FROZEN_ANCHOR_CONTEXT.
