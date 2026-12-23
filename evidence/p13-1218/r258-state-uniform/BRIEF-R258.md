# R258 - state-uniform protocol and cap dynamics

ORDER: RULING-4376, 2026-12-23. Bank: evidence/p13-1218/r258-state-uniform/.

## R258a

Two arms with three discarded and twelve steady repetitions each, on graded wheel 2c9dfd4e5611b5defd39e3d745d4c95d with no knob, one process per arm, spaced. Arm definitions and rotated order require Cloudy confirmation before launch. Reads: (i) medians within 3 ms of 127.5-133 ms means the plateau is the state-uniform value; (ii) medians within 3 ms of 127.7 ms means the nine-repetition figure is state-uniform enough and S2 is the outlier; (iii) anything outside both bands means run-to-run state is not reproducible at n=12 and the denominator problem outranks every lever until fixed.

## R258b

One arm with nine repetitions and MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=6272581632 exactly, so growth stays disabled. Reads: (a) median within 3 ms of baseline 128.26 ms with hits=125 and evictions=0 means cap size matters and growth is innocent; (b) median at least 10 ms slower with evictions>0 means the growth policy is load-bearing; (c) hits not steady at 125 means the arm is NULL and the sizing question closes as UNJUDGED with counters named, with no re-run.

## R258c

Zero-card source read first, before any R259 build. Record file:line evidence for the approximately 1.3 GB footprint rise between repetitions 2 and 3, plus one discriminating prediction for R259.

## Rotation and publication controls

R258a and R258b must run in rotated arm order across two rounds. If rotation flips any pair by more than 3 ms, label the pair ORDER-BOUND and report the 46.34 ms effect as a range. No percentages in the terminal, no PR movement, no decode, no anchor change, and no vLLM touch.
