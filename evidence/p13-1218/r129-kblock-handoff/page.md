# R129 K-block handoff fence test

STATUS: STEP2_SWEEP_FAIL; the nominated end-of-K-loop fence site is falsified. No identity, row-profile, wall, or baseline session ran after the failed strict gate.
SOURCE: commit 8a1d3b77fa7adbf31b218972756ed2c8badb08d2; wheel MD5 aaf76c2e868730b0cfd7882d262499b0; build 181 s; sweep 3 s.
STEP1: the CPU audit challenged Cloudy's rows32 narrowing. The saved shape is [1,24,32,128], retile BN=32, and the causal loop executes only k_start=0. The first M block therefore has one K-block iteration, while later M blocks have multiple iterations. The audit named the missing end-of-loop fence at flash_attention_wmma.hip:513-517 and restored the two lines from f8a9c24.
STEP2 RESULT: d32, d96, and rows32 are bitwise equal. Eight launched cases fail: d64 max_abs=0.2998046875; d128=0.425537109375; rows64=0.4033203125; rows128=0.408203125; rows512=0.38623046875; rows978=0.367431640625; heads_single=0.34619140625; heads_grouped=0.41064453125.
GATE_INTERPRETATION: the sweep comparator exits zero after printing differences, but the strict acceptance gate fails. session.env records failed=1 and rc=1 for the chained R129 session; sweep/session.env preserves the comparator's actual rc=0.
BASELINE: not measured because Cloudy ordered stop at the first failed gate. The accepted flag-off median is 155.2205 ms with 5.454 ms scatter, and the shipping wheel reference is 151.137750 ms; no candidate gain is claimed.
FILES: build.env and candidate-build.log record the one build. sweep/analysis.json records all 11 cases, matching input digests, output SHA-256 values, wheel MD5, and max_abs. sweep/flag0.log and sweep/flag1.log contain the layout lines. session.env and sweep/session.env carry START and DONE stamps.
