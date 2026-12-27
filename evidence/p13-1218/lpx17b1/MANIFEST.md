# lpx17b1 manifest (md5; the manifest itself is excluded from verification)
# SCRUB-POST (labelled drift): the tracked .log copies are path-scrubbed (the operator home prefix -> <HOME>); the raw with paths stays on the box at /tmp/p132b/lpx17b1. All 9 arms rc=0; all stream shas match (cdf16f3eb80dcb59).
# ROUND MEDIANS (med5, ms): A (unpatched) r1 18.29 / r2 18.38 / r3 18.45 (mean 18.37); B (patched flag off) r1 18.46 / r2 18.51 / r3 18.46 (mean 18.48); C (patched flag on) r1 18.57 / r2 18.50 / r3 18.66 (mean 18.58). C-A = +0.20 ms mean (+1.1%); C-B = +0.10 ms (+0.5%); B-A = +0.10 ms (+0.6%). Per-round C vs B: r1 +0.11, r2 -0.01, r3 +0.20 - the strict per-round read (C slower than BOTH by more than the round spread) fires in rounds 1 and 3, not round 2.
9ecd0d65a2ec85c502bbb85a0ea6d1f2  lpx17b_A_r1.log
09d95ea9d37016b1f5ec6cd321a2e705  lpx17b_A_r2.log
fe189a3a8547e66898a897d8081aef44  lpx17b_A_r3.log
e07265f75f481cab6deda7b018567182  lpx17b_B_r1.log
03f5425f8a70632c6ec332649b91d2d3  lpx17b_B_r2.log
5421a8b6b7353c654f7202ddd1de8174  lpx17b_B_r3.log
d70c1292b67bc454c030bfc7747736a2  lpx17b_C_r1.log
3527b045170874ab4e513b9088eaa732  lpx17b_C_r2.log
79c7f1d22c309ab3e8d6cdb44e45c0c5  lpx17b_C_r3.log
ed2eab056c58dc2f7a59016df671e50c  session.log
