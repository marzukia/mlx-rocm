# R174 terminal

STATUS: R174_FUNDING_FAIL; PAIRED_DELTA_BAR=10 ms; ABSOLUTE_WALL=UNGRADED; EXACTNESS=PASS; MECHANISM=PASS; NO_PERCENTAGE_PUBLISHED.

PROVENANCE: clean source head 4dcfe616a825f284390d59f0a571ffb9281fb2ca; wheel 32c6a54a519db2284e904e3bfd73d6d8; build rc=0 in 57 s with git_head and empty git_status_porcelain recorded. FUSED_UNPACK was unset for admission and paired wall; the mechanism-only pair used FUSED_UNPACK=1 on both arms and is labelled separately.

ADMISSION: rc=0 in 9 s. Control stream 3cb65cad26f0a517 and logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 reproduced exactly. Control median 142.8753670770675 ms was below 150.6107-152.2531 ms; under the R174 bank ruling this labels the session and triggers spaced repeats, not a build rejection.

R1 SPACED REPEATS: rc=0 in 30 s, three independent control processes with 10 reps and 3 s idle gaps. Medians were 145.33079508692026, 145.64783684909344, and 145.80221893265843 ms; spreads were 29.969254741445184, 14.387538190931082, and 15.366890002042055 ms. Cross-process median spread was 0.47142384573817253 ms, all below 148 ms. Verdict: RULER_SHIFT_FINDING_BAND_REDERIVE_REQUIRED; re-derived n=3, range 145.33079508692026-145.80221893265843 ms, median 145.64783684909344 ms. The 142.88 ms value is not a graded gain.

R2 COMPILE-UNIT READ: the banked profiler path produced a non-empty trace. Cijk resource tuples were identical to the accepted r162/r159 rows; fused qmm_wmma_dense and occupancy-query rows are preserved separately in resource-comparison.json. No causal verdict is asserted here.

R3 MECHANISM: rc=0 in 14 s with PRE-ARM ENV DIFF PASS. Non-empty traces had 2649 control rows and 2772 candidate rows. Each arm had 125 qmm_wmma_dense dispatch rows. Control grid.x=2048 versus candidate grid.x=128 gives a 16 -> 1 decode-launch ratio per slab. Kernel-name rollup distinguishes qmm_wmma_dense_kernel from qmm_wmma_dense_row_reuse_kernel. Staging and dense Cijk counters are NOT_MEASURED; no equality gate is applied.

R4 PAIRED WALL: rc=0 in 29 s, two rotated rounds, 10 reps per arm, cold excluded, one arm per process. Round 1 control 145.77957289293408 ms versus candidate 145.09952603839338 ms saved 0.6800468545407057 ms. Round 2 control 145.38907492533326 ms versus candidate 145.37727204151452 ms saved 0.011802883818745613 ms. Both paired deltas are below the 10 ms bar: FUNDING_FAIL. Every arm reproduced stream 3cb65cad26f0a517 and logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. Matrix time is NOT_MEASURED_IN_UNPROFILED_WALL_RUN; the fused mechanism trace is not silently substituted for the wall route.

STAMPED SUBTOTAL: 139 s across the clean build, admission, R1, R3, and R4 sessions. R2 and failed profiler attempts are not included in that subtotal; their logs remain separate. Stop at the first failed rung: R4 funding. No percentage is published.
