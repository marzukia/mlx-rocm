# R71 compact-LDS terminal

Verdict: R71_G1_FAIL_DEAD_ARITHMETIC_REORDER. G0 build passed; G1 failed; G2-G5 were not run and no wall was scored.

An initial shell quoting error stopped before compilation. The retry build started at 2026-12-20T04:29:24Z and completed at 04:30:02Z with rc=0. Candidate source is 0416c5a7668481bd4f44200de7452596abf1ef56 and candidate .so MD5 is c085eb7ba14f1b7352d11de7ee1bf0ed. The same-session board .so MD5 is 713b00eb9bbe47ce109dfdc7c7b0a7d4.

G1 candidate output tokens are [0, 0, 0, 0, 0, 0, 0, 0], stream sha 4683c7ec07d165c4, and logits sha256 a98347c4d4be5f0c4cba13b0db318bfd8139c987dfe745b223f880a71f193dd4. Board output tokens are [976, 88835, 540, 52186, 382, 261, 9800, 3675], stream sha adc48af7fc0a03dc, and logits sha256 db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. Token stream and logits checksum both differ. This is DEAD_ARITHMETIC_REORDER under Cloudy's R71 rule, not an operator question.

G2 layout proof, G3 occupancy language, G4 paired wall, and G5 route-counter scoring are NOT_RUN_AFTER_G1_FAILURE. No speed, occupancy, or wall claim is made. Raw output JSON, logs, return codes, build log, and launcher scripts are preserved under attempt1/.
