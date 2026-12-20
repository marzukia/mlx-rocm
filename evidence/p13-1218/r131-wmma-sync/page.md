# R131 WMMA synchronization test

STATUS: STEP2_SWEEP_FAIL; site falsified; round 4 closed. No identity, row-profile, wall, or baseline session ran after the failed strict gate.
SOURCE: commit 176f37480ddf59fc6a8a5a957d3dd7f70ed14beb; wheel MD5 1a4cffdc90c9574ce6be4c7b20af750e; build 181 s; sweep 2 s.
RESULT: d32, d96, and rows32 pass. Eight launched cases fail with the same max_abs values as R124 and R129. The fingerprint diff covers all 11 cases and confirms identical max_abs, entries_above_1e-3, head_dim_index, and row_index across R124, R129, and R131.
REVERT: Cloudy ordered the R131 lines reverted as content only. The revert commit is 8f1b30fd2c0d85b6947aceb8fc4ad1f93f7cb59e.
FILES: build.env and candidate-build.log record the build. sweep/analysis.json and the per-case JSON files record output digests and full fingerprints. fingerprint-diff.json and fingerprint-diff.log record the three-wheel comparison. session.env and sweep/session.env preserve START and DONE records.
