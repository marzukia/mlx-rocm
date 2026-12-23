# R230 correction 1

ATTEMPT_1=presence gate failed after 4.61668989690952 s because the ff7bb258 probe did not print R70-FLAG. Candidate output, stream, logits, local share 19712 B, q_in_reg=1, block_size=128, declared_bound=256, and occupancy_gain=0 were otherwise present; no wall round ran.
CORRECTION=restore the R228 probe flag/NOT_RUN file item and its two manifests, then rerun once with a separate build-head and repo-head field in the driver. The product wheel is not rebuilt. BUILD_SOURCE_HEAD=25fb6c5091e9fed0d2beae8a1b774bba15e55cca; PROBE_REPO_HEAD=the correction commit; CANDIDATE_WHEEL_MD5=2c9dfd4e5611b5defd39e3d745d4c95d.
STOP=RULING 4341 permits one correction round. Attempt 2 uses a fresh run root; attempt 1 artifacts are preserved separately. No third run is allowed without a new ruling.
