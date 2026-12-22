# R211 result provenance

RAW_ROOT=/var/tmp/r211-ruling4316-365d619a; WHEEL_MD5=71df8114c1af4156d33a484fdc84d2e6; SOURCE_HEAD=365d619a43232a0c2a8a7cce4b16f5a42967ab61; SESSION=start_iso=2026-12-22T23:11:48Z; done_iso=2026-12-22T23:12:05Z; elapsed_s=17.224; rc=0; ARM_RUNS=4/4; ROUNDS=2/2.
ORDER=round1 control OFF then candidate ON; round2 candidate ON then control OFF; graded prompt path only; pin=unset in every arm; five raw prompt repetitions plus one output gate per arm.
ROUTE_PROOF=candidate logs print [attention-multiply-tile-layout] flag=MLX_ROCM_MULTIPLY_TILE_LAYOUT value=1 query_rows=16 grid_bm=16 grid_workgroups=1488 launched_workgroups=1488 split_count=1; control logs print no C1 route line.
ACCURACY=both rounds output_gate=PASS; candidate words match the frozen stream adc48af7fc0a03dc; candidate exact logits match db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; changed_elements=0; mean_bfloat16_steps=0; worst_bfloat16_steps=0; above_8_steps=0; winner_unchanged=true; hard gate PASS in both rounds.
MEMORY_PARITY=round1 active_cache_peak difference=327680 bytes; round2 difference=11763696 bytes; limit=1000000000 bytes; field=active_cache_peak; PASS in both rounds; malloc_failures=0 in every arm.
COUNTERS=[qmm-dcache-stats] and [rocm-alloc-stats] are present in every arm log; raw lines are preserved in raw/logs/.
STATISTICS=raw/results/decision.json preserves the cold-inclusive INCONCLUSIVE sensitivity result. raw/results/decision-cold-excluded.json and raw/results/ANALYSIS.md recompute from repetitions 1 through 4 with the first cold repetition retained in the raw walls. Both cold-excluded rounds return BRANCH_ITEM_NOT_PR against the 4.6 ms bar; the approximate three-standard-error rule is recorded in the JSON.
NO_SPEED_SENTENCE; Cloudy computes percentages. DECODE=FROZEN; PR #14 head ff7bb258 remains unchanged; NO_NEW_PR; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED.
