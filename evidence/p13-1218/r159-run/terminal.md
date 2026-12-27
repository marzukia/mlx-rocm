# R159 negative gate result

STATUS: R159_NEGATIVE_GATE1; CANDIDATE_BANKED_NEGATIVE; NO_WALL_QUOTE.
SOURCE_HEAD=ba7c28dfcd769a49b804f5d7c5306606d000cd55; WHEEL_MD5=ede5192c6c827d3df51bf70b3ec4537b; BUILD_RC=0.
BUILD_PRICE attempt1 elapsed_s=180 rc=0; attempt2 elapsed_s=4 rc=0; both produced the same wheel MD5.
RUN_PRICE attempt1 elapsed_s=13 rc=1; attempt2 elapsed_s=26 rc=1; recorded segment total=223 s including both builds.
HARNESS_NOTE attempt1 is retained as a harness attempt with an incomplete profiler path and a control-occupancy check; it is not a product gate verdict.
GATE1 candidate D=128 occupancy records=373; unique record blocks_per_cu=4 dynamic_smem=16384 registers=240; trace WMMA rows=373; max_trace_vgpr=240; max_trace_scratch=288.
GATE1_ERRORS REGISTER_SPILL_SCRATCH_288, REGISTERS_240_GT_128, TRACE_VGPR_240_GT_128.
STOP_RULE gate 1 failed; gates 2 and 3 were not evaluated; the llama32 paired face was not run; no wall number is quoted.
OUTPUT_OBSERVATION the raw candidate phi4 unprofiled payload has stream_bank_match=false; this observation is preserved but is not a gate verdict after the gate 1 stop.
FORM identity_run_gen_tokens_1 label=prefill+1 decode step; the four form lines are in form-lines.txt.
ROUTE_COUNTERS per-rep records are in route-counters.json and the four result JSON files; raw logs and profiler CSVs are retained under attempt2.
PRIMARY_EVIDENCE attempt2/phi4-gate1.json; gate1-summary.json; attempt2/session.env; attempt2/session.log; attempt2/results/; attempt2/traces/.
FILE_COUNT_SCOPE at commit 534d1c0: r159-run directory files=60; r159-build directory files=3; total=63. The value 61 is the MANIFEST entry count, comprising 58 r159-run payload files after the two self-exclusions plus 3 r159-build files.
BUILD_EVIDENCE ../r159-build/attempt1/build-bundle.txt and ../r159-build/attempt2/build-bundle.txt.
SCOPE product change is the gated R159 candidate; no PR, merge, vLLM operation, anchor change, or further build was authorized by this result.

VOID_OUTPUT_DEFECT: Cloudy R40i ruling 2026-12-21T16:14:32Z; pointer=evidence/p13-1218/VOID-OUTPUT-DEFECT-RULING.md; affected figures are void output defects, not performance results.
