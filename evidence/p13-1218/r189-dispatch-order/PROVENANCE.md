# R189 provenance

RECORD_BRANCH=candidate/r116-retile
BASE_HEAD=efce92e05d4d6fca06eb0b79ecfbb2f2643b5196
ORIGINAL_ANALYZER=evidence/p13-1218/r184a-20261222/scripts/r184a_analyze.py
R189_ANALYZER=evidence/p13-1218/r189-dispatch-order/scripts/r184a_analyze.py
ORIGINAL_BANK=evidence/p13-1218/r184a-20261222/
REFERENCE_TRACE=evidence/p13-1218/r184a-20261222/traces/01-reference-profiled/<HOST>/2604380_kernel_trace.csv
OURS_TRACE=evidence/p13-1218/r184a-20261222/traces/02-ours-profiled/<HOST>/2604422_kernel_trace.csv
REFERENCE_RESULTS=evidence/p13-1218/r184a-20261222/results/01-reference-profiled.json
OURS_RESULTS=evidence/p13-1218/r184a-20261222/results/02-ours-profiled.json
ATTEMPT=attempt1
BUILD=NOT_RUN
GPU_RUN=NOT_RUN
DECODE=FROZEN
CARD=NONE
PR=NOT_RUN
MERGE=NOT_RUN
VLLM=UNTOUCHED

The original R184a analyzer and banked outputs are preserved under `banked/`. The R189 analyzer is a tracked applied copy with only the Dispatch_Id selection change. Raw inputs are read through the original bank; attempt outputs are written separately. Personal identifiers are scrubbed in file content and evidence paths only. Git authorship is not rewritten.
