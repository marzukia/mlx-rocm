# R197 provenance

RECORD_BRANCH=candidate/r116-retile
REFERENCE_COMMIT=f10ff3b6aa41c29f3364f78391656225113374af
REFERENCE_SERVER_MD5=3c1f5c632b780f3ec521526ed8a96f6b
R196_RECORD=0d34af0ea8ddb94aff47744f4202cb8a5db1052d
RULING=evidence/p13-1218/r196-reference-score-arrays/RULING-4273.md at record 3bde1910
LEG1_COMMIT=45126454d8039a4670611a6db8cff054173fe4ad
PRE_RULING_4274_RUNS=C4:n_batch=n_ubatch=4,C8:n_batch=n_ubatch=8
PRE_RULING_4274_ANALYSIS=REFERENCE_NOT_BYTE_EXACT_AGAINST_ITSELF
PRE_RULING_4274_CHANGED_ELEMENTS=200064/200064
PRE_RULING_4274_MAX_ABS_DELTA=0.5838336944580078
RULING_4274_LEG2_STATUS=PENDING
TRACE_A=evidence/p13-1218/r184a-20261222/traces/01-reference-profiled/<HOST>/2604380_kernel_trace.csv
TRACE_B_chunk1=evidence/p13-1218/r146-reference/attempt3/traces/profiled-a/profiled-a_kernel_trace.csv
TRACE_B_chunk2=evidence/p13-1218/r146-reference/attempt3/traces/profiled-b/profiled-b_kernel_trace.csv
PROMPT_TOKENS=978
PROMPT_ID_SEQUENCE_SHA256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da
BUILD=NOT_RUN
GPU_RUN=LEG2_PENDING_RULING_4274
DECODE=FROZEN
PR=NONE
MERGE=NONE
ANCHOR=UNCHANGED
VLLM=UNTOUCHED
SPEED_SENTENCE=NONE

The source read uses git show at the reference commit; the relevant files have no diff through HEAD. The trace arithmetic is checked by scripts/r197_leg1_check.py. Git authorship is not rewritten.
