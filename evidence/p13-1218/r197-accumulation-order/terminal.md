# R197 terminal

STATUS=R197_COMPLETE
LEG1_COMMIT=45126454d8039a4670611a6db8cff054173fe4ad
LEG1_VERDICT=FORMS_NOT_ACCUMULATION_DISTINCT
LEG1_FORMS=A,B_chunk1,B_chunk2
LEG1_CHECK=PASS
R196_LABEL=FORMS_NOT_ACCUMULATION_DISTINCT
REFERENCE_COMMIT=f10ff3b6aa41c29f3364f78391656225113374af
BANKED_ATTENTION_SOURCES=reference/ggml/src/ggml-cuda/fattn-mma-f16.cuh,reference/ggml/src/ggml-cuda/fattn-common.cuh,reference/ggml/src/ggml-cuda/fattn.cu
RULING_4275_LEG2_STATUS=ACCEPTED
RULING_4275_VERDICT=REFERENCE_PARTITION_SENSITIVE
RULING_4275_COMPARISON=ACCUMULATION_DISTINCT
RULING_4275_POSTURE=PARTITION_SENSITIVE
RULING_4274_CARD_ATTEMPT_S=21.250858
RULING_4274_TOTAL_INCLUDING_PRIOR_S=31.697095
RULING_4274_HARD_STOP_S=180
GATE_TOKEN_IDENTITY=PASS
GATE_NO_CACHE=PASS
GATE_PAYLOAD_FLOOR=NOT_LIMITED
GATE_ANALYZER_FIRING=PASS
GATE_SOURCE_BANK=PASS
GATE_MOVED_VARIABLE=PASS
GENERATED_IDS_C4=[976]
GENERATED_IDS_C8=[976]
C4_SERVER_UBATCH_COUNT=245
C8_SERVER_UBATCH_COUNT=123
C4_NCOLS1_NCOLS_NBATCH_FA_ITER_K=4,16,32,32
C8_NCOLS1_NCOLS_NBATCH_FA_ITER_K=8,32,64,16
C4_KERNEL=flash_attn_ext_f16<128,128,4,4>
C8_KERNEL=flash_attn_ext_f16<128,128,8,4>
PAIR_C4_C8_CHANGED=200064/200064
PAIR_C4_C8_MAX_ABS_DELTA=0.5838336944580078
PAIR_C4_C8_MEAN_ABS_DELTA=0.1095179694413338
PAIR_C4_C8_WORST_TOKEN=22478
PRE_RULING_4274_EVIDENCE=preserved_under_pre-ruling-4274
BUILD=NOT_RUN
GPU_RUN=REFERENCE_ONLY
DECODE=FROZEN
PR=NONE
MERGE=NONE
ANCHOR=UNCHANGED
VLLM=UNTOUCHED
NO_SPEED_SENTENCE=true

Leg 1 found fixed projection K tiling and a constant 32 blocks per attention output tile in the R196 forms. The RULING 4274 card proved 245 versus 123 server ubatches and changed the attention kernel identity from ncols1=4 to ncols1=8. The score arrays moved in all 200064 elements. Cloudy RULING 4275 accepts the card and re-grades the result as partition-sensitive: the same kernel family and algorithm use different accumulation orders. Full commands, kernel names, raw digests, and per-run evidence are in leg2-terminal.md and analysis.json. The report is report.html.

RULING_4275_RECORD=a71c6649e3294341acc87da68180ecc17488ca99
RULING_4274_VERDICT_SUPERSEDED=CONFIG_VS_CONFIG_INSTRUMENT_FINDING
RULING_4274_COMPARISON_SUPERSEDED=CONFIG_VS_CONFIG
RULING_4274_POSTURE_SUPERSEDED=NO_VERDICT_ON_POSTURE

# RULING 4275 comparison

Reference payload=log-probabilities; blocked candidate payloads=logits. Each delta is relative to that element's own magnitude; bfloat16 step=2^-8 for normal values. Do not compare absolute deltas across payload bases.

| reference reconfiguration (log-probabilities) | blocked candidate 1 (logits) | blocked candidate 2 (logits) | words |
|---|---|---|---|
| 1.058 mean / 8.96 worst / 5 above 8 | 0.76 mean / 10.2 worst / 5 above 8 | 0.84 mean / 6.6 worst / 0 above 8 | identical in all three cases |

Candidate values are quoted from Cloudy RULING 4275. The reference row is recomputed from the banked C4/C8 arrays.
