# R193 terminal

STATUS=FILE_ONLY_SOURCE_READ_COMPLETE; BUILD=NOT_RUN; GPU_RUN=NOT_RUN; CARD=NONE; DECODE=FROZEN; PR=NOT_RUN; MERGE=NOT_RUN; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.
BASIS=source_head=0be103d1eab70736ca2d424ebb7d0e6abe6b5aa2; source_sha256=8865b2b107400532e24ad325e429f38bb77fba3c9c8cb46dac14ee364ced1b0f; wheel_md5=a88cdbbfe172c16a45470531e94c22ef; record_branch=candidate/r116-retile.
FINDING=RETILE_ROUTE_CLOSED_ON_EVIDENCE; MECHANISM=CONFIGURATION_DEPENDENT_ACCUMULATION_ORDER; PRIMARY_CAMPAIGN=K_8192.
PRIMARY_SITES=mlx/backend/rocm/flash_attention_wmma.hip:443-447,473-518,547-606,632-677,720-743,983-1031,1163-1172.
R192_UNPROFILED=changed_elements=200063/200064; max_abs_delta=0.3186511993408203; control_sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; retile_sha256=f3338be5d2df500d44869a08f513eae8ae633621832baf55144d8436560551a8.
PREDICTION_A=NOT_MEASURED; change=logical_K_tile_32_to_64_with_matching_contracts; tile_shape=32x64x64; expected=unprofiled_logits_checksum_matches_control.
PREDICTION_B=NOT_MEASURED; change=remove_plus4_padding_only; tile_shape=32x32x64_unpadded; expected=unprofiled_logits_checksum_matches_control.
PREDICTION_C=NOT_MEASURED; change=contract_consistent_BLOCK_DW_128; tile_shape=32x32x128; expected=unprofiled_logits_checksum_matches_control.
CONCLUSION=No named single-cause partial change is proven to restore score equality while keeping the current 32x32x64 retile. The retile route is closed on evidence and K=8192 is primary.
NO_SPEED_SENTENCE; no card, build, GPU run, PR, merge, board relabel, anchor change, or vLLM operation.
