# R110 fused-unpack terminal

STATUS: R110_GATE_FAIL_IDENTITY; BUILD_PASS; MECHANISM_PASS; CLASS_BAR_NOT_MET; FINAL_SESSION_COMPLETE.

CANDIDATE_COMMIT=8e57f229685314bb1d90a7de94debbf3b873905a
PRE_RUN_ORIGIN_LS_REMOTE=8e57f229685314bb1d90a7de94debbf3b873905a refs/heads/candidate/r110-fused-unpack
PRE_RUN_MIRROR_LS_REMOTE=8e57f229685314bb1d90a7de94debbf3b873905a refs/heads/candidate/r110-fused-unpack
PR_HEAD_ORIGIN_LS_REMOTE=ff7bb2589018cc079e375d65d5d44e89dc19fffc refs/heads/candidate/r72-packed-read-v2-pr
PR_HEAD_MIRROR_LS_REMOTE=ff7bb2589018cc079e375d65d5d44e89dc19fffc refs/heads/candidate/r72-packed-read-v2-pr
CONTROL_PRODUCT_IDENTITY=PASS control_head=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca pr_head=ff7bb2589018cc079e375d65d5d44e89dc19fffc product_commits=0 product_diff_files=0 control_wheel_md5=23039c8fa8777db8ec83763fef442fc0
PR_14=OPEN_UNCHANGED head=ff7bb2589018cc079e375d65d5d44e89dc19fffc

BUILD_START iso=2026-12-20T20:34:36Z head=8e57f229685314bb1d90a7de94debbf3b873905a
BUILD_DONE iso=2026-12-20T20:35:32Z library_md5=d702e028a047ee12a73c1e4a77d317ed wheel_version=0.32.3.dev20261220+8e57f229 rc=0
RUN_SESSION_START iso=2026-12-20T20:38:03Z arms=control-unprofiled,candidate-unprofiled,control-profiled,candidate-profiled reps=10 cold_excluded=1
RUN_SESSION_DONE iso=2026-12-20T20:38:36Z failed=0
ABORT attempt1 build_rc=8 library_md5=UNAVAILABLE head=25b83b389c136e024f11509fc8b92bb35fc4f887
ABORT attempt2 host_gate=f7d465c4fecacaaa5d8f979c0a9a931687690354 flag_true_but_prefill_dequant=true speed_numbers_not_used=true
ABORT attempt3 profiler_csv_count=0 copied_profiler_path session_log_done=absent session_env_done=present no_trace_verdict_used=true
ABORT attempt4 candidate_head_mismatch missing_candidate_head_and_wheel_md5=true
PROFILER_OVERRIDE=proven_guest_rocprofv3_path profiler_md5=132cb6a860aa84f0457251da97f6aa73

IDENTITY_BASIS=unprofiled same_session=true reps=10 cold_excluded=1
CONTROL_IDENTITY generated_token_ids=[976,88835,540,52186,382,261,9800,3675] stream_sha=adc48af7fc0a03dc logits_sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4
CANDIDATE_IDENTITY generated_token_ids=[976,88835,540,52186,382,261,9800,3675] stream_sha=adc48af7fc0a03dc logits_sha256=a4610e96484f84e87df6496c490e4719617e9577949d53b6532dc0a827bdb6ee
IDENTITY_GATE=FAIL token_stream_match=true logits_digest_match=false
ROUTE_COUNTERS control steady_hits=125x9 steady_inserts=0x9 qmm_path_dequant_lines=1503 qmm_path_fused_unpack_lines=0 qmm_path_wmma_lines=0
ROUTE_COUNTERS candidate steady_hits=0x9 steady_inserts=0x9 qmm_path_fused_unpack_lines=1503 qmm_path_wmma_lines=1503 qmm_path_dequant_lines=0
ROUTE_COUNTER_NOTE candidate hits=0 and inserts=0 are the WMMA route, not a defect; the candidate has FUSED_UNPACK and WMMA path lines.
PREFILL_PATH control [qmm-path] PREFILL-SELECT M=978 N=3072 K=3072 bits=8 -> DEQUANT (nearest-M 978, dist 0)
PREFILL_PATH candidate [qmm-path] FUSED_UNPACK M=978 N=3072 K=3072 bits=8; [qmm-path] WMMA M=978 N=3072 K=3072 bits=8
PROVENANCE_MAP Cloudy_reported_entries=167 source_audit_entries=243 source_bits4=203 source_bits8=40 stale_comment_129_129_removed=true detail=evidence/p13-1218/r110-fused-unpack/provenance.md

MECHANISM control matrix_kernel=Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x64x64_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB1_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS1_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSUAMB_GLS0_HPLR0_ISA1201_ICIW0_IU1_K1_LDSTI0_LBSPPA256_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA16_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVW8_LWPMn1_MIAV1_MIWT2_2_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB4_ONLL0_PAP0_PGL0_PGR1_PLR1_PKA0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW8_SK0_SKFTR0_SKFDPO0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UIOFGRO0_UPLRP0_USFGROn1_USI0_VSn1_VWA2_VWB2_WSGRA0_WSGRB0_WS32_WG32_4_1 launches_total=1503 trace_pass_windows=12 launches_per_pass=125.25; unpack_kernel=void mlx::core::rocm::affine_dequantize_packed_kernel<hip_bfloat16, 8>(unsigned char const*, hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, unsigned long, int) launches_total=295 launches_per_pass=24.583333
MECHANISM candidate matrix_kernel=void mlx::core::rocm::qmm_wmma_dense_kernel<hip_bfloat16, hip_bfloat16, 8, 64, true>(hip_bfloat16 const*, unsigned int const*, hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, int, int, int) launches_total=1503 trace_pass_windows=12 launches_per_pass=125.25; unpack_kernel=void mlx::core::rocm::affine_dequantize_packed_kernel<hip_bfloat16, 8>(unsigned char const*, hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, unsigned long, int) launches_total=42 launches_per_pass=3.500000
MECHANISM_GATE=PASS separate_unpack_total=295->42 separate_unpack_per_pass=24.583333->3.500000 candidate_fused_unpack_lines=1503 trace_pass_window_derivation=10 recorded reps + 2 output-gate prefill passes

R106_MATRIX_LABEL=INSTRUMENT_WARNING_ROUTE_DRIFT_NOT_PROVEN
R106_SWING_EXPLANATION: the 68.327991 -> 79.929999 ms/pass pair at 125 launches is from R106_LDS_SCORE_STORE_RELOCATION_NOT_REGISTER_RESIDENT, whose product diff changes flash_attention_wmma.hip and whose artifact has state_lds=16384, score_store=lds, dynamic_smem=49152 B; both banked R106 traces use Cijk_* for control and candidate, so route drift is not proven and the swing remains an instrument warning, not a matrix-mechanism measurement. Detail: evidence/p13-1218/r110-fused-unpack/provenance.md.
CLEAN_BASIS divisor=9 boundary=largest_inter_kernel_gap prefill_rows=666 matrix_launches_per_pass=125 cold_excluded=1 decode_rows_excluded=true
CLASS control matrix_launches_per_pass=125 matrix_ms_per_pass=69.243594 unpack_launches_per_pass=1 unpack_ms_per_pass=0.032702 combined_ms_per_pass=69.276297
CLASS candidate matrix_launches_per_pass=125 matrix_ms_per_pass=445.024516 unpack_launches_per_pass=1 unpack_ms_per_pass=0.031943 combined_ms_per_pass=445.056459
CLASS_BAR=NOT_MET fixed_bar=70.98->66.00 ms/pass ordered_session_spread=67.46-68.33 ms/pass reference_ceiling=60.68 ms/pass fused candidate_combined=445.056459 ms/pass control_combined=69.276297 ms/pass

GIT_LS_FILES_OUTPUT=evidence/p13-1218/r108-register-budget/closure.md evidence/p13-1218/r110-fused-unpack/brief.md evidence/p13-1218/r110-fused-unpack/build.env evidence/p13-1218/r110-fused-unpack/provenance.md evidence/p13-1218/r110-fused-unpack/r110-analysis.json evidence/p13-1218/r110-fused-unpack/r110_analyze.py evidence/p13-1218/r110-fused-unpack/r110_build.sh evidence/p13-1218/r110-fused-unpack/r110_run.sh evidence/p13-1218/r110-fused-unpack/session.env evidence/p13-1218/r110-fused-unpack/session.log evidence/p13-1218/r110-fused-unpack/terminal.md mlx/backend/rocm/quantized/qmm.hip
R110-TERMINAL-SESSION-DONE gate_failed=1 ordered_card_minutes=4 pr_merge=none decode=frozen answer_key=unchanged anchor=unchanged vllm=untouched
R110-REPAIR-NOTE: the active r110-analysis.json and r110-repair.md supersede the earlier mechanism presentation; see the clean-basis and all-trace labels in the repaired record.
