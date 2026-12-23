# R221 zero-card staging re-derivation

STATUS=R221_ZERO_CARD_REDERIVATION; ONE_WORD_ANSWER=YES; CARD=0; BUILD=NOT_STARTED; PR14=OPEN_ff7bb258_UNCHANGED; DECODE=FROZEN; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.
PROVENANCE=control_head=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca; graded_base=ff7bb2589018cc079e375d65d5d44e89dc19fffc; product_commits=0; product_diff_files=0; control_wheel_md5=23039c8fa8777db8ec83763fef442fc0; reference_source=evidence/p13-1218/r87-attempt1.
R220_DISPOSITION=RULING_4333_ACCEPTED_FOR_RECORD; R220_LEAD_ITEMS_REFUTED_AT_SOURCE; NOTHING_BUILDS_ON_R220_AS_WRITTEN.

## Multiply kernels

FAMILY_MAP_LINE=FAMILY_MAP: Cijk is dequant+rocBLAS, qmm_wmma_dense is fused WMMA, qmv_wide_decode and gemv_single_decode are decode matmul, attention includes SDPA/flash/logsumexp, dequant_staging includes copy/slice/gather, and other is the remainder.
- CONTROL_SIDE kernel=Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x64x64_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB1_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS1_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSUAMB_GLS0_HPLR0_ISA1201_ICIW0_IU1_K1_LDSTI0_LBSPPA256_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA16_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVW8_LWPMn1_MIAV1_MIWT2_2_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB4_ONLL0_PAP0_PGL0_PGR1_PLR1_PKA0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW8_SK0_SKFTR0_SKFDPO0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UIOFGRO0_UPLRP0_USFGROn1_USI0_VSn1_VWA2_VWB2_WSGRA0_WSGRB0_WS32_WG32_4_1
- CONTROL_SIDE_STAMPS=LDS=25600 B, Scratch=0, VGPR=256, workgroup=128x1x1, grid=163840x1x1; LDS=25600 B, Scratch=0, VGPR=256, workgroup=128x1x1, grid=524288x1x1; LDS=25600 B, Scratch=0, VGPR=256, workgroup=128x1x1, grid=98304x1x1; clean_launches_per_pass=125.000000000; clean_gpu_ms_per_pass=69.243594222.
- REFERENCE_SIDE kernel=void mul_mat_q<(ggml_type)8, 128, false, (ggml_prec)30, false, false>(char const*, char const*, int const*, int const*, ggml_cuda_mm_id_tile_spec const*, float*, float*, float const*, ggml_glu_op, float, float const*, float const*, HIP_vector_type<unsigned int, 3u>, int, int, int, int, int, HIP_vector_type<unsigned int, 3u>, HIP_vector_type<unsigned int, 3u>, int, int, int, HIP_vector_type<unsigned int, 3u>, HIP_vector_type<unsigned int, 3u>, int, int, int, HIP_vector_type<unsigned int, 3u>)
- REFERENCE_SIDE_STAMPS=LDS=0 B, Scratch=0, VGPR=216, workgroup=32x8x1, grid=128x1024x1; LDS=0 B, Scratch=0, VGPR=216, workgroup=32x8x1, grid=128x192x1; LDS=0 B, Scratch=0, VGPR=216, workgroup=32x8x1, grid=128x320x1; clean_launches_per_pass=252.000000000; clean_gpu_ms_per_pass=60.684175333.
- ATTRIBUTION=the control Cijk row is our dequant+rocBLAS family; the reference mul_mat_q row is the packed-weight multiply. The qmm_wmma_dense family is not substituted for either row.

## Staging re-derivation

- BASIS= nine steady prefill passes per leg; control uses the R110 trace-control-profiled build with product identity to ff7bb258; reference uses the accepted R87 leg. Cold, output-gate, and decode rows are excluded from clean prices.
- CONTROL_FAMILY copy_g_byval: launches_per_pass=94.000000000; gpu_ms_per_pass=4.130061000; kernel=void mlx::core::rocm::copy_g_byval<hip_bfloat16, hip_bfloat16, long>(hip_bfloat16 const*, hip_bfloat16*, long, mlx::core::rocm::hip_array<int, 10>, mlx::core::rocm::hip_array<long, 10>, int).
- CONTROL_FAMILY copy_gg_byval: launches_per_pass=64.000000000; gpu_ms_per_pass=1.210980222; kernel=void mlx::core::rocm::copy_gg_byval<hip_bfloat16, hip_bfloat16, long>(hip_bfloat16 const*, hip_bfloat16*, long, mlx::core::rocm::hip_array<int, 10>, mlx::core::rocm::hip_array<long, 10>, mlx::core::rocm::hip_array<long, 10>, int).
- CONTROL_FAMILY copy_s: launches_per_pass=64.000000000; gpu_ms_per_pass=0.240574889; kernel=void mlx::core::rocm::copy_s<hip_bfloat16, hip_bfloat16, unsigned int, 4>(hip_bfloat16 const*, hip_bfloat16*, unsigned int).
- CONTROL_FAMILY slice_update_op_kernel: launches_per_pass=63.000000000; gpu_ms_per_pass=0.693110778; kernel=void mlx::core::rocm::slice_update_op_kernel<hip_bfloat16, long, mlx::core::rocm::Multiply, false, false, true, 4>(hip_bfloat16 const*, hip_bfloat16*, long, mlx::core::rocm::hip_array<int, 10>, mlx::core::rocm::hip_array<long, 10>, int, mlx::core::rocm::hip_array<long, 10>, long).
- CONTROL_FOUR_FAMILIES_TOTAL=launches_per_pass=285.000000000; gpu_ms_per_pass=6.274726889.
- CONTROL_COPIES_STAGING_CLASS=launches_per_pass=290.000000000; gpu_ms_per_pass=6.307087000.
- REFERENCE_COPIES_STAGING_CLASS=launches_per_pass=71.000000000; gpu_ms_per_pass=0.624971111.
- REFERENCE_EXACT_STAGING copies_rocclr_copy_buffer: launches_per_pass=7.000000000; gpu_ms_per_pass=0.016560000; kernel=__amd_rocclr_copyBuffer. Reference-absent exact control families are not proof that the reference omits the operation.
- REFERENCE_EXACT_STAGING copies_k_set_rows: launches_per_pass=64.000000000; gpu_ms_per_pass=0.608411111; kernel=void k_set_rows<float, long, __half>(float const*, long const*, __half*, long, long, long, long, long, long, long, long, long, long, long, long, long, long, HIP_vector_type<unsigned int, 3u>, HIP_vector_type<unsigned int, 3u>, HIP_vector_type<unsigned int, 3u>, HIP_vector_type<unsigned int, 3u>, HIP_vector_type<unsigned int, 3u>). Reference-absent exact control families are not proof that the reference omits the operation.
- CLASS_GAP=control_class_minus_reference_class=5.682115889 ms/pass.
- FOUR_FAMILY_GROSS_MINUS_REFERENCE_CLASS=5.649755778 ms/pass.
- ONE_WORD_ANSWER=YES; both the complete class gap 5.682115889 and the lower four-family gross gap 5.649755778 exceed the 4.6 ms/pass bar.

## 24x reconciliation

- POPULATION=the mechanism line uses all control trace rows over 12 windows, including cold and two output-gate prefill passes; the clean rows use nine steady passes. The values are reconciled by population, not blended into one price.
- RECONCILIATION matrix: mechanism_line_launches_per_pass=125.250000000; mechanism_line_gpu_ms_per_pass=69.336769083; clean_launches_per_pass=125.000000000; clean_gpu_ms_per_pass=69.243594222; launch_ratio=1.002000000.
- RECONCILIATION unpack: mechanism_line_launches_per_pass=24.583333333; mechanism_line_gpu_ms_per_pass=7.183010083; clean_launches_per_pass=1.000000000; clean_gpu_ms_per_pass=0.032702333; launch_ratio=24.583333333.
- RECONCILIATION copy_g_byval: mechanism_line_launches_per_pass=94.166666667; mechanism_line_gpu_ms_per_pass=4.135565083; clean_launches_per_pass=94.000000000; clean_gpu_ms_per_pass=4.130061000; launch_ratio=1.001773050.
- RECONCILIATION copy_gg_byval: mechanism_line_launches_per_pass=213.333333333; mechanism_line_gpu_ms_per_pass=1.398294250; clean_launches_per_pass=64.000000000; clean_gpu_ms_per_pass=1.210980222; launch_ratio=3.333333333.
- RECONCILIATION copy_s: mechanism_line_launches_per_pass=58.666666667; mechanism_line_gpu_ms_per_pass=0.223054750; clean_launches_per_pass=64.000000000; clean_gpu_ms_per_pass=0.240574889; launch_ratio=0.916666667.
- RECONCILIATION slice_update_op_kernel: mechanism_line_launches_per_pass=217.750000000; mechanism_line_gpu_ms_per_pass=1.095889583; clean_launches_per_pass=63.000000000; clean_gpu_ms_per_pass=0.693110778; launch_ratio=3.456349206.
- RECONCILIATION_STATUS=CLOSED; the unpack mechanism figure 24.583333 launches/pass is not compared with the clean class figure 1 launch/pass as though they shared a denominator. No family is priced from the mechanism-line population.

## Disposition

- FUNDING_CONDITION_MET=YES; Cloudy RULING 4333 funds one staging build when the page is ruled: fold copy_g_byval, copy_gg_byval, copy_s, and slice_update_op_kernel into their matrix consumers; require identity/bit-exactness first against a same-wheel control; prove the prefill route stays DEQUANT with route counters; print the footprint; print the base clause. Estimated build 179 s plus about 25 s paired run.
- THIS_TURN=zero card; no build, no paired run, no speed claim. Await Cloudy ruling on this R221 page.
- LEDGER=PR #14 remains open at ff7bb258; decode, anchors, and vLLM unchanged. R222 is a separate file-only scrub at 179bf5d3.
