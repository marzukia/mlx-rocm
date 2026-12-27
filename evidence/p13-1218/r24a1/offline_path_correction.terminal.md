# ROUND 24 terminal

Provenance: tool_md5=1ae3c7de5ce06acf969cfc2ffe615a7f; analyze_md5=20ca9fd70847f87d7dc7f367eb6e8682; flagfile_md5=d671a0cee1edbd6e3c4f79e594760ac2; wheel_so_md5=7f741814096164ab1883328c11882965; profiler_md5=132cb6a860aa84f0457251da97f6aa73; prompt_md5=ebcf931fa66a1a86b4c1e444d4fd968c. Configuration overrides=none.
Machine time: start=08:28:29; done=08:28:42; seconds=13.
WALL PAIR: plain_median_ms=154.631; profile_median_ms=163.192; accepted_ms=154.119; floor_ms=20.26; reproduction=True.
SHA PAIR: match=True; prompt_sha_match=True.
PROFILER: status=PARTITION; csv_rows=19815; selected_kernel_rows=17040. The support banner is in session.log.
COVERAGE: ratio=0.8801015972729187; band=0.85-1.0; status=PARTITION.
PLAIN_REPS walls_ms=[146.22289594262838, 149.04161891900003, 150.78946901485324, 155.88235692121089, 166.8209198396653, 162.64014691114426, 154.63085798546672, 152.74400706402957, 154.85730580985546].
PROFILE_REPS walls_ms=[165.78980814665556, 175.55874702520669, 161.9364849757403, 163.33921998739243, 163.1918209604919, 162.56527602672577, 162.3553680256009, 163.33842813037336, 162.71118097938597].
CLASS other gpu_ms=105.343 launches=6957 share_ratio=0.071140.
CLASS cache_write gpu_ms=31.649 launches=5754 share_ratio=0.021373.
CLASS matrix_quant gpu_ms=809.505 launches=3474 share_ratio=0.546673.
CLASS attention gpu_ms=356.746 launches=855 share_ratio=0.240916.
CLASS attention_cache_write gpu_ms=388.394 launches=6609 share_ratio=0.262289.
KERNEL Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x64x64_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB1_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS1_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA8_GRVWB8_GSUAMB_GLS0_HPLR0_ISA1201_ICIW0_IU1_K1_LDSTI0_LBSPPA256_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA16_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVW8_LWPMn1_MIAV1_MIWT2_2_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB4_ONLL0_PAP0_PGL0_PGR1_PLR1_PKA0_SGROB0_SIA3_SS0_SPO0_SRVW0_SSO0_SVW8_SK0_SKFTR0_SKFDPO0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UIOFGRO0_UPLRP0_USFGROn1_USI0_VSn1_VWA2_VWB2_WSGRA0_WSGRB0_WS32_WG32_4_1 launches=1125 gpu_ms=617.375 share_ratio=0.416924.
KERNEL void mlx::core::rocm::kernel_sdpa_flash_wmma<hip_bfloat16, true, 128, 64, 64>(hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, float*, mlx::core::rocm::FAWmmaParams) launches=279 gpu_ms=347.981 share_ratio=0.234997.
KERNEL void mlx::core::rocm::qmv_wide_kernel<hip_bfloat16, hip_bfloat16, 64, 8>(hip_bfloat16 const*, unsigned char const*, hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, int, int, int, bool) launches=2304 gpu_ms=119.962 share_ratio=0.081013.
KERNEL void mlx::core::rocm::gemv_single<float, 16, 16>(float const*, float const*, float*, int, int) launches=18 gpu_ms=71.831 share_ratio=0.048509.
KERNEL void mlx::core::rocm::copy_g_byval<hip_bfloat16, hip_bfloat16, long>(hip_bfloat16 const*, hip_bfloat16*, long, mlx::core::rocm::hip_array<int, 10>, mlx::core::rocm::hip_array<long, 10>, int) launches=846 gpu_ms=36.836 share_ratio=0.024876.
KERNEL void mlx::core::rocm::CV2ISigmoidADV2IBroadcastACEV2IBroadcastCAFV2IMultiplyDEGV2IBroadcastFBHV2IBroadcastBFIV2OMultiplyGH_VV_V2V2_6142509188972423790_strided<2, unsigned int, 16>(hip_bfloat16 const*, hip::std::array<long long, 2>, hip_bfloat16 const*, hip::std::array<long long, 2>, hip_bfloat16*, hip::std::array<int, 2>, unsigned int) launches=279 gpu_ms=21.672 share_ratio=0.014636.
KERNEL void mlx::core::rocm::rms_norm_kernel<hip_bfloat16, 256, 4>(hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, float, unsigned int, long) launches=1737 gpu_ms=19.494 share_ratio=0.013164.
KERNEL void mlx::core::rocm::binary_vv<mlx::core::rocm::Add, hip_bfloat16, hip_bfloat16, unsigned int, 4>(hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, unsigned int) launches=1710 gpu_ms=13.665 share_ratio=0.009228.
KERNEL void mlx::core::rocm::copy_gg_byval<hip_bfloat16, hip_bfloat16, long>(hip_bfloat16 const*, hip_bfloat16*, long, mlx::core::rocm::hip_array<int, 10>, mlx::core::rocm::hip_array<long, 10>, mlx::core::rocm::hip_array<long, 10>, int) launches=1728 gpu_ms=12.928 share_ratio=0.008730.
KERNEL void mlx::core::rocm::slice_update_op_kernel<hip_bfloat16, long, mlx::core::rocm::Multiply, false, false, true, 4>(hip_bfloat16 const*, hip_bfloat16*, long, mlx::core::rocm::hip_array<int, 10>, mlx::core::rocm::hip_array<long, 10>, int, mlx::core::rocm::hip_array<long, 10>, long) launches=1719 gpu_ms=9.208 share_ratio=0.006218.
KERNEL void mlx::core::rocm::kernel_sdpav_1pass<hip_bfloat16, false, 128>(hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, hip_bfloat16 const*, mlx::core::rocm::AttnParams) launches=576 gpu_ms=8.765 share_ratio=0.005919.
KERNEL void mlx::core::rocm::rope_freqs<hip_bfloat16, false, true>(hip_bfloat16 const*, hip_bfloat16*, int const*, float const*, float, float, mlx::core::rocm::hip_array<long, 3>, mlx::core::rocm::hip_array<long, 3>, long, int, HIP_vector_type<unsigned int, 3u>, long) launches=1719 gpu_ms=8.419 share_ratio=0.005685.
KERNEL void mlx::core::rocm::copy_v<hip_bfloat16, hip_bfloat16, unsigned int, 4>(hip_bfloat16 const*, hip_bfloat16*, unsigned int) launches=1632 gpu_ms=7.034 share_ratio=0.004750.
KERNEL void mlx::core::rocm::CV2ISigmoidADV2IBroadcastACEV2IBroadcastCAFV2IMultiplyDEGV2IBroadcastFBHV2IBroadcastBFIV2OMultiplyGH_VV_V2V2_6142509188972423790_contiguous<unsigned int, 16>(hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, unsigned int) launches=576 gpu_ms=2.652 share_ratio=0.001791.
KERNEL void mlx::core::rocm::logsumexp_kernel<float, float, 256, 4>(float const*, float*, int) launches=18 gpu_ms=2.293 share_ratio=0.001549.
KERNEL void mlx::core::rocm::copy_s<hip_bfloat16, hip_bfloat16, unsigned int, 4>(hip_bfloat16 const*, hip_bfloat16*, unsigned int) launches=576 gpu_ms=2.148 share_ratio=0.001450.
KERNEL void mlx::core::rocm::affine_dequantize_packed_kernel<hip_bfloat16, 8>(unsigned char const*, hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, unsigned long, int) launches=27 gpu_ms=0.336 share_ratio=0.000227.
KERNEL void mlx::core::rocm::gather_rows_kernel<hip_bfloat16, int>(hip_bfloat16 const*, int const*, hip_bfloat16*, long, unsigned int, int) launches=54 gpu_ms=0.181 share_ratio=0.000123.
KERNEL __amd_rocclr_copyBuffer launches=18 gpu_ms=0.127 share_ratio=0.000086.
KERNEL void mlx::core::rocm::gather_rows_kernel<unsigned int, int>(unsigned int const*, int const*, unsigned int*, long, unsigned int, int) launches=27 gpu_ms=0.121 share_ratio=0.000082.
KERNEL void mlx::core::rocm::arg_reduce_partial<float, mlx::core::rocm::ArgMax<float>, 256>(float const*, float*, unsigned int*, unsigned long, mlx::core::rocm::hip_array<int, 10>, mlx::core::rocm::hip_array<long, 10>, int, long, int, int) launches=18 gpu_ms=0.098 share_ratio=0.000066.
KERNEL void mlx::core::rocm::binary_vs<mlx::core::rocm::Subtract, float, float, unsigned int, 4>(float const*, float const*, float*, unsigned int) launches=18 gpu_ms=0.055 share_ratio=0.000037.
KERNEL void mlx::core::rocm::arg_reduce_final<float, mlx::core::rocm::ArgMax<float>, 256>(float const*, unsigned int const*, unsigned int*, mlx::core::rocm::hip_array<int, 10>, mlx::core::rocm::hip_array<long, 10>, int, unsigned long, int) launches=18 gpu_ms=0.033 share_ratio=0.000022.
KERNEL void mlx::core::rocm::copy_v<hip_bfloat16, float, unsigned int, 4>(hip_bfloat16 const*, float*, unsigned int) launches=18 gpu_ms=0.029 share_ratio=0.000019.
No PR, no battery, and no mistral re-run.
