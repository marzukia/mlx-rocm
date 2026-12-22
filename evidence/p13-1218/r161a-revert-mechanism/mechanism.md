# R161a revert mechanism

STATUS=R161A_SOURCE_READ_COMPLETE GPU_RUN=false BUILD=false PRODUCT_CHANGE=NONE VLLM=UNTOUCHED ANCHOR=UNCHANGED.
MECHANISM=WIDTH_CONTRACT_MISMATCH. The restored host selects dw_max=64 while the non-re-tile device template still defaults BLOCK_DW=128; the launch does not override that template parameter.
RESCALE=restored lines 414-424 multiply register fragments with scale_reg[local_row]; PR lines 387-434 use the LDS store/scale/reload path with scalar scale_reg.
SOFTMAX=both sources retain cooperative wave-32 online softmax and l_reg=old_l*scale_old+local_sum; no source-level reorder is claimed.
BARRIER=both sources contain the named rescale fence and rocwmma::synchronize_workgroup; a missing barrier is not the named cause.
NUMERIC_EVIDENCE=PR emits eight distinct tokens; restored emits [705,5130,258,279] repeated. Different logit positions=200064; mean_abs_logit_delta=15.525927; max_abs_logit_delta=41.062904357910156.
PREDICTION=R161b will produce eight distinct reference tokens and REPEATS=no; a four-token reference cycle would support shared behaviour.

## Restored host and launch quotes

```hip
  const char* r159_env = std::getenv("MLX_ROCM_R159");
  const bool r159 = !retile && r159_env && r159_env[0] == '1' && r159_env[1] == '\0';
  p.r159 = r159 ? 1 : 0;
  const int grid_bm = retile ? 32 : BM;
  const int grid_bn = retile ? 32 : BN;
  const int dw_max = retile ? 64 : (r159 ? 64 : 128);
  dim3 grid(H, (qL + grid_bm - 1) / grid_bm, B);
  // One full hardware wavefront per 16-row M-tile: 64 lanes on CDNA (MFMA),
  // 32 on RDNA (WMMA). rocWMMA maps the 16x16x16 fragment op onto the whole
  // wavefront, so the launched block width must track the device warp size.
  dim3 block((grid_bm / WT) * d.warp_size());

  // Q and K/P use unpadded LDS tiles. The global scratch holds S and V only.
  int smem = retile ? sdpa_flash_wmma_smem_retile(D, grid_bm, grid_bn, dw_max)
                    : sdpa_flash_wmma_smem(D, BM, BN, dw_max);
  const int DW = D < dw_max ? D : dw_max;
  auto launch = [&](auto type_tag, auto causal_tag, auto dim_tag) {
    using DT = decltype(type_tag);
    constexpr bool C = decltype(causal_tag)::value;
    constexpr int DD = decltype(dim_tag)::value;
    print_occupancy(reinterpret_cast<const void*>(&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>), block.x, smem);
    enc.add_kernel_node_ex(
        &rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>,
        grid, block, static_cast<uint32_t>(smem),
        gpu_ptr<const DT>(q), gpu_ptr<const DT>(k),
        gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
```

## Restored rescale quote

```hip
    if (do_rescale && params.r159) {
      // R159: scale each accumulator element in its register fragment. The
      // lane/element mapping is the banked R136 mapping; multiplication order
      // per element is unchanged and no O accumulator tile enters LDS.
      for (int d = 0; d < D_TILES; d++) {
        for (int e = 0; e < o_acc[d].num_elements; e++) {
          const int local_row = (lane < 16) ? e : 8 + e;
          o_acc[d].x[e] *= scale_reg[local_row];
        }
      }
    }
```

## PR host quote

```hip
  constexpr int BM = 64, BN = 64;
  constexpr int WT = 16;
  dim3 grid(H, (qL + BM - 1) / BM, B);
  // One full hardware wavefront per 16-row M-tile: 64 lanes on CDNA (MFMA),
  // 32 on RDNA (WMMA). rocWMMA maps the 16x16x16 fragment op onto the whole
  // wavefront, so the launched block width must track the device warp size.
  dim3 block((BM / WT) * d.warp_size());

  // Q and K/P use unpadded LDS tiles. The global scratch holds S and V only.
  int smem = sdpa_flash_wmma_smem(D);
  const int DW = D < 128 ? D : 128;
  const size_t score_floats = (size_t)BM * BN;
  const size_t v_floats = ((size_t)BN * DW * sizeof(uint16_t) + sizeof(float) - 1) / sizeof(float);
```
