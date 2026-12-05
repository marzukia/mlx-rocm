// t1253: multi-row verify QMV — the MTPLX "msg" morphology ported from
// Apple Metal (mtplx verify_kernels) to gfx1201/HIP.
//
// Metal -> HIP mapping (full doc: docs/qmv-rows-msg.md):
//   Metal simdgroup (32 threads, SIMD32)  -> HIP wave32 (32-thread wave)
//   Metal threadgroup (6 simdgroups)      -> HIP workgroup (6 waves, 192 threads)
//   threadgroup memory / barriers         -> NONE: the msg morphology carries
//                                           no shared memory and no barriers;
//                                           each wave is fully independent
//   pack-interleaved 32-bit weight loads  -> uint4 (128-bit) loads, lane-strided
//
// Morphology:
//   * Grid (ceil(N / 24), 1); block 192 threads = 6 waves. Each wave owns
//     BN = 4 consecutive output columns; the block covers 24 columns. The
//     waves share nothing — they ride in one workgroup purely to give the
//     scheduler fewer, heavier units (the reference's own note).
//   * Each wave computes ALL M rows (M <= 4) in an explicit MAXM x BN
//     accumulator array (16 accumulators at M = 4, under the 24-
//     accumulator/thread register ceiling recorded in the reference).
//   * Full-K reduction, lane-strided: k = lane*WPER stepping 32*WPER, with
//     128-bit (uint4 = 32 nibbles) pack-interleaved weight loads — 512 B
//     coalesced per wave-instruction (the load-bearing coalescing note).
//   * Each 4/8-bit weight tile (32 / 16 values) is decoded ONCE per
//     (column, k-tile) and MAC'd against ALL M rows: the weight stream is
//     read exactly once regardless of M (M = 4 costs one pass + activation
//     overhead, not four passes).
//   * Scales/biases: per-column scalar loads per k-tile (L1-served, exactly
//     as in the per-row qmv_wide path).
//   * x (M x K; 32 KB bf16 at M = 4, K = 4096) is read with 128-bit vector
//     loads per (row, k-tile); the buffer is L2-resident across blocks.
//
// Row-exact contract (oMLX row_exact_qmv; t1253 steal #2): the per-row
// arithmetic transcribes the one-row qmv_wide_kernel traversal verbatim —
// per (row m, k-tile): la = 0; lx = 0; for q: for j: la += xn[j] *
// wn[q*V + j] (same q-major, j-minor FMA order, same int->float
// conversions, same `acc += s*la + b*lx` update), then the same 5-stage
// __shfl_down reduction and the same T cast. Only the weight decode is
// shared across rows (bit-identical values: same shift+mask+cvt chain), so
// row r of the output equals quantized_matmul(x[r:r+1]) bit for bit while
// each weight block is decoded once. Test: one-row reference diff (RUN
// card, probe 2). When !has_bias, b == 0.0f and 0.0f * (finite lx chain)
// == 0.0f == the unaccumulated lx of the per-row kernel — bit-identical
// in both cases (same argument as the run-852 LX hoist).
//
// Register estimate (RDNA4 / gfx1201, 256 VGPR per thread):
//   acc[16] + xn[32] + wn[8] + v4[4] (transient) + pointers/addresses (~20)
//   ~= 100 VGPRs -> full occupancy headroom; 192-thread block = 6 waves,
//   0 LDS, 8 wave slots per CU.
//
// Dispatch (qmm.hip, inside the wave32 wide_ok branch): 4/8-bit affine with
// bias, transposed, non-batched, M = 2..4, N >= 16384 (the large-N band;
// below it the per-row path wins on block count — lab data in the docs),
// K % 32 == 0, GROUP_SIZE in {32,64,128}, bf16/fp16 x, wave32. Opt-in:
// MLX_ROCM_QMV_ROWS=1 (DEFAULT OFF — zero behavior change when unset);
// band floor: MLX_ROCM_QMV_ROWS_MIN_N (default 16384). M = 1 (eager
// decode) and M = 5..8 keep the per-row qmv_wide path.
namespace mlx::core::rocm {

// F3-M4X (VARIANT B, block split, per RCA-r1 section 3.8 candidate):
// WARPS_T = workgroup wave count (6 = the 192-thread / 24-col block of
// record; 3 = the 96-thread / 12-col split, launched at M = 4 under
// MLX_ROCM_M4PREF to relieve the 16-accumulator register-pressure /
// scheduler candidate at the lm_head shape). Per-wave math is
// unchanged (each wave owns BN = 4 columns and all M rows; per-row FMA
// order unchanged), so the row-exact contract is preserved.
template <typename T, typename ScaleT, int GROUP_SIZE, int BITS,
          int WARPS_T = 6>
__global__ void __launch_bounds__(WARPS_T * 32)
qmv_rows_msg_kernel(
    const T* __restrict__ x,           // [M, K]
    const uint8_t* __restrict__ w,     // [N, K*BITS/8] packed
    const ScaleT* __restrict__ scales, // [N, K/GROUP_SIZE]
    const ScaleT* __restrict__ biases, // [N, K/GROUP_SIZE] or nullptr
    T* __restrict__ out,               // [M, N]
    int M,
    int N,
    int K,
    bool has_bias) {
  constexpr int MAXM = 4;
  constexpr int BN = 4;
  constexpr int WARPS = WARPS_T;
  constexpr int WPER = 128 / BITS;   // 32 (4-bit) / 16 (8-bit)
  constexpr int V = 32 / BITS;       // values per 32-bit word (8 / 4)
  constexpr int NVEC = WPER / 8;     // 16B loads per row k-tile (4 / 2)
  constexpr int ES = (int)sizeof(T);  // element bytes (2 f16/bf16, 4 f32)
  constexpr int EPU = 16 / ES;       // elements per 16B uint4 load
  constexpr int NLOAD = WPER * ES / 16;  // uint4 loads per row k-tile

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int col0 = blockIdx.x * (WARPS * BN) + wid * BN;

  const int ng = (K + GROUP_SIZE - 1) / GROUP_SIZE;
  const int row_bytes = (K * BITS) / 8;

  float acc[MAXM][BN];
#pragma unroll
  for (int m = 0; m < MAXM; ++m)
#pragma unroll
    for (int c = 0; c < BN; ++c)
      acc[m][c] = 0.0f;

  for (int k = lane * WPER; k < K; k += 32 * WPER) {
    const int g = k / GROUP_SIZE;
    // Row-major: the row's x-tile is loaded ONCE per k-tile and MAC'd
    // against all BN columns (shared x, same values as the per-row scalar
    // reads; FMA order preserved — see the row-exact note above).
    for (int m = 0; m < MAXM; ++m) {
      if (m >= M)
        break;
      float xn[WPER];
      {
        const T* xp = &x[static_cast<size_t>(m) * K + k];
        // Type-generic x-tile load: NLOAD 16B uint4 loads covering WPER
        // elements of any 2/4-byte T (f16/bf16: 8 elems/load; f32: 4).
        // 2-byte path is bit-identical to the original (EPU=8, NLOAD=WPER/8).
        uint4 v4[8];
#pragma unroll
        for (int q = 0; q < NLOAD; ++q)
          v4[q] = *reinterpret_cast<const uint4*>(xp + q * EPU);
        const T* px = reinterpret_cast<const T*>(v4);
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          xn[j] = static_cast<float>(px[j]);
      }
      // Per-row x-chunk sum: the qmv_wide_kernel lx chain (q-major,
      // j-minor, same values). F3-M4X audit fix: accumulated ONLY when
      // has_bias, mirroring the per-row kernel verbatim — the per-row
      // kernel never accumulates lx when !has_bias, and 0.0f * a
      // non-finite x sum is NaN while the per-row 0.0f * 0.0f is +0.0f
      // (the one source-level row inexactness found in the audit;
      // bit-identical to the previous code for all finite inputs).
      float lx = 0.0f;
      if (has_bias) {
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          lx += xn[j];
      }
      for (int c = 0; c < BN; ++c) {
        const int col = col0 + c;
        if (col >= N)
          continue;
        const float s = load_scale_value<ScaleT, GROUP_SIZE, true>(
            scales[static_cast<size_t>(col) * ng + g]);
        const float b = has_bias
            ? static_cast<float>(biases[static_cast<size_t>(col) * ng + g])
            : 0.0f;
        // 128-bit pack-interleaved weight load (coalescing is load-bearing:
        // adjacent lanes read adjacent 16B chunks).
        const uint4 wv = *reinterpret_cast<const uint4*>(
            &w[static_cast<size_t>(col) * row_bytes + (k * BITS) / 8]);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv);
        // Weight words: keep the four 32-bit pack-interleaved words in a
        // 4-element array (ws) instead of a 32-element decoded float
        // array (wn[V]), and run the identical shift+mask+cvt chain
        // inline in the MAC loop. The decoded values are bit-identical
        // to a standalone decode (same int->float conversion, same order)
        // and the FMA order is unchanged (q-major, j-minor). The 4-element
        // form is required to dodge a codegen defect in the ROCm 10.0 /
        // clang 23.0.0rocm7.14 toolchain: the 32-element wn[V] array in
        // this position qnan-poisons the acc initialization and deletes
        // the entire k-loop body (all 18 instantiations compile to a no-op
        // storing qnan). Probe matrix (t1281): 1-word/8-value and
        // 2-word/16-value decode arrays survive at -O3; the 32-element
        // 4-word form degenerates regardless of 16B vs 4B weight load
        // and regardless of whether xn is an array or scalar loads.
        uint32_t ws[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          ws[q] = wp[q];
        // Per-row math: the qmv_wide_kernel inner loop, verbatim order
        // (inline decode == same cvt chain as the shared decode; FMA
        // order q-major, j-minor, identical values).
        float la = 0.0f;
        if constexpr (BITS == 4) {
#pragma unroll
          for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int j = 0; j < 8; ++j)
              la += xn[q * 8 + j] * static_cast<float>((ws[q] >> (4 * j)) & 0xF);
        } else {
#pragma unroll
          for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int j = 0; j < 4; ++j)
              la += xn[q * 4 + j] * static_cast<float>((ws[q] >> (8 * j)) & 0xFF);
        }
        acc[m][c] += s * la + b * lx;
      }
    }
  }
  // Same 5-stage shfl_down reduction + T cast as the per-row kernel.
  for (int m = 0; m < MAXM; ++m) {
    if (m >= M)
      break;
    for (int c = 0; c < BN; ++c) {
      const int col = col0 + c;
      if (col >= N)
        continue;
      float a = acc[m][c];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        a += __shfl_down(a, o);
      if (lane == 0)
        out[static_cast<size_t>(m) * N + col] = static_cast<T>(a);
    }
  }
}


// t1334: decode-hoist M<=4 verify QMV — same msg morphology / row-exact
// contract as qmv_rows_msg_kernel, but the per-column 4/8-bit weight tile
// is decoded ONCE per (column, k-tile) and shared across all M rows
// (column-outer, row-inner). The base kernel re-decodes the weight tile
// once per (row, column) — 4x redundant across rows; here the decode is
// ~3x the FMA, so hoisting removes ~3/4 of the weight-decode ALU. The
// x-tile is re-read per column (M=4: 4x, L2-resident, 32 KB buffer);
// the decode is the load-bearing ALU save. Row-exact: per-row math is the
// same q-major/j-minor FMA order over the same decoded values, so output
// row r == quantized_matmul(x[r:r+1]) to rounding. OPT-IN ONLY:
// MLX_ROCM_QMV_ROWS_HOIST=1 (DEFAULT OFF; base kernel unchanged when unset).
template <typename T, typename ScaleT, int GROUP_SIZE, int BITS>
__global__ void __launch_bounds__(192)
qmv_rows_msg_hoist_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ w,
    const ScaleT* __restrict__ scales,
    const ScaleT* __restrict__ biases,
    T* __restrict__ out,
    int M, int N, int K, bool has_bias) {
  constexpr int MAXM = 4;
  constexpr int BN = 4;
  constexpr int WARPS = 6;
  constexpr int WPER = 128 / BITS;
  constexpr int EPU = 16 / (int)sizeof(T);
  constexpr int NLOAD = WPER * (int)sizeof(T) / 16;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int col0 = blockIdx.x * (WARPS * BN) + wid * BN;
  const int ng = (K + GROUP_SIZE - 1) / GROUP_SIZE;
  const int row_bytes = (K * BITS) / 8;
  float acc[MAXM][BN];
#pragma unroll
  for (int m = 0; m < MAXM; ++m)
#pragma unroll
    for (int c = 0; c < BN; ++c)
      acc[m][c] = 0.0f;
  for (int k = lane * WPER; k < K; k += 32 * WPER) {
    const int g = k / GROUP_SIZE;
    for (int c = 0; c < BN; ++c) {
      const int col = col0 + c;
      if (col >= N)
        continue;
      const float s = load_scale_value<ScaleT, GROUP_SIZE, true>(
          scales[static_cast<size_t>(col) * ng + g]);
      const float b = has_bias
          ? static_cast<float>(biases[static_cast<size_t>(col) * ng + g])
          : 0.0f;
      const uint4 wv = *reinterpret_cast<const uint4*>(
          &w[static_cast<size_t>(col) * row_bytes + (k * BITS) / 8]);
      const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv);
      // Decode this column's weight tile ONCE (shared across all rows).
      // 32-element decoded array: the same int->float cvt chain the base
      // kernel runs inline, materialized here so the per-row FMA does 32
      // FMA with no cvt (the ~3x-decode ALU save).
      float wdec[WPER];
      if constexpr (BITS == 4) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
          for (int j = 0; j < 8; ++j)
            wdec[q * 8 + j] = static_cast<float>((wp[q] >> (4 * j)) & 0xF);
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            wdec[q * 4 + j] = static_cast<float>((wp[q] >> (8 * j)) & 0xFF);
      }
#pragma unroll
      for (int m = 0; m < MAXM; ++m) {
        if (m >= M)
          break;
        float xn[WPER];
        {
          const T* xp = &x[static_cast<size_t>(m) * K + k];
          uint4 v4[8];
#pragma unroll
          for (int q = 0; q < NLOAD; ++q)
            v4[q] = *reinterpret_cast<const uint4*>(xp + q * EPU);
          const T* px = reinterpret_cast<const T*>(v4);
#pragma unroll
          for (int j = 0; j < WPER; ++j)
            xn[j] = static_cast<float>(px[j]);
        }
        float lx = 0.0f;
        if (has_bias) {
#pragma unroll
          for (int j = 0; j < WPER; ++j)
            lx += xn[j];
        }
        float la = 0.0f;
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          la += xn[j] * wdec[j];
        acc[m][c] += s * la + b * lx;
      }
    }
  }
  for (int m = 0; m < MAXM; ++m) {
    if (m >= M)
      break;
    for (int c = 0; c < BN; ++c) {
      const int col = col0 + c;
      if (col >= N)
        continue;
      float a = acc[m][c];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        a += __shfl_down(a, o);
      if (lane == 0)
        out[static_cast<size_t>(m) * N + col] = static_cast<T>(a);
    }
  }
}


// M4U (op goal 12-04, 27B decode card 1, budget-authorized rebuild leg):
// the base msg morphology with weight-tile software prefetch. The base
// k-loop runs 5 sequential k-iterations at K = 5120 (the 17408 GDN decode
// shape) at ~15% of HBM peak = the MLP gap: each iteration issues four 16B
// weight loads, decodes, MACs, then the next iteration issues the next four
// (the load latency serializes on the MAC). This variant issues the NEXT
// k-tile's four 16B weight loads (+ next scales/biases) at the top of the
// body, before the current tile's decode+MAC, doubling the in-flight DRAM
// loads per iteration. The x-tile handling, the per-(row, col, k-tile) math
// (q-major/j-minor FMA order, the inline shift+mask+cvt decode chain, the
// `acc += s*la + b*lx` update in ascending-k order), and the 5-stage
// shfl_down reduction are the base kernel verbatim, so the row-exact
// contract holds: output row r == quantized_matmul(x[r:r+1]) bit for bit
// (same argument as the t1334 hoist audit: shared values, same order).
// M = 4 (the decode verify shape), 4-bit affine, K % 32 == 0. OPT-IN:
// MLX_ROCM_QMV_ROWS_M4U=1 (DEFAULT OFF — the base kernel runs verbatim,
// zero behavior change when unset).
template <typename T, typename ScaleT, int GROUP_SIZE, int BITS>
__global__ void __launch_bounds__(192)
qmv_rows_msg_m4u_kernel(
    const T* __restrict__ x,           // [M, K]
    const uint8_t* __restrict__ w,     // [N, K*BITS/8] packed
    const ScaleT* __restrict__ scales, // [N, K/GROUP_SIZE]
    const ScaleT* __restrict__ biases, // [N, K/GROUP_SIZE] or nullptr
    T* __restrict__ out,               // [M, N]
    int M,
    int N,
    int K,
    bool has_bias) {
  constexpr int MAXM = 4;
  constexpr int BN = 4;
  constexpr int WARPS = 6;
  constexpr int WPER = 128 / BITS;   // 32 (4-bit)
  constexpr int EPU = 16 / (int)sizeof(T);
  constexpr int NLOAD = WPER * (int)sizeof(T) / 16;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int col0 = blockIdx.x * (WARPS * BN) + wid * BN;
  const int ng = (K + GROUP_SIZE - 1) / GROUP_SIZE;
  const int row_bytes = (K * BITS) / 8;
  const int kstep = 32 * WPER;
  float acc[MAXM][BN];
#pragma unroll
  for (int m = 0; m < MAXM; ++m)
#pragma unroll
    for (int c = 0; c < BN; ++c)
      acc[m][c] = 0.0f;
  // Current-tile state (the first k-tile's weight words + scales/biases).
  uint4 wv_c[BN];
  float s_c[BN], b_c[BN];
  {
    const int k0 = lane * WPER;
    const int g0 = k0 / GROUP_SIZE;
#pragma unroll
    for (int c = 0; c < BN; ++c) {
      const int col = col0 + c;
      if (col >= N)
        continue;
      s_c[c] = load_scale_value<ScaleT, GROUP_SIZE, true>(
          scales[static_cast<size_t>(col) * ng + g0]);
      b_c[c] = has_bias ? static_cast<float>(biases[static_cast<size_t>(col) * ng + g0]) : 0.0f;
      wv_c[c] = *reinterpret_cast<const uint4*>(
          &w[static_cast<size_t>(col) * row_bytes + (k0 * BITS) / 8]);
    }
  }
  for (int k = lane * WPER; k < K; k += kstep) {
    // Issue the NEXT k-tile's weight loads before this tile's MAC (the
    // doubled MLP). The loads are independent of the current-tile MAC.
    uint4 nwv[BN];
    float ns[BN], nb[BN];
    const int kn = k + kstep;
    if (kn < K) {
      const int gn = kn / GROUP_SIZE;
#pragma unroll
      for (int c = 0; c < BN; ++c) {
        const int col = col0 + c;
        if (col >= N)
          continue;
        ns[c] = load_scale_value<ScaleT, GROUP_SIZE, true>(
            scales[static_cast<size_t>(col) * ng + gn]);
        nb[c] = has_bias ? static_cast<float>(biases[static_cast<size_t>(col) * ng + gn]) : 0.0f;
        nwv[c] = *reinterpret_cast<const uint4*>(
            &w[static_cast<size_t>(col) * row_bytes + (kn * BITS) / 8]);
      }
    }
    // x-tile + MAC: the base body verbatim, over the current tile.
    for (int m = 0; m < MAXM; ++m) {
      if (m >= M)
        break;
      float xn[WPER];
      {
        const T* xp = &x[static_cast<size_t>(m) * K + k];
        uint4 v4[8];
#pragma unroll
        for (int q = 0; q < NLOAD; ++q)
          v4[q] = *reinterpret_cast<const uint4*>(xp + q * EPU);
        const T* px = reinterpret_cast<const T*>(v4);
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          xn[j] = static_cast<float>(px[j]);
      }
      float lx = 0.0f;
      if (has_bias) {
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          lx += xn[j];
      }
#pragma unroll
      for (int c = 0; c < BN; ++c) {
        const int col = col0 + c;
        if (col >= N)
          continue;
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv_c[c]);
        uint32_t ws[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          ws[q] = wp[q];
        float la = 0.0f;
        if constexpr (BITS == 4) {
#pragma unroll
          for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int j = 0; j < 8; ++j)
              la += xn[q * 8 + j] * static_cast<float>((ws[q] >> (4 * j)) & 0xF);
        } else {
#pragma unroll
          for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int j = 0; j < 4; ++j)
              la += xn[q * 4 + j] * static_cast<float>((ws[q] >> (8 * j)) & 0xFF);
        }
        acc[m][c] += s_c[c] * la + b_c[c] * lx;
      }
    }
    // Advance the prefetch into the current state (guarded: the last
    // iteration's next-tile values are unused).
    if (kn < K) {
#pragma unroll
      for (int c = 0; c < BN; ++c) {
        wv_c[c] = nwv[c];
        s_c[c] = ns[c];
        b_c[c] = nb[c];
      }
    }
  }
  // Same 5-stage shfl_down reduction + T cast as the base kernel.
  for (int m = 0; m < MAXM; ++m) {
    if (m >= M)
      break;
#pragma unroll
    for (int c = 0; c < BN; ++c) {
      const int col = col0 + c;
      if (col >= N)
        continue;
      float a = acc[m][c];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        a += __shfl_down(a, o);
      if (lane == 0)
        out[static_cast<size_t>(m) * N + col] = static_cast<T>(a);
    }
  }
}


// M4W64 (op goal 12-04, rebuild leg variant 2, per the 09:4xZ ruling):
// the base msg morphology with the 2x-16B-load K chunk and NO hoisted
// state (the variant-1 m4u failure mode - the pre-loop wv_c/s_c/b_c
// arrays + conditional advance - avoided). Each loop iteration merges
// TWO base k-iterations for the lane: the lane's two chunks (kA = the
// base iteration 2p chunk, kB = the base iteration 2p+1 chunk, 2048 K
// values apart) are loaded as two independent 16B weight loads per
// column BEFORE the MAC, doubling the in-flight DRAM loads per body.
// The per-lane GROUP ASSIGNMENT is the base kernel's verbatim: lane l
// handles base groups {32p+l, 32(p+1)+l, ...} in the base's ascending
// order, each group a separate `acc += s*la + b*lx` update (the same
// two updates the base runs as its two sequential k-iterations), so the
// per-lane partial sums - and the final 5-stage shfl tree - are
// bit-identical to the base kernel: the rows_msg trajectory is preserved
// (the 2e1ae0f1 identity class is the contract gate, not just t/s).
// K % (2*32*WPER) != 0 tail = one base iteration, the base body
// verbatim. M = 4 (the decode verify shape), 4-bit, K % 32 == 0.
// OPT-IN: MLX_ROCM_QMV_ROWS_M4W64=1 (DEFAULT OFF - base kernel
// verbatim when unset).
template <typename T, typename ScaleT, int GROUP_SIZE, int BITS>
__global__ void __launch_bounds__(192)
qmv_rows_msg_m4w64_kernel(
    const T* __restrict__ x,           // [M, K]
    const uint8_t* __restrict__ w,     // [N, K*BITS/8] packed
    const ScaleT* __restrict__ scales, // [N, K/GROUP_SIZE]
    const ScaleT* __restrict__ biases, // [N, K/GROUP_SIZE] or nullptr
    T* __restrict__ out,               // [M, N]
    int M,
    int N,
    int K,
    bool has_bias) {
  constexpr int MAXM = 4;
  constexpr int BN = 4;
  constexpr int WARPS = 6;
  constexpr int WPER = 128 / BITS;   // 32 (the base chunk)
  constexpr int EPU = 16 / (int)sizeof(T);
  constexpr int NLOAD = WPER * (int)sizeof(T) / 16;  // 2 (bf16)
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int col0 = blockIdx.x * (WARPS * BN) + wid * BN;
  const int ng = (K + GROUP_SIZE - 1) / GROUP_SIZE;
  const int row_bytes = (K * BITS) / 8;
  const int kstep = 32 * WPER;          // 1024 (the base iteration stride)
  const int kpairs = K / (2 * kstep);   // full base-iteration pairs
  float acc[MAXM][BN];
#pragma unroll
  for (int m = 0; m < MAXM; ++m)
#pragma unroll
    for (int c = 0; c < BN; ++c)
      acc[m][c] = 0.0f;
  for (int p = 0; p < kpairs; ++p) {
    // The pair's two base iterations: kA = base 2p, kB = base 2p+1.
    // Both chunks' weight loads (+ scales/biases) are issued BEFORE the
    // MAC (the doubled in-flight DRAM loads; no hoisted loop state -
    // the loads live in this body and are consumed in this body).
    const int kA = (2 * p) * kstep + lane * WPER;
    const int kB = (2 * p + 1) * kstep + lane * WPER;
    uint4 wA[BN], wB[BN];
    float sA[BN], bA[BN], sB[BN], bB[BN];
#pragma unroll
    for (int c = 0; c < BN; ++c) {
      const int col = col0 + c;
      if (col >= N)
        continue;
      const int gA = kA / GROUP_SIZE;
      const int gB = kB / GROUP_SIZE;
      sA[c] = load_scale_value<ScaleT, GROUP_SIZE, true>(
          scales[static_cast<size_t>(col) * ng + gA]);
      bA[c] = has_bias ? static_cast<float>(biases[static_cast<size_t>(col) * ng + gA]) : 0.0f;
      sB[c] = load_scale_value<ScaleT, GROUP_SIZE, true>(
          scales[static_cast<size_t>(col) * ng + gB]);
      bB[c] = has_bias ? static_cast<float>(biases[static_cast<size_t>(col) * ng + gB]) : 0.0f;
      wA[c] = *reinterpret_cast<const uint4*>(
          &w[static_cast<size_t>(col) * row_bytes + (kA * BITS) / 8]);
      wB[c] = *reinterpret_cast<const uint4*>(
          &w[static_cast<size_t>(col) * row_bytes + (kB * BITS) / 8]);
    }
    for (int m = 0; m < MAXM; ++m) {
      if (m >= M)
        break;
      // Chunk A: the base body over kA (x load, cvt, lx, MAC).
      {
        float xn[WPER];
        const T* xp = &x[static_cast<size_t>(m) * K + kA];
        uint4 v4[8];
#pragma unroll
        for (int q = 0; q < NLOAD; ++q)
          v4[q] = *reinterpret_cast<const uint4*>(xp + q * EPU);
        const T* px = reinterpret_cast<const T*>(v4);
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          xn[j] = static_cast<float>(px[j]);
        float lx = 0.0f;
        if (has_bias) {
#pragma unroll
          for (int j = 0; j < WPER; ++j)
            lx += xn[j];
        }
#pragma unroll
        for (int c = 0; c < BN; ++c) {
          const int col = col0 + c;
          if (col >= N)
            continue;
          const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wA[c]);
          uint32_t ws[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            ws[q] = wp[q];
          float la = 0.0f;
          if constexpr (BITS == 4) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int j = 0; j < 8; ++j)
                la += xn[q * 8 + j] * static_cast<float>((ws[q] >> (4 * j)) & 0xF);
          } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int j = 0; j < 4; ++j)
                la += xn[q * 4 + j] * static_cast<float>((ws[q] >> (8 * j)) & 0xFF);
          }
          acc[m][c] += sA[c] * la + bA[c] * lx;
        }
      }
      // Chunk B: the base body over kB - the second acc update the base
      // kernel runs as its next sequential k-iteration.
      {
        float xn[WPER];
        const T* xp = &x[static_cast<size_t>(m) * K + kB];
        uint4 v4[8];
#pragma unroll
        for (int q = 0; q < NLOAD; ++q)
          v4[q] = *reinterpret_cast<const uint4*>(xp + q * EPU);
        const T* px = reinterpret_cast<const T*>(v4);
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          xn[j] = static_cast<float>(px[j]);
        float lx = 0.0f;
        if (has_bias) {
#pragma unroll
          for (int j = 0; j < WPER; ++j)
            lx += xn[j];
        }
#pragma unroll
        for (int c = 0; c < BN; ++c) {
          const int col = col0 + c;
          if (col >= N)
            continue;
          const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wB[c]);
          uint32_t ws[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            ws[q] = wp[q];
          float la = 0.0f;
          if constexpr (BITS == 4) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int j = 0; j < 8; ++j)
                la += xn[q * 8 + j] * static_cast<float>((ws[q] >> (4 * j)) & 0xF);
          } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int j = 0; j < 4; ++j)
                la += xn[q * 4 + j] * static_cast<float>((ws[q] >> (8 * j)) & 0xFF);
          }
          acc[m][c] += sB[c] * la + bB[c] * lx;
        }
      }
    }
  }
  // Tail: the leftover single base iteration (K % (2*kstep) != 0), the
  // base body verbatim.
  {
    const int kT = (2 * kpairs) * kstep + lane * WPER;
    if (kT < K) {
      const int gT = kT / GROUP_SIZE;
      uint4 wT[BN];
      float sT[BN], bT[BN];
#pragma unroll
      for (int c = 0; c < BN; ++c) {
        const int col = col0 + c;
        if (col >= N)
          continue;
        sT[c] = load_scale_value<ScaleT, GROUP_SIZE, true>(
            scales[static_cast<size_t>(col) * ng + gT]);
        bT[c] = has_bias ? static_cast<float>(biases[static_cast<size_t>(col) * ng + gT]) : 0.0f;
        wT[c] = *reinterpret_cast<const uint4*>(
            &w[static_cast<size_t>(col) * row_bytes + (kT * BITS) / 8]);
      }
      for (int m = 0; m < MAXM; ++m) {
        if (m >= M)
          break;
        float xn[WPER];
        const T* xp = &x[static_cast<size_t>(m) * K + kT];
        uint4 v4[8];
#pragma unroll
        for (int q = 0; q < NLOAD; ++q)
          v4[q] = *reinterpret_cast<const uint4*>(xp + q * EPU);
        const T* px = reinterpret_cast<const T*>(v4);
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          xn[j] = static_cast<float>(px[j]);
        float lx = 0.0f;
        if (has_bias) {
#pragma unroll
          for (int j = 0; j < WPER; ++j)
            lx += xn[j];
        }
#pragma unroll
        for (int c = 0; c < BN; ++c) {
          const int col = col0 + c;
          if (col >= N)
            continue;
          const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wT[c]);
          uint32_t ws[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            ws[q] = wp[q];
          float la = 0.0f;
          if constexpr (BITS == 4) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int j = 0; j < 8; ++j)
                la += xn[q * 8 + j] * static_cast<float>((ws[q] >> (4 * j)) & 0xF);
          } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int j = 0; j < 4; ++j)
                la += xn[q * 4 + j] * static_cast<float>((ws[q] >> (8 * j)) & 0xFF);
          }
          acc[m][c] += sT[c] * la + bT[c] * lx;
        }
      }
    }
  }
  // Same 5-stage shfl_down reduction + T cast as the base kernel.
  for (int m = 0; m < MAXM; ++m) {
    if (m >= M)
      break;
#pragma unroll
    for (int c = 0; c < BN; ++c) {
      const int col = col0 + c;
      if (col >= N)
        continue;
      float a = acc[m][c];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        a += __shfl_down(a, o);
      if (lane == 0)
        out[static_cast<size_t>(m) * N + col] = static_cast<T>(a);
    }
  }
}


// M4BN8 (op goal 12-04, rebuild leg variant 3 = the ordered in-build
// fallback after the WPER=64 M4W64 flat): the 8-cols-per-wave wave-width
// variant of the base rows_msg kernel. Base structure verbatim: no hoisted
// state, no k-pair merge - the same lane-strided k-loop (k = lane*WPER,
// stepping 32*WPER), the same per-(row,col,k-chunk) FMA order, the same
// per-lane partial sums, the same 5-stage shfl tree. Each wave owns
// BN = 8 consecutive output columns instead of 4 (the 192-thread block =
// 6 waves covers 48 cols; grid (N+47)/48). Per-column math is bit-identical
// to the base kernel - the column->wave mapping differs, the arithmetic
// does not: the 2e1ae0f1 rows_msg trajectory is the contract gate. The
// bet: doubled in-flight 16B weight loads per wave-iteration (8 cols vs
// 4) at unchanged x-tile reuse; acc 16->32 VGPR/lane (base ~=100 ->
// ~=116-124, under the gfx1201 2-wave/SIMD limit, occupancy unchanged).
// M = 4, 4-bit, K%32==0 (the rows_ok band, N>=16384). OPT-IN:
// MLX_ROCM_QMV_ROWS_M4BN8=1 (DEFAULT OFF - base kernel verbatim when unset).
template <typename T, typename ScaleT, int GROUP_SIZE, int BITS>
__global__ void __launch_bounds__(192)
qmv_rows_msg_m4bn8_kernel(
    const T* __restrict__ x,           // [M, K]
    const uint8_t* __restrict__ w,     // [N, K*BITS/8] packed
    const ScaleT* __restrict__ scales, // [N, K/GROUP_SIZE]
    const ScaleT* __restrict__ biases, // [N, K/GROUP_SIZE] or nullptr
    T* __restrict__ out,               // [M, N]
    int M,
    int N,
    int K,
    bool has_bias) {
  constexpr int MAXM = 4;
  constexpr int BN = 8;
  constexpr int WARPS = 6;
  constexpr int WPER = 128 / BITS;   // 32 (4-bit) / 16 (8-bit)
  constexpr int V = 32 / BITS;       // values per 32-bit word (8 / 4)
  constexpr int NVEC = WPER / 8;     // 16B loads per row k-tile (4 / 2)
  constexpr int ES = (int)sizeof(T);  // element bytes (2 f16/bf16, 4 f32)
  constexpr int EPU = 16 / ES;       // elements per 16B uint4 load
  constexpr int NLOAD = WPER * ES / 16;  // uint4 loads per row k-tile

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int col0 = blockIdx.x * (WARPS * BN) + wid * BN;

  const int ng = (K + GROUP_SIZE - 1) / GROUP_SIZE;
  const int row_bytes = (K * BITS) / 8;

  float acc[MAXM][BN];
#pragma unroll
  for (int m = 0; m < MAXM; ++m)
#pragma unroll
    for (int c = 0; c < BN; ++c)
      acc[m][c] = 0.0f;

  for (int k = lane * WPER; k < K; k += 32 * WPER) {
    const int g = k / GROUP_SIZE;
    // Row-major: the row's x-tile is loaded ONCE per k-tile and MAC'd
    // against all BN columns (shared x, same values as the per-row scalar
    // reads; FMA order preserved — see the row-exact note above).
    for (int m = 0; m < MAXM; ++m) {
      if (m >= M)
        break;
      float xn[WPER];
      {
        const T* xp = &x[static_cast<size_t>(m) * K + k];
        // Type-generic x-tile load: NLOAD 16B uint4 loads covering WPER
        // elements of any 2/4-byte T (f16/bf16: 8 elems/load; f32: 4).
        // 2-byte path is bit-identical to the original (EPU=8, NLOAD=WPER/8).
        uint4 v4[8];
#pragma unroll
        for (int q = 0; q < NLOAD; ++q)
          v4[q] = *reinterpret_cast<const uint4*>(xp + q * EPU);
        const T* px = reinterpret_cast<const T*>(v4);
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          xn[j] = static_cast<float>(px[j]);
      }
      // Per-row x-chunk sum: the qmv_wide_kernel lx chain (q-major,
      // j-minor, same values). F3-M4X audit fix: accumulated ONLY when
      // has_bias, mirroring the per-row kernel verbatim — the per-row
      // kernel never accumulates lx when !has_bias, and 0.0f * a
      // non-finite x sum is NaN while the per-row 0.0f * 0.0f is +0.0f
      // (the one source-level row inexactness found in the audit;
      // bit-identical to the previous code for all finite inputs).
      float lx = 0.0f;
      if (has_bias) {
#pragma unroll
        for (int j = 0; j < WPER; ++j)
          lx += xn[j];
      }
      for (int c = 0; c < BN; ++c) {
        const int col = col0 + c;
        if (col >= N)
          continue;
        const float s = load_scale_value<ScaleT, GROUP_SIZE, true>(
            scales[static_cast<size_t>(col) * ng + g]);
        const float b = has_bias
            ? static_cast<float>(biases[static_cast<size_t>(col) * ng + g])
            : 0.0f;
        // 128-bit pack-interleaved weight load (coalescing is load-bearing:
        // adjacent lanes read adjacent 16B chunks).
        const uint4 wv = *reinterpret_cast<const uint4*>(
            &w[static_cast<size_t>(col) * row_bytes + (k * BITS) / 8]);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv);
        // Weight words: keep the four 32-bit pack-interleaved words in a
        // 4-element array (ws) instead of a 32-element decoded float
        // array (wn[V]), and run the identical shift+mask+cvt chain
        // inline in the MAC loop. The decoded values are bit-identical
        // to a standalone decode (same int->float conversion, same order)
        // and the FMA order is unchanged (q-major, j-minor). The 4-element
        // form is required to dodge a codegen defect in the ROCm 10.0 /
        // clang 23.0.0rocm7.14 toolchain: the 32-element wn[V] array in
        // this position qnan-poisons the acc initialization and deletes
        // the entire k-loop body (all 18 instantiations compile to a no-op
        // storing qnan). Probe matrix (t1281): 1-word/8-value and
        // 2-word/16-value decode arrays survive at -O3; the 32-element
        // 4-word form degenerates regardless of 16B vs 4B weight load
        // and regardless of whether xn is an array or scalar loads.
        uint32_t ws[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          ws[q] = wp[q];
        // Per-row math: the qmv_wide_kernel inner loop, verbatim order
        // (inline decode == same cvt chain as the shared decode; FMA
        // order q-major, j-minor, identical values).
        float la = 0.0f;
        if constexpr (BITS == 4) {
#pragma unroll
          for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int j = 0; j < 8; ++j)
              la += xn[q * 8 + j] * static_cast<float>((ws[q] >> (4 * j)) & 0xF);
        } else {
#pragma unroll
          for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int j = 0; j < 4; ++j)
              la += xn[q * 4 + j] * static_cast<float>((ws[q] >> (8 * j)) & 0xFF);
        }
        acc[m][c] += s * la + b * lx;
      }
    }
  }
  // Same 5-stage shfl_down reduction + T cast as the per-row kernel.
  for (int m = 0; m < MAXM; ++m) {
    if (m >= M)
      break;
    for (int c = 0; c < BN; ++c) {
      const int col = col0 + c;
      if (col >= N)
        continue;
      float a = acc[m][c];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        a += __shfl_down(a, o);
      if (lane == 0)
        out[static_cast<size_t>(m) * N + col] = static_cast<T>(a);
    }
  }
}
} // namespace mlx::core::rocm
