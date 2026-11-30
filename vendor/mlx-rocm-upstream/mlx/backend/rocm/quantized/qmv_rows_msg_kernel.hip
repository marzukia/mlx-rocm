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
//   acc[16] + xn[32] + ws[4] + v4[8] (transient; the t1281 codegen-safe
//   ws form replaced the wn[8] 32-element decode array) + pointers/
//   addresses (~20) ~= 104 VGPRs -> full occupancy headroom;
//   192-thread block = 6 waves, 0 LDS, 8 wave slots per CU.
//
// Dispatch (qmm.hip, inside the wave32 wide_ok branch): 4/8-bit affine with
// bias, transposed, non-batched, M = 2..4, N >= 16384 (the large-N band;
// below it the per-row path wins on block count — lab data in the docs),
// K % 32 == 0, GROUP_SIZE in {32,64,128}, bf16/fp16 x, wave32. Opt-in:
// DEFAULT ON since W1-FIX 2026-11-10 (opt out: MLX_ROCM_QMV_ROWS=0);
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



// t34XX-L3 (wave-21 code review design; the L2 flat-hoist re-scope):
// streaming M<=4 verify QMV — the msg morphology with (a) the per-column
// 16B weight tile loaded ONCE per (c, k-tile) and shared across all M
// rows (the base re-loads the same tile once per m: 4x -> 1x), and (b)
// the NEXT k-tile's c-tiles software-pipelined into a register double
// buffer (the mr3_pref x-tile idiom, transposed to the weight stream):
// while the current k-tile's decode + FMA runs, the next k-tile's HBM
// loads are in flight.
//
// FMA invariance (the row-exact contract): per (m, c) the la chain is
// the SAME q-major / j-minor 32-FMA over the SAME decoded values — the
// same inline shift+mask+cvt chain (ws[4], the t1281 codegen-safe form),
// re-run per m exactly as the base (the tile BYTES are bit-identical to
// the base's per-(m,c) load: same address, same 16B; only the load time
// and the m-deduplication differ), same s / b scalar loads, same x-tile
// load + lx chain (base verbatim), same `acc[m][c] += s*la + b*lx`
// update, same 5-stage __shfl_down reduction, same T cast. Row r of the
// output equals quantized_matmul(x[r:r+1]) to rounding.
//
// Register cost: the base ~100 VGPRs (acc[16] + xn[32] + the ws/v4
// transients) plus the double buffer (2 x BN x 16B = 32 VGPRs) ~= 132 —
// still under the 256 VGPR/thread ceiling (the 2-wave/slot occupancy
// band of record; the mr3_pref 64-VGPR-buffer precedent compiles clean
// on this toolchain).
//
// Grid: (ceil(N / (WARPS_T*4)), 1); block: 32*WARPS_T. LDS: none.
// Dispatch (qmm.hip, the rows_ok branch): ONLY when
// MLX_ROCM_QMV_ROWS_STREAM=1 (DEFAULT OFF — the base rows_msg kernel
// runs verbatim when unset; the M = 2..4 band, N >= rows_min_n, K % 32
// == 0, 4/8-bit, bf16/f32/fp16 x are the base band, unchanged).
template <typename T, typename ScaleT, int GROUP_SIZE, int BITS,
          int WARPS_T = 6>
__global__ void __launch_bounds__(WARPS_T * 32)
qmv_rows_msg_stream_kernel(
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
  constexpr int ES = (int)sizeof(T);  // element bytes (2 f16/bf16, 4 f32)
  constexpr int EPU = 16 / ES;       // elements per 16B uint4 load
  constexpr int NLOAD = WPER * ES / 16;  // uint4 loads per row k-tile
  constexpr int STEP = 32 * WPER;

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

  // Double-buffered weight c-tiles (software pipeline across the k-loop;
  // the mr3_pref idiom, transposed to the weight stream).
  uint4 wcur[BN];
  uint4 wnext[BN];
#pragma unroll
  for (int c = 0; c < BN; ++c) {
    const int col = col0 + c;
    wcur[c] = (col >= N)
        ? make_uint4(0u, 0u, 0u, 0u)
        : *reinterpret_cast<const uint4*>(
              &w[static_cast<size_t>(col) * row_bytes +
                (static_cast<size_t>(lane) * WPER * BITS) / 8]);
  }
  for (int k = lane * WPER; k < K; k += STEP) {
    const int g = k / GROUP_SIZE;
    const bool have_next = (k + STEP) < K;
    // Issue the NEXT k-tile's c-tile loads now (they overlap the decode
    // + FMA work below); the FMA math itself is unchanged.
    if (have_next)
#pragma unroll
      for (int c = 0; c < BN; ++c) {
        const int col = col0 + c;
        wnext[c] = (col >= N)
            ? make_uint4(0u, 0u, 0u, 0u)
            : *reinterpret_cast<const uint4*>(
                  &w[static_cast<size_t>(col) * row_bytes +
                    (static_cast<size_t>(k + STEP) * BITS) / 8]);
      }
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
      for (int c = 0; c < BN; ++c) {
        const int col = col0 + c;
        if (col >= N)
          continue;
        const float s = load_scale_value<ScaleT, GROUP_SIZE, true>(
            scales[static_cast<size_t>(col) * ng + g]);
        const float b = has_bias
            ? static_cast<float>(biases[static_cast<size_t>(col) * ng + g])
            : 0.0f;
        // The 16B c-tile, shared across all M rows (the base's 4x
        // m-duplicated load deduplicated; same bytes, same inline
        // decode chain — ws[4], the t1281 codegen-safe form).
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wcur[c]);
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
        acc[m][c] += s * la + b * lx;
      }
    }
    if (!have_next)
      break;
#pragma unroll
    for (int c = 0; c < BN; ++c)
      wcur[c] = wnext[c];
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
