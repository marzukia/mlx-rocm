// Shared kernel definition (included inside namespace rocm by both
// affine_quantize.hip and qmm.hip - the qmm.hip prefill auto-selection
// benchmark launches it directly, which requires the definition in that TU).
// in qdequant.hpp).
template <typename T, int BITS>
__global__ void affine_dequantize_packed_kernel(
    const uint8_t* __restrict__ input,
    const T* __restrict__ scales,
    const T* __restrict__ biases,
    T* __restrict__ output,
    size_t size,
    int group_size) {
  constexpr int pack_factor = 8 / BITS;

  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t oindex = idx * pack_factor;

  if (oindex >= size) {
    return;
  }

  size_t gindex = oindex / group_size;
  float scale = static_cast<float>(scales[gindex]);
  float bias = biases ? static_cast<float>(biases[gindex]) : 0.0f;

  uint8_t val = input[idx];

  // Manual unroll with explicit scalar stores — avoids LLVM 23 codegen bug
  // on RDNA 3.5 that corrupted #pragma unroll vectorized stores.
  for (int i = 0; i < pack_factor; ++i) {
    if (oindex + i >= size)
      break;
    uint8_t d;
    if constexpr (BITS == 2) {
      d = (val >> (BITS * i)) & 0x03;
    } else if constexpr (BITS == 4) {
      d = (val >> (BITS * i)) & 0x0f;
    } else if constexpr (BITS == 8) {
      d = val;
    }
    output[oindex + i] = static_cast<T>(scale * static_cast<float>(d) + bias);
  }
}
