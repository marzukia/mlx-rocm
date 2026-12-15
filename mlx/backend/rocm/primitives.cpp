// Copyright © 2025 Apple Inc.

#include "mlx/distributed/primitives.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/allocator.h"

namespace mlx::core {

// Defined in gated_delta_update.hip (in namespace mlx::core, not rocm/fast).
bool supports_gdn_fused(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    Stream s);
void gdn_fused(
    const array& q,
    const array& k,
    const array& v,
    const array& g,
    const array& beta,
    const array& state_in,
    array& out,
    array& state_out,
    Stream s);

#define NO_GPU_MULTI(func)                                             \
  void func::eval_gpu(                                                 \
      const std::vector<array>& inputs, std::vector<array>& outputs) { \
    throw std::runtime_error(#func " has no ROCm implementation.");    \
  }

#define NO_GPU_USE_FALLBACK(func)     \
  bool func::use_fallback(Stream s) { \
    return true;                      \
  }                                   \
  NO_GPU_MULTI(func)

#define NO_GPU(func)                                                  \
  void func::eval_gpu(const std::vector<array>& inputs, array& out) { \
    throw std::runtime_error(#func " has no ROCm implementation.");   \
  }

// Note: Convolution is now implemented in conv/conv.cpp
// Note: GatherMM is now implemented in matmul.cpp
// Note: QuantizedMatmul is now implemented in quantized/qmm.hip
// Note: GatherQMM is now implemented in quantized/qmm.hip

NO_GPU(BlockMaskedMM)
NO_GPU(FFT)
NO_GPU(Hadamard)
NO_GPU_MULTI(LUF)
NO_GPU_MULTI(QRF)
NO_GPU(QQMatmul)
// SegmentedMM implemented in matmul.cpp
NO_GPU_MULTI(SVD)
NO_GPU(Inverse)
NO_GPU(Cholesky)
NO_GPU_MULTI(Eig)
NO_GPU_MULTI(Eigh)

// Note: The following are now implemented in their respective files:
// - Load: load.cpp
// - CustomKernel: custom_kernel.cpp
// - ScaledDotProductAttention: scaled_dot_product_attention.cpp
// - ScaledDotProductAttentionVJP: scaled_dot_product_attention.cpp
// - Quantize: quantized/quantized.cpp
// - AffineQuantize: quantized/quantized.cpp
// - ConvertFP8: quantized/quantized.cpp
// - AllGather, AllReduce, ReduceScatter, Send, Recv: distributed.hip
// - Convolution: conv/conv.cpp

namespace fast {

// Fused ROCm gated-delta kernel: shape-generic in Hk/Hv (gqa), Dk=Dv=128,
// chunk size 32, f16/bf16/f32 inputs, no mask. Otherwise take the graph
// fallback in fast.cpp (backend-agnostic, works on ROCm).
bool GatedDeltaUpdate::use_fallback(
    const int Hk,
    const int Dk,
    const int Hv,
    const int Dv,
    const bool has_mask,
    Stream s) {
  if (has_mask) {
    return true;
  }
  if (s.device != Device::gpu) {
    return true;
  }
  if (Dk != 128 || Dv != 128) {
    return true;
  }
  if (Hk <= 0 || Hv <= 0 || Hv % Hk != 0) {
    return true;
  }
  return false;
}

void GatedDeltaUpdate::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& encoder = rocm::get_command_encoder(s);

  auto q = inputs[0];
  auto k = inputs[1];
  auto v = inputs[2];
  auto g = inputs[3];
  auto beta = inputs[4];
  auto h0 = inputs[5];

  auto& out = outputs[0];
  auto& hf = outputs[1];

  out.set_data(mlx::core::rocm::malloc_async(out.nbytes(), encoder));
  hf.set_data(mlx::core::rocm::malloc_async(hf.nbytes(), encoder));

  // Ensure row-contiguous inputs (the kernel assumes contiguous layouts).
  auto qc = q.flags().row_contiguous ? q : contiguous_copy_gpu(q, s);
  auto kc = k.flags().row_contiguous ? k : contiguous_copy_gpu(k, s);
  auto vc = v.flags().row_contiguous ? v : contiguous_copy_gpu(v, s);
  auto gc = g.flags().row_contiguous ? g : contiguous_copy_gpu(g, s);
  auto bc = beta.flags().row_contiguous ? beta : contiguous_copy_gpu(beta, s);
  auto hc = h0.flags().row_contiguous ? h0 : contiguous_copy_gpu(h0, s);
  for (auto& a :
       {qc, kc, vc, gc, bc, hc}) {
    encoder.add_temporary(a);
  }

  gdn_fused(qc, kc, vc, gc, bc, hc, out, hf, s);
}

} // namespace fast

} // namespace mlx::core
