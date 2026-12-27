R37 ROUND 3 STEP A (NO CARD)

Candidate library: <HOME>/r111-port-target-rocm4-20261222/mlx/lib/libmlx.so (md5 221c80a9910e288ee2664a44ab868b73).

addr2line -f -C -e <library> 0xafead6
  auto mlx::core::sdpa_flash_wmma(...)::{lambda(...)#1}::operator()<hip_bfloat16, std::integral_constant<bool, true>, std::integral_constant<int, 128> >(...)
  flash_attention_wmma.hip:?

addr2line -f -C -e <library> 0x18a7581
  mlx::core::fast::ScaledDotProductAttention::eval_gpu(...)
  :?

The shipped library has no usable line table for these addresses. Source and disassembly resolve the fault as follows:
- mlx/backend/rocm/flash_attention_wmma.hip:1146-1151 sizes scratch_floats to zero in the register-score path and leaves the array without a ROCm buffer.
- mlx/backend/rocm/kernel_utils.hpp:32-35 defines gpu_ptr and dereferences buf->host_dirty.
- mlx/backend/rocm/flash_attention_wmma.hip:1247 is the first launch argument expression: gpu_ptr<const DT>(v), gpu_ptr<DT>(o), lse_ptr, gpu_ptr<float>(scratch), p);
- Core frame #5 is the sdpa_flash_wmma launch lambda; rcx=0 at the instruction mov (%rcx),%r14. Frames #6/#7 are sdpa_flash_wmma and ScaledDotProductAttention::eval_gpu.

ONE-LINE REPAIR: guard the zero-size case by computing scratch_ptr only when scratch_floats > 0 and passing that pointer at the six launch sites.

Applied as commit 9ef251253ffb42bd22033c41cfca1efd49fdd78e on candidate/r111-register-resident-port and the bare mirror. No STEP B build or arms have run since this STEP A report.
Evidence: <HOME>/r37-round2-20261222/ (step-a-addr2line.txt, gdb-core.txt, stdout.log, stderr.log, apport-unpacked/CoreDump).
