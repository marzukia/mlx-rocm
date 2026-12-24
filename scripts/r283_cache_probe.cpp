#define private public
#include "mlx/backend/rocm/allocator.h"
#undef private
#include "mlx/memory.h"
#include <cstdint>

extern "C" void r283_cache_snapshot(std::uint64_t* out) {
  auto& base = mlx::core::allocator::allocator();
  auto& allocator = static_cast<mlx::core::rocm::RocmAllocator&>(base);
  out[0] = allocator.buffer_cache_.buffer_pool_.size();
  out[1] = allocator.buffer_cache_.cache_size();
  out[2] = mlx::core::get_active_memory();
  out[3] = mlx::core::get_cache_memory();
}
