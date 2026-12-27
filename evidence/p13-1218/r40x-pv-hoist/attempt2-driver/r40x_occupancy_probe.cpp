#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: probe libmlx.so new_smem fatbin.bin\n");
    return 2;
  }
  void* handle = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
  if (!handle) {
    std::fprintf(stderr, "dlopen: %s\n", dlerror());
    return 3;
  }
  hipError_t error = hipSetDevice(0);
  if (error != hipSuccess)
    return 4;
  hipModule_t module = nullptr;
  error = hipModuleLoad(&module, argv[3]);
  std::printf(
      "MODULE_LOAD error=%d message=%s\n",
      static_cast<int>(error),
      hipGetErrorString(error));
  if (error != hipSuccess)
    return 5;
  const char* symbol = argc > 4
      ? argv[4]
      : "_ZN3mlx4core4rocm22kernel_sdpa_flash_wmmaI12hip_bfloat16Lb1ELi128ELi64ELi64EEEvPKT_S6_S6_PS4_PfNS1_12FAWmmaParamsE";
  void* function = dlsym(handle, symbol);
  if (!function) {
    std::fprintf(stderr, "dlsym: %s\n", dlerror());
    return 6;
  }
  hipFuncAttributes attributes{};
  error = hipFuncGetAttributes(&attributes, function);
  std::printf(
      "KERNEL_ATTRIBUTES num_regs=%d shared_size_bytes=%zu local_size_bytes=%zu max_threads_per_block=%d max_dynamic_shared_size_bytes=%d hip_error=%d message=%s\n",
      attributes.numRegs,
      attributes.sharedSizeBytes,
      attributes.localSizeBytes,
      attributes.maxThreadsPerBlock,
      attributes.maxDynamicSharedSizeBytes,
      static_cast<int>(error),
      hipGetErrorString(error));
  if (error != hipSuccess)
    return 7;
  const int new_smem = std::atoi(argv[2]);
  for (int pass = 0; pass < 2; ++pass) {
    const size_t smem = pass == 0 ? 60420 : static_cast<size_t>(new_smem);
    int blocks = -1;
    error = hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, function, 128, smem);
    std::printf(
        "OCCUPANCY config=%s smem_bytes=%zu blocks=%d hip_error=%d message=%s\n",
        pass == 0 ? "current" : "new",
        smem,
        blocks,
        static_cast<int>(error),
        hipGetErrorString(error));
    if (error != hipSuccess)
      return 8;
  }
  dlclose(handle);
  return 0;
}
