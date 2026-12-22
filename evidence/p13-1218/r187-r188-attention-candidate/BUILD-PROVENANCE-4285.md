# RULING 4285 build provenance

SOURCE_HEAD=1a939edcfeaee69ad7102d653fd9e8dc806983f8; DRIVER_RECORD_HEAD=0f91067af35b8ab2f9bb4d025f60ab398308a40c; LIBMLX_MD5=0c8bd99d481c7ba1e5c6afca919cf148.
The source change is GQA-derived head slots only; the recombine formula is unchanged. The first fresh build had MLX_BUILD_ROCM=OFF because the option was not in CMAKE_ARGS. The second had ROCm ON but could not find the rocwmma package configuration. The third used the prior successful cache prefix and completed installation in 239.054797 s.
CMAKE_ARGS=-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma; BUILD_TEMP=/var/tmp/r198-gqa-build-rocm2-1a939edc.
An incremental verification build returned rc=0 and preserved the same library MD5. A separate import of the built wheel returned rc=0 and printed the lane core module; nm shows the ROCm decode_arena_freeze_floor symbol defined. Build time is logged separately from card time. Git authorship is unchanged.
