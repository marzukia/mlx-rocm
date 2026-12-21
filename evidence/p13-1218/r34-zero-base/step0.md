# R34 STEP 0

copy_s is not a synchronizing runtime memcpy. `copy_contiguous.hip:20` reads `in[0]` for every output, `:83-90` selects the kernel and calls `encoder.add_kernel_node`, and `copy.hip:132-136` only dispatches to `copy_contiguous`. The eager path uses `hipLaunchKernel` at `device.cpp:550-570`, while the graph path adds a kernel node at `:596-666`; `device.h:445-480` handles graph-split fallback. Therefore the 19.812344 us/launch outlier is a host/graph-launch stall candidate, not evidence of a device-side synchronize inside `copy_s`; the exact host stall is not trace-annotated.

The checkout of `mlx/backend/rocm/flash_attention_wmma.hip` from `4b7792718429bc4ef74401b2fe5d59f95b37df39` completed with rc=0. Relative to the current HEAD, the worktree diff names only that one file and reports 3 insertions and 73 deletions; `git diff --check` reports no errors. After the host-only memset addition, the diff from `4b77927` for that file is seven insertions only.
