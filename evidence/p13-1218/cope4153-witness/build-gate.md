# R52 float16 cache-format build gate

- Status: NOT_RUN. The R52 witness result is DTYPE_STORY_DEAD and has been sent to Cloudy; no float16 cache-format build was started without the next build order.
- Standing hard gate from Cloudy's binding 00:45Z order: the build run must print cache_bytes_peak and model file size in bytes for both the before-arm and after-arm. The two arms must be byte-identical, in the 6,272,581,632 B cache class and 4,076,012,395 B model-file class, or the build fails the gate. Print the values; do not assert them.
- Current measured model file size for the lane-converted phi4 checkpoint is 4076012395 bytes. This is provenance for a future arm, not a before/after gate result.
- No cache_bytes_peak, before-arm, after-arm, build pass, or build failure is claimed here. No engine change, board, PR, or merge. Scopes 0.
