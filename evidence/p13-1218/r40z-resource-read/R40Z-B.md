# R40z-b pure-copy measurement

STATUS: measurement complete; Cloudy ruling pending; no percentage reported to the operator.

VEHICLE: `HIP_device_to_device_memcpy_async_with_host_readback`; candidate wheel loaded with MD5 `2b522f6e106cea5048dfedd5ddbd97c8`; no profiler; one contiguous 2 GiB array and 4 GiB read+write traffic; `copy_verified=true`.

MEASUREMENT: `wall_s=0.007712784`; `achieved_bandwidth_B_per_s=556863422598.1176`; reference card rate `1790000000000 B/s`; session `<HOME>/r40z-b-session6`; `rc=0`, `cap_s=120`, `cap_stopped=0`; `session.env` and `DONE` are present.

ATTENTION_FLOOR: scope is the full 32-layer prefill pass at `q=1x24x978x128`, `k/v=1x8x978x128`, causal. Assumptions are Q/K/V/O full-width BF16 weights read once per layer, BF16 Q/K/V/O activations, causal average eight key blocks per 64-row tile, no attention-matrix materialization, 24 query heads, 16 row tiles, and 32 layers. Components are weights `1610612736 B`, K/V `3221225472 B`, query `192282624 B`, and output `192282624 B`; minimum `5216403456 B`; floor at 1.79 TB/s `2.914191874860335 ms`. The packed-q8 alternative floor is `2.464300049162011 ms`.

PRE-REGISTERED READ: (b) applies because measured bandwidth is materially under 1.4 TB/s.

NULL ATTEMPTS: sessions 1-5 used MLX array assignment and were invalid nulls from buffer donation or lazy evaluation; they remain on Neon and are not used as bandwidth evidence. The final direct HIP run used distinct device allocations and host read-back inside the timed region.
