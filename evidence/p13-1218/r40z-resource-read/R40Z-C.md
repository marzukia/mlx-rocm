# R40z-c size and stream sweep

STATUS: measurement complete; Cloudy ruling pending.

CARD_PROVENANCE: source=HIP_device_get_attribute; attribute_ids=[59,60]; memory_bus_width_bits=256; memory_clock_rate_khz=1258000; memory_clock_mhz=1258.0; rocminfo memory fields unavailable; rocm-smi or amd-smi unavailable.

POINT 1GiB: array_bytes=1073741824; transferred_bytes_read_plus_write=2147483648; wall_s=0.004013089; achieved_bandwidth_B_per_s=535119866018.4212; copy_verified=true; streams=1.

POINT 2GiB: array_bytes=2147483648; transferred_bytes_read_plus_write=4294967296; wall_s=0.007702705; achieved_bandwidth_B_per_s=557592079146.222; copy_verified=true; streams=1.

POINT 8GiB fallback: the two-allocation attempt returned OOM. One 8 GiB allocation used two 4 GiB copies; array_bytes=8589934592; copy_payload_bytes=8589934592; transferred_bytes_read_plus_write=17179869184; wall_s=0.030611821; achieved_bandwidth_B_per_s=561216831367.2029; copy_verified=true; streams=1.

POINT dual stream: two independent 2 GiB copies; array_bytes=4294967296; transferred_bytes_read_plus_write=8589934592; wall_s=0.015162199; achieved_bandwidth_B_per_s=566536199135.7587; copy_verified=true; streams=2.

PRE-REGISTERED READ: (a) applies because the rates are flat within about 10 percent across sizes and streams; 0.56 TB/s stands as achievable here, and the traffic class is funded by Cloudy's pre-registration pending his ruling.

SESSIONS: attempt 1 `<HOME>/r40z-c-session` preserved the 8 GiB OOM and returned rc=2; attempt 2 `<HOME>/r40z-c-session2` returned rc=0. Both have session.env and DONE; cap_s=120 and cap_stopped=0.
