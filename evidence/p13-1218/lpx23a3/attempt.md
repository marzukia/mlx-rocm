# ROUND 23 attempt 3 record

Attempt 3 used the exact 978 application token IDs in the reference prompt array and the disclosed bounded configuration. Both reference warmups returned `prompt_n=978`; our eight-token full-sequence gate matched the pin exactly. The first timed MLX rep then failed with `[malloc_async] Unable to allocate 50331648 bytes (HBM full after cache reclaim)`. No timed pair completed. The runner returned rc=1. The tracked copies are path-clean; the pre-scrub raws remain on the lane box.

Machine time from the three session logs: attempt 1 = 08:04:13 to 08:04:23, 10 s, rc=1; attempt 2 = 08:05:34 to 08:05:45, 11 s, rc=1; attempt 3 = 08:12:17 to 08:12:27, 10 s, rc=1. Total spent = 31 s. All three failures count as spent; no paired measurement is claimed.

Attempt 3 allocator evidence: `active_cache_peak=11899422984`, `malloc_failures=4`, with reference `ctx_size=2048`, `cache_ram_mib=512`, and our `dcache_cap=2147483648` recorded in the session log.
