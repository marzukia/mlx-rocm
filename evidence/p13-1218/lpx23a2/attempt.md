# ROUND 23 attempt 2 record

Attempt label: 2; own START stamp 08:05:34; original session label attempt=1 corrected by Cloudy cope-check 4120 at 08:52Z.

Attempt 2 used the disclosed bounded configuration: reference `--ctx-size 2048 -cram 512` and our `MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=2147483648`. The reference server loaded with a 2048-token context and the MLX model loaded successfully. Our eight-token full-sequence gate matched the pin exactly. The first reference request then failed the pre-registered prompt-length gate: the server returned `prompt_n=975`, not the required 978. No timed pair ran. The runner returned rc=1. The tracked copies are path-clean; the pre-scrub raws remain on the lane box.
