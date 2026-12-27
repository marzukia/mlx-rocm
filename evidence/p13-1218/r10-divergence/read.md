# R10 divergence read — no card

STATUS: FILE_READ_COMPLETE; ONE_REPAIR_SITE_NAMED; NO_SPEED_SENTENCE.

Cloudy's R9 ruling establishes deterministic arithmetic divergence: both arms emit stream 3cb65cad and the 8-token identity stream adc48af7, while the last-position score digest moves from db90f032 to 4c0fa92f. The words do not change. The key128 headwind is occupancy: 24576 B / 2 blocks / 253 registers versus 16384 B / 4 blocks / 177 registers.

DIVERGENCE SITE: `mlx/backend/rocm/flash_attention_wmma.hip:177-190` aliases `V_global` to `S_global`. The KEY128 path computes the full 128-column S tile before the half loop at `:353-359`. The first chunk's V load at `:528-537` then overwrites the shared S storage before the second chunk's P conversion at `:500-510` and PV accumulate at `:546-560`. The second chunk therefore reads overwritten/stale shared columns. The half loop does perform online-softmax and rescale per 64-column chunk, so Cloudy's outer-tile rescale hypothesis is not the site supported by this code read.

DISCRIMINATING PREDICTION: R11 will give KEY128 a separate V scratch allocation while leaving the online-softmax, rescale, and PV chunk order unchanged. That edit restores db90f032. R11 is exactly one repair attempt at this named site, build + admission only. No third repair without Cloudy. If it is not bit-exact, the bigger-key-tile member is a BUILT NEGATIVE.

RECORD ITEM: TMPDIR=/var/tmp is now part of the build launcher itself, not a per-run flag. Build attempt 1's 30 s disk-quota failure remains banked as spent.
