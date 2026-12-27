# lpx17a1 manifest (md5; the manifest itself is excluded from verification)
# SCRUB-POST (labelled drift): the tracked .log copies are path-scrubbed (the operator home prefix -> <HOME>); the raw with paths stays on the box at /tmp/p132b/lpx17a1. The rocm-smi CSV parse in the ALLOC-BEFORE line is garbled (the CSV column layout) - the wheel exit [qmm-dcache-stats]/[rocm-alloc-stats] lines in the same logs carry the real allocator state (active_cache_peak 16487466488 B, cache_bytes_peak 8204058624 B, malloc_failures 4 on REF).
# ATTEMPT RECORD: phi4-mini REF arm rc=1 again - [malloc_async] HBM full at the warmup identity_run cache eval (50331648 B unallocatable; active_cache_peak 16.49 GB of 17.09 GB). The REF shape probe landed: logits (1,978,200064) = 782650368 B (782.7 MB). The FIX arm landed: (1,1,200064) = 800256 B (0.8 MB). The dot histograms (BEFORE eval) count: REF total_ops=879, FIX total_ops=880 (+1 slice node), Matmul+QuantizedMatmul=129 in both, no_launch_views=390 in both.
bb43f35153bf3584647df141ae16e943  lpx17a_phi4-mini_FIX.log
04ff2741989f6a26b3bafe0653ff95dc  lpx17a_phi4-mini_REF.log
54d71272664513061bea8356c5dad3d2  prefill_phi4-mini_FIX.dot
de7b360522b8a1f69bfbfaf4a9626858  prefill_phi4-mini_REF.dot
7fdf1eec655056944dbe5d62adb2b4ff  session.log
