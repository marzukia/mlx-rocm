# ROUND 26 attempt 1 failure bank

The CPU extraction passed and produced four classes with digest d0095c751a868b1d452bdfbe1b91d050db3cb17f2208ef869998d042592438be. The full 125-matmul replay failed on its first large shape with HSA_STATUS_ERROR_MEMORY_FAULT and a VGPU hang; timeout returned 124 after 300 seconds. No read was published. The proposed instrument fix is to replay the deduplicated four-class list once per rep, preserving the shape digest, wheel, dtypes, and no-per-call-sync policy, pending Cloudy's ruling.
