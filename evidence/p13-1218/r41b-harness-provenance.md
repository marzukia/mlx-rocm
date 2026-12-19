# R41b harness provenance

The harness-only commit is 70ff5ebf63fc3f860d12f5c9c569b8edd96f700d. Its probe MD5 is 028b15d0c7ae70d85161bc50e5701bbb. The engine libraries were not rebuilt: cold uses 874711fc10fcac9c7cafbfee86ac9c91ce610a3a with libmlx.so MD5 cd6b3c8c93fe1ab93c11c80d1807f948; routed uses 31b6741fec369e0e740138a47d4689c8bc979e2e with MD5 948ec28b6eb0874422b52f65b7909d60.

The quantification driver ran two subprocesses sequentially under one GPU lock, with the same prompt, ten reps, three discarded warmups, R41_STOP_ON_OUTPUT_GATE=0, and R41_SAVE_LOGITS=1. The divergence driver used the same probe and libraries with R41_MAX_TOKENS=128 and one measured rep per state. Each attempt terminal records its own START/DONE, probe digest, library digest, and rc.
