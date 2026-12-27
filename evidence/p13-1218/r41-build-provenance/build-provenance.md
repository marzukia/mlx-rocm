# R41 build provenance

The R41 measurement used two separately built libraries. The first build, 874711fc10fcac9c7cafbfee86ac9c91ce610a3a, produced libmlx.so MD5 cd6b3c8c93fe1ab93c11c80d1807f948. Its first attempt failed on the <BOX> /tmp quota; the retry used TMPDIR=<HOME>/tmp-r29/tmp and completed rc=0 at 2026-12-19T21:27:25Z.

The corrected build, 31b6741fec369e0e740138a47d4689c8bc979e2e, changes the R41 guard from Mrun == 420 to Mrun == 419 in qmm_prefill_use_wmma and in the dequant+rocBLAS condition. It also records the 420-token-prompt to M=419 prefill explanation in the source comment. The separate build completed rc=0 at 2026-12-19T21:34:13Z and produced libmlx.so MD5 948ec28b6eb0874422b52f65b7909d60. No arm ran on this library before the diff summary and MD5 were recorded.

The measurement probe source commit is 2662b54bfdc1a48a6fc081c4bb28ca926e8c8db8 with probe MD5 e56dbc962c4a42e8c3a533c33535039b. The original probe at 31474baeb1d848e31d4e7d2c7b8f1fc12294973c has MD5 f9a5255c1b96aaf91104744bb1bebe0c. The transient worktree probe copies are identified by these digests in each attempt terminal.

The product-form design flag remains: hard-coded Mrun branches are measurement probes only. A future PR must use a config/policy-driven route rather than another hard-coded shape branch.
