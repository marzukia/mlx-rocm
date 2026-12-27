# R249 graded-protocol result

Status: GATE_FAIL. The single attempt stopped at B2 with rc=2 after an HBM-full allocation at rep 8; elapsed 12.951518308836967 s. No retry and no graded wall were produced.

## Arm evidence

- Arm: B2-control-window-A-phi4-mini; rc 2; start 2026-12-23T11:11:49Z; done 2026-12-23T11:11:56Z.
- Wheel md5: 637ff91e27b1ed966bec41335bd6e674; driver md5: 827fc065c4d507d7549af16a45b98846; runner md5: a000331642195c939c6a850417ff4fb9; algorithm ids: ["54c20100000000000000000000000000"].
- Median: NOT_RUN; spread: NOT_RUN; outlier count: 0; phase-closure median: 0.049924361519515514 ms.
- Death: [{"allocation_bytes": 32014336, "error": "RuntimeError: [malloc_async] Unable to allocate 32014336 bytes (HBM full after cache reclaim).", "face": "phi4-mini", "rep": 8}].
- Lock: /var/tmp/gpu.lock.1; pre-arm occupants and settled free-memory samples are preserved in attempt1/session.log.

## Per-repetition records

- rep 0 cold=true region=A wall_ms=769.9544690549374 prompt_build_ms=693.9227229449898 first_decode_enqueue_ms=52.39560082554817 first_token_sync_ms=21.27917413599789 closure_residual_ms=2.356971148401499 cache_peak=6272581632 effective_cap=6272581632 hits=0 inserts=125 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517.
- rep 1 cold=false region=A wall_ms=159.54801300540566 prompt_build_ms=144.90385982207954 first_decode_enqueue_ms=2.279906067997217 first_token_sync_ms=12.307049008086324 closure_residual_ms=0.05719810724258423 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517.
- rep 2 cold=false region=A wall_ms=148.95580988377333 prompt_build_ms=133.57825903221965 first_decode_enqueue_ms=2.4813469499349594 first_token_sync_ms=12.843433069065213 closure_residual_ms=0.0527708325535059 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517.
- rep 3 cold=false region=A wall_ms=140.25094103999436 prompt_build_ms=125.66636991687119 first_decode_enqueue_ms=2.2987020201981068 first_token_sync_ms=12.238939059898257 closure_residual_ms=0.046930043026804924 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517.
- rep 4 cold=false region=A wall_ms=142.84404017962515 prompt_build_ms=128.22581618092954 first_decode_enqueue_ms=2.305485075339675 first_token_sync_ms=12.263766024261713 closure_residual_ms=0.048972899094223976 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517.
- rep 5 cold=false region=A wall_ms=143.341711955145 prompt_build_ms=128.68516519665718 first_decode_enqueue_ms=2.3228770587593317 first_token_sync_ms=12.283403892070055 closure_residual_ms=0.050265807658433914 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517.
- rep 6 cold=false region=A wall_ms=145.9195208735764 prompt_build_ms=131.22828002087772 first_decode_enqueue_ms=2.3245399352163076 first_token_sync_ms=12.317118002101779 closure_residual_ms=0.049582915380597115 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517.
- rep 7 cold=false region=A wall_ms=146.99379610829055 prompt_build_ms=132.34829995781183 first_decode_enqueue_ms=2.3334769066423178 first_token_sync_ms=12.26262398995459 closure_residual_ms=0.049395253881812096 cache_peak=6272581632 effective_cap=6272581632 hits=125 inserts=0 evictions=0 resident_entries=125 non_cache_active_bytes=6534520840 stream_sha=3cb65cad26f0a517.
- rep 8 cold=false region=A wall_ms=553.4525371622294 prompt_build_ms=None first_decode_enqueue_ms=None first_token_sync_ms=None closure_residual_ms=None cache_peak=None effective_cap=None hits=None inserts=None evictions=0 resident_entries=None non_cache_active_bytes=None stream_sha=None.

## Reads

- (a) condition_met=false outcome=NOT_EVALUATED
- (b) condition_met=false outcome=NOT_EVALUATED
- (c) condition_met=false outcome=NOT_EVALUATED
- (d) condition_met=false outcome=NOT_EVALUATED
- (e) condition_met=true outcome=ARM_WALL_NOT_RUN
- (f) condition_met=true outcome=MACHINE_TIME_SPENT
- No percentage published.

## Zero-card and lock record

- The home directory is 618G; its five largest children are `.cache` 161G, `models` 180G, `hf-qwen38` 81G, `qwen38` 23G, and `phi4-spec` 15G, all lane worktrees/model copies.
- The per-user quota tool was unavailable; the mount report shows no `usrquota` option. The lock was relocated to `/var/tmp/gpu.lock.1` with the same protocol.
- No host state outside the lane paths was changed.

## Provenance

- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674.
- Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d.
- Window A driver md5: 827fc065c4d507d7549af16a45b98846.
- Original runner md5: a000331642195c939c6a850417ff4fb9.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.
