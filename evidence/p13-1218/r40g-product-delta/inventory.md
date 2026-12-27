# R40g product-delta inventory

Scope: CPU-only read of the bare mirror. No card, build, GPU run, or revert is proposed.
Known-good source: ba7c28dfcd769a49b804f5d7c5306606d000cd55, wheel ede5192c6c827d3df51bf70b3ec4537b.
PR source: ff7bb2589018cc079e375d65d5d44e89dc19fffc, wheel 637ff91e27b1ed966bec41335bd6e674.
Topology: merge-base d4428f7d9473a36ad9015d6aa018ed0bcfb541ca. The A-to-B range has 14 record-only commits. The B-to-A path-limited history has 15 product-changing commits. The direct product diff touches two files with 39 insertions and 181 deletions.
Raw evidence: raw/range-commits.log, raw/product-commits.log, raw/product-commit-stats.log, raw/product-commit-diffs.log, raw/product.diff, and raw/diff-stat.log.

## A-to-B record-only commits

- d09a69c818e98567bee37da844972a1e6797b5ee, Triage R94 constructed operator surface: RECORD_ONLY; no mlx/ or python/ path change.
- 0b5d8b441d9878c1d97f164991173cfdd5109a23, Bank R94 paired semantics finding: RECORD_ONLY; no product path change.
- 356e06ad3d605c8fe54fdc4852601dfd70d523e9, Bank R95 R96 R97 corrections: RECORD_ONLY; no product path change.
- 3470a780e6f3fb7ad7c7fa287208f8b65c73cd86, Record live CI state for R95 R96 R97: RECORD_ONLY; no product path change.
- 0be97dfe14a6db0f41ffd36c0dfe44d94e5dad22, Align PR CI read with branch head: RECORD_ONLY; no product path change.
- 180a37c124d7682bce6fb5192b41f133c848a750, Keep PR CI status head-independent: RECORD_ONLY; no product path change.
- 725877f457fa44983845b72357367ebe99271dee, R98 Black formatting for record scripts: RECORD_ONLY; no product path change.
- 7921a485359e530a462c81ec5006e44ba929aecd, R99 clean-basis matrix paper: RECORD_ONLY; no product path change.
- 43d6cea64c9c5253c4add99bfcc01751f3d5805b, R99 final Black formatting: RECORD_ONLY; no product path change.
- 7aa274e8dc3e83279294a49c4fc3d791dfd53ee6, R104 COPES-CHECK 4172 corrections: RECORD_ONLY; no product path change.
- aac850d701b9a9dfc1ca68e7b490fbd674f94075, R104 CI Black formatting: RECORD_ONLY; no product path change.
- 93e5cdc47a4aed6fb4c5be61151593b86fce8baf, R105 shipped-wheel merge table: RECORD_ONLY; no product path change.
- 52a569c239ab79f8a09dbed17a5c627266713338, R106-R107 register-resident test and candidate defect: RECORD_ONLY; no product path change.
- ff7bb2589018cc079e375d65d5d44e89dc19fffc, R106 ruling and zero-card page: RECORD_ONLY; no product path change.

## B-to-A product-changing commits

- 226e445c87fcda3296b3f5746322af5ef7ddefc9, R116 flag-gated re-tiled attention: RE_TILE_LAYOUT_AND_LAUNCH; adds the opt-in 32x32x64 launch path and occupancy instrumentation at flash_attention_wmma.hip:109-128 and :633-724.
- 0cbec298809bf7b83394a88c99fb605111480433, R116 shipped smem overload: SMEM_ABI_COMPAT; restores the default smem overload at flash_attention_wmma.hip:596-598.
- 50d449a38c783c882beea4e2107c3eeb8b553af9, R121 preserved re-tiled Q chunks: RE_TILE_LAYOUT; changes Q-chunk addressing and the re-tile smem function at flash_attention_wmma.hip:137-142,214-220,273-280,600-610.
- 530fb20a7a6f800cf2891488a063e39ce4d51aa0, R121 smem default arguments: SMEM_ABI_COMPAT; removes default arguments at flash_attention_wmma.hip:591-596.
- be75e0a26fa0d036a5c188467ae22f17a36f58e7, R124 full-width chunk padding: LAYOUT_PADDING; restores Q/K/V/S/P padding and staging layout at flash_attention_wmma.hip:129-145,178-190,601-610.
- 8a1d3b77fa7adbf31b218972756ed2c8badb08d2, R129 K-block scratch handoff fence: SYNCHRONIZATION; adds threadfence and syncthreads at flash_attention_wmma.hip:515-518.
- 968725889c1950fa714056eab086f631db2bde35, R129 no-op fence revert: SYNCHRONIZATION; removes that fence at flash_attention_wmma.hip:515-518.
- 176f37480ddf59fc6a8a5a957d3dd7f70ed14beb, R131 WMMA synchronization: SYNCHRONIZATION; replaces the handoff synchronization at flash_attention_wmma.hip:513-518.
- 8f1b30fd2c0d85b6947aceb8fc4ad1f93f7cb59e, R131 no-op flush revert: SYNCHRONIZATION; restores syncthreads at flash_attention_wmma.hip:513-518.
- 43715b5d398c0ab8ce8a7e56c8889bd81ec47854, R142 batch-four staging window: RESCALE_STAGING; grows the rescale staging window and instrumentation at flash_attention_wmma.hip:388-420,606-620,666-760.
- 89b39a4b1fb1fa91523c153d5bbca00fe922ff36, R144 scale broadcast: RESCALE_STATE; replaces the scalar scale with per-lane shuffle state at flash_attention_wmma.hip:206-212,375-383,416-424.
- 0eed94f7c1d65d5d397b2c2105a4e76f527c97d8, R150 MMA phase wait: PHASE_SYNC_PROFILER; adds fence, scheduler barrier, and syncthreads to the phase clock at flash_attention_wmma.hip:163-175.
- 44a081276153432ed9e6d562363318114b9f998f, R150 accumulator fallback: PHASE_SYNC_ACCUMULATOR; makes the phase boundary depend on accumulator reads at flash_attention_wmma.hip:162-174 and :200-222.
- 226039ca11b4d5e206bfad8ba7f80c86e0a93f57, R153 packed fused-unpack path: QMM_FUSED_UNPACK; adds the opt-in fused-unpack route and WMMA selection at qmm.hip:4178-4210.
- ba7c28dfcd769a49b804f5d7c5306606d000cd55, R159 halved staging gate: R159_REGISTER_RESCALE_AND_HALVED_STAGING; adds params.r159, register-fragment rescale, halved DW, launch bounds, and rescale-batch gating at flash_attention_wmma.hip:35-38,111-115,411-425,678-718.

## Ranked candidate classes for phi4 prefill slowdown

1. R159_REGISTER_RESCALE_AND_HALVED_STAGING, commit ba7c28d: highest plausibility because the PR removes the register-fragment rescale and halved-staging route and changes launch geometry and rescale batching. R159 lines: flash_attention_wmma.hip:35-38,111-115,411-425,678-718. PR counterpart: :112-128,202,379-414.
2. RESCALE_STAGING_AND_STATE, commits 43715b5 and 89b39a4: shared-memory rescale staging and per-lane scale state directly affect the phi4 rescale path. Lines: flash_attention_wmma.hip:388-420,606-620,666-760 and :206-212,375-383,416-424.
3. QMM_FUSED_UNPACK, commit 226039c: the opt-in packed fused-unpack route changes WMMA selection in the quantized prefill path. Lines: qmm.hip:4178-4210.
4. PHASE_SYNC_ACCUMULATOR_AND_PROFILER, commits 44a0812 and 0eed94f: accumulator-dependent phase boundaries and synchronization can cost time, but the shown paths are prof_write-gated. Lines: flash_attention_wmma.hip:162-175 and :200-222.
5. RE_TILE_LAYOUT_AND_PADDING, commits 226e445, 50d449a, and be75e0a: re-tile launch geometry and padding are plausible only when the re-tile route is selected. Lines: flash_attention_wmma.hip:109-145,178-190,633-724.
6. SYNCHRONIZATION, commits 8a1d3b7, 9687258, 176f374, and 8f1b30f: fence and WMMA synchronization changes are lower priority because the shown pairs include measured no-op reverts. Lines: flash_attention_wmma.hip:513-518.
7. SMEM_ABI_COMPAT, commits 0cbec29 and 530fb20: overload and default-argument cleanup has no default runtime mechanism by itself. Lines: flash_attention_wmma.hip:591-598.

No revert is proposed. Cloudy receives this inventory for the R40g ruling.
