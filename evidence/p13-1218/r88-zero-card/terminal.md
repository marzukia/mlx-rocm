R97 MATRIX PARITY CORRECTION: the former ours 67.72 versus reference 66.01 level line compared mixed populations. Reference = 60.7487212 ms prefill mul_mat_q + 5.2581838 ms one-token decode matvec = 66.006905 ms mixed. Like-for-like prefill matrix work is FIX ~6-7 ms slower, not level. The tracked FIX re-read is 67.722449417 ms versus reference prefill 60.748721200 ms. Raw exact-kernel rows are unchanged.
COPES-CHECK 4171 SUPERSESSION: the derived cells in this file are corrected by evidence/p13-1218/copes-4171/apply_corrections.py; prior values are preserved in pre_4171 keys. Current requirement=27.557733 ms on fix wheel 6552c32444b5a7a4edced958511af1e9; steady prefill=38.2 ms/pass; reference PREFILL=3.5688 ms/pass; ceiling=34.63 ms/pass.
# R88 zero-card attention adjudication

STATUS: R88_ZERO_CARD_FILE_READ. Cloudy's R87 ruling is the input. No card run, build, PR change, decode, answer-key change, precision move, anchor change, or vLLM touch. The FIX source head is `8f68671939cc51b19cc868ba5c9e446c1154cfc8`; the FIX wheel md5 is `6552c32444b5a7a4edced958511af1e9`; the preserved trace bank is `evidence/p13-1218/r87-attempt1/`.

## Measured rate difference

FLOP FORMULA: QK^T and PV each cost `2 * 977 * 977 * 128` FLOP per head; 24 heads gives `2 * 2 * 977 * 977 * 128 * 24 = 11,729,252,352 FLOP = 0.011729252352 TFLOP per layer`.

PER-PASS RULER: Cloudy's normalized work is `0.011729252352 * 31 = 0.363606822912 TFLOP/pass`, rounded to `0.3636 TFLOP/pass`. Cross-implementation per-launch rates are not valid because the decompositions differ.

FIX DIVISION: `0.3636 TFLOP / (41.72 ms / 1000) = 8.7152444871 TFLOP/s`.

REFERENCE DIVISION: `0.3636 TFLOP / (9.45 ms / 1000) = 38.4761904762 TFLOP/s`. The ratio is `4.4148148148x`, identical to the time ratio.

CAUSAL-MASK HALF-WORK: `0.1818 TFLOP/pass` gives `4.3576222435 TFLOP/s` for FIX and `19.2380952381 TFLOP/s` for REFERENCE; the ratio is unchanged.

CAVEAT: these are per-pass kernel-time rates, not an end-to-end wall or a percentage. Cloudy's corrected R87 ruling puts FIX prefill attention at `41.72 ms/pass` and REFERENCE attention at `9.45 ms/pass`; the `32.27 ms` prize is a ceiling against Cloudy's stated `21.95 ms` requirement, and it becomes wall savings only if the work is serialised. The earlier per-launch `8.7394772014` versus `87.5317339701 TFLOP/s` comparison is preserved only as superseded audit context.

## File:line difference

- `mlx/backend/rocm/scaled_dot_product_attention.cpp:204-217` gates WMMA on native WMMA support and `sdpa_flash_wmma_smem() <= max_shared_memory_per_block()`; `:246-256` sends `qL > 4` prefill to `sdpa_flash_wmma`, while `:264-268` sends small-qL decode to `sdpa_vector`.
- `mlx/backend/rocm/flash_attention_wmma.hip:106-150` defines the BM=64, BN=64 WMMA kernel and its wave decomposition; `:172-190` declares the dynamic LDS layout; `:250-305` stages Q/K in DW slices and accumulates QK in f32; `:513-575` converts P and stages V for P@V; `:663-675` computes the shared-memory bytes; `:713-753` forms the grid, 128-thread RDNA block, and launch.
- `mlx/backend/rocm/scaled_dot_product_attention.hip:68-115` defines the separate `kernel_sdpav_1pass` decode decomposition with 32 KV tiles; `:227-260` restricts that route to `qL <= 4`; `:317-336` launches 1,024 threads as 32 tiles of 32 threads.
- TRACKED CSV: FIX `kernel_sdpa_flash_wmma` has 373 launches and 500.604422 ms over 12 passes, or 31.083333 launches/pass and 41.717035 ms/pass. Its exact `kernel_sdpav_1pass` row is separate: 928 launches and 14.313228 ms. REFERENCE `flash_attn_ext_f16` plus `flash_attn_tile` has 704 launches and 94.995698 ms over 10 passes, or 70.4 launches/pass and 9.499570 ms/pass; Cloudy's corrected median figure remains 9.45 ms/pass.
- Cloudy's ruling figures are preserved beside the exact CSV re-read in `r88-analysis.json`; no grouped figure silently replaces a kernel-name row.

## Two mechanisms considered

1. Tile/accumulate width: BM=BN=64, DW=128, f32 accumulators, and the resulting register and LDS pressure can explain a slower kernel, but a tile-only explanation does not account for the different launch decomposition.
2. Head/sequence decomposition plus KV layout staging: the FIX grid assigns 64 query rows and 64 keys per WMMA block with K2 prefetch and shared S/V staging, while the REFERENCE uses different flash variants and workgroup shapes. The FIX has about 31 prefill attention launches/pass against the REFERENCE's 70.4. Cloudy accepts this as the lead mechanism, not as a finding; no datum yet separates it from tile/accumulate width, and the budget figures are calculations, not measured occupancy.

## Register and shared-memory budget arithmetic before a change

DEVICE MODEL: the banked device line reports gfx1201, 32 CUs, warp=32, and 64 KB LDS; the 65,536 B LDS capacity comes from that evidence. The 65,536-register capacity is an explicitly illustrative assumption, not a hardware query. These are budget calculations, not measured occupancy.

- FIX WMMA: 128 threads * 160 VGPR = 20,480 registers/block; `floor(65536 / 20480) = 3` register-limited blocks. The host formula at `flash_attention_wmma.hip:663-675` gives `512 + 16896 + 16896 + 17408 + 8448 + 256 + 4 = 60,420 B`; `floor(65536 / 60420) = 1` LDS-limited block. LDS is the binding limiter. The trace's `LDS_Block_Size=0` is not the dynamic footprint.
- FIX dense Cijk: 128 threads * 256 VGPR = 32,768 registers/block, giving 2 register-limited blocks; its trace LDS is 25,600 B, giving 2 LDS-limited blocks.
- REFERENCE `flash_attn_tile` exact CSV: 32x2 = 64 threads and 128 VGPR gives 8,192 registers/block and 8 register-limited blocks; 5,632 B LDS gives 11 LDS-limited blocks, so registers bind in this model. REFERENCE `flash_attn_ext_f16` exact CSV: 32x4 = 128 threads and 256 VGPR gives 32,768 registers/block and 2 register-limited blocks; its reported LDS zero leaves dynamic LDS unknown.
- Cloudy's stated REFERENCE VGPR `24/256` and LDS `5632` on 64 launches are retained as ruling inputs. The exact CSV values above are separately labeled rather than silently substituted.
- Compact-candidate budget: `60420 - 8448 - 17408 - 1024 - 772 = 32,768 B`; two such blocks consume exactly 65,536 B. The two-block register condition is final VGPR <= 256 at 128 threads, because `256 * 128 = 32,768` registers.

## Proposed change and discriminating prediction

LEAD MECHANISM, NOT A FINDING: head/sequence decomposition plus KV layout staging. The proposed change is at `flash_attention_wmma.hip:177-190`, `:264-342`, and `:492-575`: use smaller direct fragment/global KV and S/V staging while preserving BM=BN=64, DW=128, f32 accumulators, GQA, and causal semantics. The host launch at `:713-753` must print actual dynamic bytes and final VGPR before any candidate run.

PREDICTION: if this lead mechanism is dominant, the candidate reduces dynamic LDS to at most 32,768 B and raises prefill attention rate above the FIX `8.7152444871 TFLOP/s` per-pass class with bit-exact outputs. If tile/accumulate width alone were the cause, retaining those settings with the same 60,420 B layout would not produce the predicted improvement. The 32.27 ms prize remains a ceiling until a serialised wall measurement exists.

R89 ORDERED: a no-build existing-wheel paired phi4-mini A/B with `MLX_SDPA_NO_WMMA` unset and `=1`, 10 reps, cold excluded, the phi4 shape control inside 152.4-157.8 ms, the profiler gate before analysis, and three identity legs required. Budget: 1 card minute. Reads are three-way: faster with identical digests measures the design swap; faster with any digest moved is non-equivalence with no speed sentence; slower or neutral leaves the compact-KV build as the only route.

R90 CONTINGENT, NOT YET ORDERED: one compact-KV build plus one same-session paired phi4-mini run after R89 lands. Budget: 4 card minutes, using the R79 179 s build plus R83 22 s session = 201 s, rounded up to 240 s. The build must print measured dynamic LDS at or below 32,768 B, final VGPR at or below 256 at 128 threads, and bit-exact outputs before any wall is quoted. No build or card run was started for R88.

PERCENTAGE=NONE WALL_SENTENCE=NONE PR_CHANGE=NONE BUILD=NONE DECODE_FROZEN=true
