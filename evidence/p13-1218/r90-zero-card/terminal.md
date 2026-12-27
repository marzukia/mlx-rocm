# R90 zero-card attention read

STATUS: R90_ZERO_CARD_FILE_READ. No card run, build, PR merge, decode, answer-key change, vLLM touch, or anchor change.

## Causal masking fork

SOURCE VERDICT: OUTCOME_A_MASKED. The graded path passes do_causal_ at mlx/backend/rocm/scaled_dot_product_attention.cpp:256; line 257 is #endif. The host accepts do_causal and dispatches the true causal template at mlx/backend/rocm/flash_attention_wmma.hip:678-766. The device breaks whole K blocks at :236-242 and applies causal limits while forming and reducing scores at :357-388. This is causal banding, not a full 978x978 square with half discarded.

MASK CONSTRUCTION: mlx/fast.cpp:836-850 constructs the causal mask with arange, expand_dims, and greater_equal; :745-747 sets do_causal for mask_mode=causal. The requested kernels/scaled_dot_product_attention.cpp path is absent at this head, so no missing file was inferred.

REFERENCE: the traced flash_attn_ext_f16 family carries a mask pointer at $HOME/projects/attport/ref-src/fattn-mma-f16.cuh:1928-1929 and passes it into the tile at :1948-1954. The mask scan can skip KV tiles at $HOME/projects/attport/ref-src/fattn-common.cuh:1120-1137. The banked reference log prints causal attn = 1 at evidence/p13-1218/r51-reference-profile/attempt2/plain-rep0/run.log:120. The traced template has no literal causal flag; the mask pointer and run flag are the evidence.

ARITHMETIC: causal work = 5.8766 GFLOP per layer-attention x 32 layers = 188.0512 GFLOP per pass. WMMA = 188.0512 / 38.2 ms = 4.92 TFLOP/s; flash_opt = 188.0512 / 203.1959 ms = 0.93 TFLOP/s; REFERENCE prefill = 188.0512 / 3.5688 ms = 52.69 TFLOP/s. Reference/WMMA gap = 10.7x; reference/flash_opt gap = 57x. The prior 4.77 and 1.85 values are superseded basis context. The honest ceiling is 34.6312 ms/pass, rounded to 34.63.

OUTCOME A = masked: the rate gap is real and a compaction/structure build is the lever. OUTCOME B = full square: roughly half the 34.63 ms/pass prize is a masking defect reachable without a new kernel, and the 4-minute build waits. The source read selects A.

## Store reconciliation

The R89 CSV columns are printed per kernel/grid row. LDS_Block_Size=0 is a profiler field, not proof that the host's 60,420 B allocation formula is measured.

| arm | class | grid_x | launches | LDS_Block_Size | Scratch_Size | VGPR | total_ms | mean_ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| default | Cijk | 163840 | 384 | 25600 | 0 | 256 | 125.805766 | 0.327619182 |
| default | Cijk | 524288 | 373 | 25600 | 0 | 256 | 384.563211 | 1.031000566 |
| default | Cijk | 98304 | 746 | 25600 | 0 | 256 | 331.664865 | 0.444590972 |
| default | WMMA | 3072 | 373 | 0 | 288 | 160 | 458.462000 | 1.229120643 |
| alternative | Cijk | 163840 | 384 | 25600 | 0 | 256 | 126.307288 | 0.328925229 |
| alternative | Cijk | 524288 | 373 | 25600 | 0 | 256 | 387.750989 | 1.039546887 |
| alternative | Cijk | 98304 | 746 | 25600 | 0 | 256 | 316.502829 | 0.424266527 |
| alternative | flash_opt | 3072 | 373 | 32768 | 2064 | 248 | 2438.350612 | 6.537133008 |

STORE VERDICT: the WMMA kernel's profiler-visible store is Scratch_Size=288 B with LDS_Block_Size=0. flash_opt pays LDS_Block_Size=32768 B and Scratch_Size=2064 B. The Cijk rows pay LDS_Block_Size=25600 B with Scratch_Size=0. The 60,420 B WMMA dynamic-LDS figure remains a host allocation model, not a measured running-kernel footprint. Therefore the shrink-LDS-to-32768 B premise does not describe the kernel being run and any candidate must be re-specified.

## Independent reference grid split

| kernel | grid_x | launches | total_ms | ms_per_10_passes | mean_ms_per_launch |
|---|---:|---:|---:|---:|---:|
| flash_attn_ext_f16 | 7680 | 320 | 58.305444 | 5.8305444 | 0.182204512 |
| flash_attn_ext_f16 | 8192 | 320 | 35.688409 | 3.5688409 | 0.111526278 |

The grid_x=8192 row is PREFILL: 320 launches over 10 passes, 35.688409 ms total, 3.5688409 ms/pass. The grid_x=7680 row is one-token DECODE: 320 launches over 10 passes, 58.305444 ms total, 5.8305444 ms/pass. These are name+grid+duration re-derivations, not a single-reader attribution.

## Census and conversion limit

FIX dominant pair ['3', '2'] carries 25318 of 26825 rows. REFERENCE dominant pair ['4', '4'] carries 12784 of 12855 rows. Cloudy's complete-prefill census is busy/span = 116.885/124.5 = 0.9388. The host-tail caveat is 154.78 ms wall versus 124.5 ms in-pass span; a sum/wall ratio cannot establish serialisation.

## Pre-build constraint and test

flash_opt already reports exactly 32768 B dynamic LDS, 248 VGPR, and 203.1959 ms/pass at 0.93 TFLOP/s on the corrected causal-work basis. Fitting the memory budget demonstrably does not buy speed. Any compact-KV candidate must state how its inner loop differs from flash_opt at file:line, using mlx/backend/rocm/flash_attention.hip:35-80 and :480-545 as the launch-site reference, or it is the same kernel with a smaller buffer.

PREDICTION: a candidate that only shrinks LDS while preserving the existing causal inner loop will remain in the flash_opt 0.93 TFLOP/s causal-basis class and will not close the 34.63 ms/pass ceiling; a different inner loop is required.

CHEAPEST TEST: 0 card minutes for this paper read. If Cloudy orders a runtime discriminator, one 4-minute build plus one 1-minute paired phi4 run = 5 card minutes; not started.

PERCENTAGE=NONE WALL_SENTENCE=NONE BUILD=NONE PR_MERGE=NONE DECODE_FROZEN=true ANSWER_KEY=UNCHANGED VLLM=UNTOUCHED ANCHOR=UNCHANGED
