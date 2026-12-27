# R417 attempt 1 — zero-card tail read

STATUS: SOURCE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU. Shipped source head 2614117e101a6b4689c145fd4ba2f52808802af5; record base be802e5be64270a5073273367e7559876e598473; RULING-4468. Source SHA256 eb28e957e454153653ac665e4e7049394e4e9602d01dd6fa2b8640df9b9af8a2.

## Tail inventory

- Softmax at shipped lines 323-384 executes 64 row iterations per workgroup per K block, two values per lane, max/sum shuffle reductions, exp2f P evaluation, S_global read/write, and the online m/l/scale update.
- Online rescale at lines 386-445 has do_rescale=true and performs WMMA store, scalar row multiply, WMMA reload, and workgroup synchronization through KV_sh. It is required by the online recurrence and has no independent priced removal.
- P conversion at lines 449-471 performs 4096 scalar f32-to-bf16 conversions per workgroup per K block, with 32 iterations per thread at 128 threads, then a visibility fence and workgroup synchronization.
- V staging at lines 475-514 loads one full 64x128 bf16 tile into V_global, synchronizes, and executes 8 DW tiles x 4 N tiles = 32 P@V MMA pairs per workgroup per K block. V_sh aliases V_global, so the next load cannot overlap the current loop without another buffer.

## Selected structural candidate

GLOBAL_V_DOUBLE_BUFFER_TWO_64_WIDE_SLICES. Split the existing full V tile into two 64-wide slices and alternate two global scratch buffers while preserving dglobal MMA order and bf16 dtype. The P-convert fence at lines 469-470 ends S_global use before the buffers are aliased. The two slices use 2 x 2048 floats = 4096 floats per workgroup, exactly the current 16384-byte scratch allocation; dynamic_smem remains 19712 bytes. A full-tile double buffer would require 8192 floats and is not selected.

## Price and falsification

- Basis: 31 WMMA launches per steady pass from R416, 384 workgroups, and 7.6 causal-visible chunks supplied by R40aa and not re-measured. V round trip is 32768 B per workgroup/chunk.
- Bytes: 2964534067.2. Measured rate: 556863422598.1176 B/s from evidence/p13-1218/r40z-resource-read/R40Z-B.md.
- Bandwidth-equivalent ceiling: 5.32362864375000017923424478902 ms against the 12.55-12.74 ms attention excess; remaining excess after the ceiling is 7.22637135624999982076575521098 to 7.41637135624999982076575521098 ms. This is a conditional ceiling, not a measured saving.
- Required overlap for a 5 ms recovery: 93.9209012234550987722918214133 per cent. Prediction: a future paired build recovers at least 5 ms when overlap reaches that fraction; any output change or gain below 5 ms falsifies the candidate.
- The P-convert alternative is 0.525358089843750017687589946284 ms at the same rate and is below 5 ms, so it is not selected.
- No build or card was run by R417. A future stage budget must capture an independent clock and print both repeats' shares and their disagreement.

The bank is file-only. Source artifacts remain in Git objects and the cited R39/R40 banks; no raw artifacts are copied.
