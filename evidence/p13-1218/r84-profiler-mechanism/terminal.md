# R84 profiler and mechanism-2 file-only read

STATUS: R84_ZERO_CARD_FILE_READ. No card run, build, PR, decode, answer-key change, precision move, anchor change, or vLLM touch. Cloudy's R83 ruling is preserved: R83 is VOID as a discriminator, accepted as one negative, and the knob route is closed. Neither existing quantized route is the reference route; mechanism 2 is a live candidate, not a proven cause.

## Profiler inventory

RESULT: PROFILED_ROWS_PRESENT. The tool did not produce zero rows in every bank. R24's terminal reported `csv_rows=0` and `PROFILER_UNSUPPORTED`, but the tracked CSV contains non-zero kernel rows; that is an analyzer/path failure, not a tool-zero result.

- R24: recorded profiler path `<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3`; recorded md5 `132cb6a860aa84f0457251da97f6aa73`; support banner is in `evidence/p13-1218/r24a1/session.log`. Actual file read: `evidence/p13-1218/r24a1/profile_kernel_trace.csv`; 19,816 lines including the header and 19,815 `KERNEL_DISPATCH` rows. The terminal's `csv_rows=0` is not the row count of the tracked file.
- R55 phi4-mini: recorded profiler path `<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3`; md5 `132cb6a860aa84f0457251da97f6aa73`; support banner present. Actual file read: `evidence/p13-1218/r55-phi4/profile/phi4-mini/trace/1962780_kernel_trace.csv`; 19,822 lines including the header and 19,821 `KERNEL_DISPATCH` rows. Coverage ratio 0.8801411397809795 is inside 0.85-1.0; the profiler gate is PASS and the raw profiled arm is valid.
- R55b mistral: recorded profiler path `<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3`; md5 `132cb6a860aa84f0457251da97f6aa73`; support banner present. Actual file read: `evidence/p13-1218/r55b-mistral/profile/mistral-7b/trace/1963266_kernel_trace.csv`; 4,662 lines including the header and 4,661 `KERNEL_DISPATCH` rows. Coverage ratio 0.9301664284149007 is inside 0.85-1.0 and the profiler gate is PASS, but the raw profiled arm is invalid and the partition is withheld for output-stream mismatch and profile-arm validity.

COUNT_METHOD: for each named CSV, `awk -F, 'NR>1 && $1=="\"KERNEL_DISPATCH\"" {n++} END {print n+0}'` was run; the counts above are data rows, not header-inclusive line counts.

FUTURE_PROFILER_GATE: before analysis, require the support banner printed, the resolved path and md5 recorded, a non-zero row count from the tool's own output directory, and coverage inside 85-100 percent. A profiler gate pass does not make an invalid profile arm valid.

## Mechanism-2 change at file:line

At branch head `842ead7ee13aa6a1ca002054ac472f6305866f3e`, the current path materializes `w_dequant` at `mlx/backend/rocm/quantized/qmm.hip:4343-4348`, selects the packed-read/scratch path at `:4388-4405`, and sends the materialized array to `dequant_rocblas_gemm` at `:4530-4545`. The existing tiled kernel at `:1150-1176` reads packed 4-bit values and writes a bf16 tile.

The mechanism-2 change is to read packed 4-bit rows directly into the 64x64 MMA tile and apply scale/bias decoding inside that kernel while accumulating, instead of materializing a full bf16 tile and then running a separate dequant/GEMM chain. Reuse the packed-row decode semantics at `:1150-1176` inside the MMA tile consumed at `:4530-4545`; remove the full-width `w_dequant` allocation/cache path at `:4343-4348` for that path. Leave algorithm selection at `:4170-4202` unchanged because the knob route is closed. The reference design is the packed-row tile load in `mmq-few.cu:15-18` and `:746-760`, not a claim that WMMA_QMM=0 selects that design.

A 64x64 tile has 4,096 elements, 2,048 packed input bytes, and 8,192 bytes if materialized as bf16. The old transient packed-plus-output class is 10,240 B; the proposed kernel does not need to materialize the 8,192 B full tile output. Packed weights remain resident; the full-width dequant cache entry class is the target to delete.

## Attention register and shared-memory arithmetic

The banked trace arithmetic is: attention VGPR=160 at 128 threads per block gives 20,480 registers per block; dense VGPR=256 gives 32,768 registers per block; the difference is 12,288 registers and the dense-to-attention register ratio is 0.625. Under the labeled 65,536 B LDS budget model, the 60,420 B attention layout allows `floor(65536/60420)=1` block. The compacted layout is `60420-8448-17408-1024-772=32768 B`, allowing two LDS blocks; the two-block register condition requires final VGPR<=256. These are budget calculations, not measured occupancy.

The five-build kill class is R71 plus R74, R74b, round-4, and round-5. Their common signature and the surviving suspect are the host global-scratch data path, including `V_global`, `m_arr`, `l_arr`, `wave_scale`, and `flag_sh`, not LDS placement alone. Round-4 arithmetic is 49,152+772=49,924 B; round-5 arithmetic is 51,200+772=51,972 B; the minimum surviving unpadded-plus-LDS-state footprint is 33,540 B. Every one exceeds 32,768 B. R79 reached dynamic/local shared memory of 32,768 B and `state_lds_bytes=0`, but still printed per-workgroup scratch 16,384 B and global scratch 6,291,456 B; its speed sentence was struck. A valid mechanism-2 candidate must preserve output identity and correct the global-scratch path, not merely hit the LDS number.

## Prediction and cheapest test

PREDICTION, NOT_PROOF: packed rows decoded inside the MMA tile can put the matrix class in the 77-87 TFLOP/s reference band. From 6.128312254464 TFLOP per rep, the absolute predictions are `6.128312254464/77*1000=79.5884708371948 ms` and `6.128312254464/87*1000=70.44037074096553 ms`. Against the current 91.77773450000001 ms matrix wall, the predicted saving is 12.189263662805203-21.337363759034474 ms. These are absolute rate-derived values, not a share-of-wall claim.

CHEAPEST_TEST_PROPOSED_ONLY: one mechanism-2 build, then one phi4-mini same-session board/candidate process pair with 10 reps and cold excluded, with the profiler gate completed before analysis and the identity triple checked. No knob re-run, no extra variant, and no automatic repeat after a failed gate. Budget 240 card seconds, or 4 card minutes, using the banked 179 s R79 build and 22 s R83 session as proxies and rounding up. No build or card run was started for R84; Cloudy's ruling is still required before that build.
