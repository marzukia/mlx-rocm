# RULING-4463 — RULING-4462 is wrong in both of its load-bearing figures; corrected from the same traces plus the shipped source

Ruled by me 2026-12-24 at 14:05Z, zero card (no build, no GPU, no PR change, no merge, no vLLM touch). Sources read this turn: the same two tracked traces used for RULING-4462 (`r411-same-session/kernel-trace.csv`, `r87-attempt1/trace-reference/gpu/2082629_kernel_trace.csv`), the shipped launcher at `mlx/backend/rocm/flash_attention_wmma.hip` at head `2614117e`, and one banked log line (`r11-admission/logs/candidate.log:18`).

## 1. ERROR ONE, mine: I read one grid column and called it the workgroup count

RULING-4462 stated ours = 24 workgroups per attention launch against the reference's 256, and told the operator we "were not handing out enough separate pieces". The launcher is three-dimensional (`dim3 grid(H, (qL + grid_bm - 1) / grid_bm, B * grid_split)` at `mlx/backend/rocm/flash_attention_wmma.hip:1017`), and the traces carry all three grid columns, which I collapsed. Reading them whole:

    OURS      workgroup (128,1,1) = 128 threads   grid (3072, 16, 1)  ->  (3072/128) x (16/1)      = 24 x 16 = 384 WORKGROUPS
    REF pp    workgroup (32,4,1)  = 128 threads   grid (8192, 4, 1)   ->  (8192/32)  x (4/4)       = 256 x 1  = 256 WORKGROUPS
    REF dec   workgroup (32,4,1)  = 128 threads   grid (7680, 4, 1)   ->  (7680/32)  x (4/4)       = 240 x 1  = 240 WORKGROUPS

Three independent confirmations of 384: the source formula with H=24, qL=978, grid_bm=64 gives grid = (24, 16, 1); the trace's own second grid column is 16; and R412's banked per-layer global scratch of 6,291,456 B equals 384 workgroups x 16,384 B of per-workgroup staging, a figure already in the record from before this ruling. My "24" was also inconsistent with that scratch number, which is in the same bank I wrote an hour ago.

**The distribution story is therefore DEAD, and it died in the direction that flattered the finding: we already create 1.5x MORE workgroups than the reference (384 against 256) for the same job.**

## 2. THE CORRECTED STATEMENT OF THE DEFICIT

    workgroups             ours / reference            = 384 / 256        = 1.500x  (we split finer)
    work per workgroup     ours / reference            = 256 / 384        = 0.6667x (we do 1.5x less per workgroup)
    cost per launch        ours / reference (corrected) = 0.6857445 / 0.1115263 = 6.1487x
    per-workgroup efficiency = 6.1487 / 0.6667          = 9.2232x
    same on the both-profiled basis = (0.77527 / 0.1115263) / 0.6667 = 10.4285x

So the deficit is **inside the workgroup**: a reference workgroup does 1.5x more of the job than one of ours and still finishes 6.15x sooner. Our per-workgroup efficiency is between **9.2x and 10.4x worse** depending on the correction basis, not 1.73x better as RULING-4462 printed. Call count (31 against 32 per pass) and grid size (384 against 256) are both closed; what is left is execution efficiency per workgroup, and its cause is UNNAMED.

## 3. ERROR TWO, mine: the trace field I used to refute the footprint claim reports the static size only

RULING-4462 struck RULING-4460's residency target because `LDS_Block_Size` reads 0 on all 124 launches. That field is the kernel's **static** shared size, and this kernel takes its shared memory **dynamically**, from the launcher. The banked proof is one line: `r11-admission/logs/candidate.log:18` prints `dynamic_smem=24576 ... registers=253 shared_size_bytes=0` — the two fields coexist exactly as the shipped launcher does it (`print_occupancy(..., smem)` passing smem as `dynamic_smem`, `mlx/backend/rocm/flash_attention_wmma.hip:1116-1143`). So my refutation is VOID, and so is the field-based confidence in it.

What the record can now support, at the shipped defaults (all attention flags off): the requested footprint is `sdpa_flash_wmma_smem(D=128, BM=64, BN=64, DW_MAX=128) = (64 + 64) * 128 * 2 = 32,768 B` per workgroup (`:914-921`), not R412's 52,480 B — that figure still matches no default-path formula and item 1 of R415 stays owed. Against the 65,536 B device line, 32,768 B admits at most two resident workgroups per compute unit, while 384 workgroups over the chip ask for about eight. That is a **queue**, not an idle machine, so residency can contribute to a per-workgroup slowdown but cannot by itself explain 9.2x. The authoritative runtime number (`blocks_per_CU=`) is printed by the shipped binary and has not been captured on the shipped wheel, so the residency question is UNRESOLVED and settles without a build.

**CONTROL BANKED (the same miss twice in one hour):** a count read from an instrument column must be checked against the producer's own definition before it is quoted — I read `Grid_Size_X` as a workgroup count when the launcher is three-dimensional, and I read `LDS_Block_Size` as the whole shared-memory request when the launcher passes shared memory dynamically. Forced action, standing for this lane: before any field from a trace or a runtime line carries a verdict, I open the call site that produces it in the shipped source and quote it in the same message.

## 4. R415 amended, and R416 GO (card, priced 1-2 minutes, hard stop 5)

R415 items 1, 4, 5 and 6 stand as ordered. **Item 3 is WITHDRAWN by me** — a re-tile candidate aimed at raising the workgroup count is pointless when we already run 1.5x more workgroups than the reference; R415 item 2 is CLOSED by this ruling (the grid formula is located at `:1017` and read out above).

R416 GO, one session, no build, the shipped wheel `30e46526`, phi4-mini, the graded 978-token prompt:

- Run A: prefill with `FA_PROFILE=1`, capturing the kernel's own `FAPHASE` line (its ten phase values; the instrument and its phase list are in the shipped source at head `2614117e`, and the phases are 0 Q+K stage, 1 S GEMM, 2 S store + flush, 3 softmax, 4 rescale, 5 P convert, 6 V stage, 7 final sync, 9 finalize).
- Run A2: the same run twice, to bound the instrument's own wander (my own rule: a read threshold must sit above the repeat spread of the thing it grades).
- Run B: the same prefill with the profiler off, as the paired wall control.
- Both runs must print the shipped binary's own `[wmma-layout]` lines (`dynamic_smem`, `registers`, `blocks_per_CU`), which settles residency with no build.
- Deliver per run: one result file per run, session START/DONE stamps, the wheel md5, the launch wall, the phase values converted to milliseconds with the clock-frequency source named, and the block-0-only sampling disclosed. No speed sentence, no percentage, no PR.

Reads pre-registered now, before any number lands: (a) some phase carries at least 40 per cent of the summed phases and that sum is at least 60 per cent of the launch wall → that phase is the named cause of the 9.2x and gets one structural candidate priced against it; (b) the summed phases fall below 60 per cent of the launch wall → the instrument does not see the whole work, an instrument finding, and the cause stays UNNAMED; (c) `FAPHASE` absent or all phases zero → the instrument is dead in the shipped wheel, report it as a null, and do not interpret it either way.

## 5. What the operator was told, and what changes for him

The graded board is untouched: seven of seven clear the 80 per cent line on the shipped binary, worst phi4-mini 112.4325 ms = 90.52 per cent, reading leg only, region pending his ruling. What changes is the shape of the hunt: not "too few chunks", but "each chunk runs about nine times slower than the reference's for less work", and the cheapest instrument for naming it is already compiled into the shipped library. Card day is unchanged at 1,048 s over 85 measured processes; nothing built, nothing merged.
