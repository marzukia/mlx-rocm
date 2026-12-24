# R415 read — the attention launch geometry, measured from tracked traces (no card)

STATUS=ZERO_CARD; FILE_ONLY; NO_BUILD; NO_PR; NO_MERGE; DECODE=FROZEN; ANCHOR=UNCHANGED; VLLM=UNTOUCHED.
SESSION_START_UTC=2026-12-24T12:59:16Z (this read, mine, run by me on tracked files at head `73169d30`).
SOURCES (all tracked at `73169d30` on `candidate/r242-repeat-control`):
- ours: `evidence/p13-1218/r411-same-session/kernel-trace.csv` — shipped wheel `30e46526`, source head `2614117e`, profiled step session 2026-12-24T12:18:29Z, 4 passes.
- reference: `evidence/p13-1218/r87-attempt1/trace-reference/gpu/2082629_kernel_trace.csv` — llama.cpp, 10 passes, the same 978-token prompt job.

## 1. The footprint claim in RULING-4460 is refuted by the shipped trace

RULING-4460 set the target from a source-declared footprint: 52,480 B of local data share per workgroup against the 65,536 B device line, therefore exactly one workgroup resident per compute unit. The executed kernel says otherwise. Every one of the 124 launches of our attention kernel in the shipped-wheel trace prints zero local data share:

    kernel_sdpa_flash_wmma<hip_bfloat16, true, 128, 64, 64>   (r411 shipped trace)
      launches                    = 124   (31 per pass x 4 passes)
      LDS_Block_Size              = 0     on all 124 launches (single distinct value)
      Scratch_Size                = 288 B
      VGPR_Count                  = 192   Accum_VGPR_Count = 0   SGPR_Count = 128
      Workgroup_Size_X            = 128   (4 waves)
      Grid_Size_X                 = 3072  => 3072 / 128 = 24 WORKGROUPS PER LAUNCH

So the residency arithmetic in RULING-4460 (52,480 + 13,056 = 65,536) does not describe the binary that was measured, and the "halve the footprint to 32,768 B" target is VOID. The trace is the shipped reality; the 52,480 B figure is either a declaration the compiler did not materialise or a different code path, and R415 must name which at file:line.

## 2. What the traces do show: the work is spread over 10.7x fewer workgroups

Both engines run 128-thread workgroups with zero local data share on this call. They differ in how many independent workgroups each launch creates:

    OURS   kernel_sdpa_flash_wmma      grid_x= 3072  workgroups= 24  VGPR=192  LDS=0  ms/launch=0.6857445 (corrected) / 0.7753 profiled
    REF    flash_attn_ext_f16 prefill  grid_x= 8192  workgroups=256  VGPR=256  LDS=0  ms/launch=0.1115263
    REF    flash_attn_ext_f16 decode   grid_x= 7680  workgroups=240  VGPR=256  LDS=0  ms/launch=0.1822045

    workgroups per launch   reference / ours   = 256 / 24          = 10.6667x
    work per workgroup      ours / reference   = 10.6667x  (same job, one attention op per layer, 31 vs 32 launches per pass)
    cost per launch         ours / reference   = 0.6857445 / 0.1115263 = 6.1487x   (prefill leg, leg-split banked at a4049192)
    per-workgroup efficiency = 10.6667 / 6.1487 = 1.7348x   -> OUR INNER LOOP IS 1.73x MORE EFFICIENT PER WORKGROUP; THE WHOLE DEFICIT IS DISTRIBUTION

That closes the mechanism question R412/R413 were sent to answer, without a build: the deficit is not local-data-share residency (zero on both sides), not call count (equal, 31 vs 32), and not the inner loop (we are 1.73x better per unit of work per workgroup). It is that our launch creates 24 workgroups where the reference creates 256 for the same job.

## 3. Caveats that travel with this

- The 6.1487x cost contrast is cross-session (our figure from today's profiled session, inflation-corrected by our own measured 1.1185992; the reference figure from the 12-20 r87 bank at its own profiled state, uncorrected). Both-profiled 6.66x and both-corrected 6.28x bracket it; the conclusion does not depend on which is used, because the geometry ratio (10.6667) is a launch-field count, not a timing figure.
- The workgroup counts are read from the launch fields of the two traces; the equal-work premise rests on the same job (same model, same 978-token prompt, one attention op per layer) and on causal masking being enabled on both sides, which R415 must confirm at file:line for our kernel.
- No wall percentage moves in this note. The graded board stays as accepted in RULING-4455 (phi4-mini 112.4325 ms = 90.52 per cent, region `prefill-region-B` pending the operator's region ruling).
