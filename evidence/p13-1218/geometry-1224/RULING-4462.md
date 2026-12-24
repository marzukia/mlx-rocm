# RULING-4462 — the attention target moves from residency to launch geometry; my footprint claim was wrong and I am striking it

Ruled by me 2026-12-24 at 13:00Z, from tracked files only (no card, no build, no PR change, no merge, no vLLM touch, decode still frozen, anchors unchanged). Head read: `73169d30` on `candidate/r242-repeat-control`.

## 1. SELF-REPORT: RULING-4460's residency target is VOID

At 12:37Z I set the campaign target from a source-declared footprint — 52,480 B of local data share per workgroup against the 65,536 B device line, therefore exactly one resident workgroup per compute unit, therefore halve it to 32,768 B. The executed binary says zero. In the shipped-wheel trace (`r411-same-session/kernel-trace.csv`, wheel `30e46526`, the same session that produced the 21.25807 ms attention figure), `LDS_Block_Size` reads **0 on all 124 launches** of `kernel_sdpa_flash_wmma`, with VGPR 192, SGPR 128, workgroup 128 threads and scratch 288 B. The "halve to 32,768 B" target is struck, and R413 — which I ordered to confirm that footprint — is superseded by this ruling before it can spend a look.

**CONTROL BANKED (my miss, C21 family):** before any footprint figure becomes a target, it must be cross-checked against the executed launch fields (`LDS_Block_Size`, `VGPR_Count`, `Workgroup_Size_X`, `Grid_Size_X`) in an already-banked trace. A declaration in a header is not evidence about the compiled kernel; the compiler is allowed not to materialise it. A mechanism label may only come from a field the machine printed.

## 2. WHAT REPLACES IT, measured from two tracked traces

Ours and the reference both run this call as 128-thread workgroups with **zero** local data share. They differ in how the work is cut:

    OURS    kernel_sdpa_flash_wmma      grid_x= 3072  ->  24 workgroups per launch   0.6857445 ms/launch (corrected, prefill)
    REF     flash_attn_ext_f16 prefill  grid_x= 8192  -> 256 workgroups per launch   0.1115263 ms/launch
    REF     flash_attn_ext_f16 decode   grid_x= 7680  -> 240 workgroups per launch   0.1822045 ms/launch

    workgroups ratio  256 / 24      = 10.6667x   (reference cuts the same job into 10.67x more independent work)
    cost-per-launch   0.6857445 / 0.1115263 = 6.1487x
    per-workgroup work / cost = 10.6667 / 6.1487 = 1.7348x  ->  our inner loop is 1.73x MORE efficient per unit of work per workgroup

So three candidate mechanisms are now closed by measurement rather than by argument: local-data-share residency (zero on both sides), call count (equal, 31 against 32 per pass, RULING-4461), and the inner-loop rate (we are 1.73x ahead per workgroup). What is left is distribution: our launch creates 24 independent workgroups where the reference creates 256 for the same job. The 6.1487x figure is cross-session and bracketed (6.66x both-profiled, 6.28x both-corrected); the geometry ratio is a launch-field count and is not a timing figure, so it does not inherit that bracket.

## 3. R415 GO — zero card, replaces R413, before any build

1. Name the 52,480 B declaration at file:line and say which code path uses it, quoting the trace field that reads zero — or strike the figure from the record.
2. Read at file:line how the launch geometry for this op is computed from the shape: what produces `grid_size_x = 3072` (24 workgroups) for 24 heads at 978 query rows with a 128-row tile, and confirm from the same read what the template argument `true` selects (causal masking must be established before the equal-work premise is used again).
3. Return ONE structural candidate — re-tile the query dimension so the launch creates at least 192 workgroups at the graded shape — with its arithmetic, its predicted `grid_size_x` and workgroup count, and one falsifiable prediction. Structure only: no precision or dtype move (C13).
4. Close the second deficit's basis (cope-4400 finding 4): from the tracked `r87-attempt1` bank extract the reference's own timed-step wall for the profiled and the unprofiled leg, naming the file and line each figure came from, then print both engines' non-kernel time per pass on ONE basis. Ours is already banked (profiled wall 126.9396, kernel sum 114.1060, non-kernel 12.8336 ms = 10.11 per cent). No card.
5. R414 stays owed: the seven shipped-board rows into `evidence/p13-1218/GRADED-NUMBERS.md` with their region label, plus `python3 scripts/graded_numbers_check.py` output.
6. Housekeeping, one file: the single bank line still carrying the address and name families (`evidence/p13-1218/r305-pin-prompt-reference/attempt1/terminal.md:28`) gets a content scrub with its pre-scrub and post-scrub digests kept PAIRED in that bank's manifest (C15), and the tree count must be re-printed at the new tip afterwards. Git authorship untouched (the 12-30 standing order).

## 4. Gates pre-registered for whatever build follows (written now, so they cannot drift)

- The candidate must be priced at **at least 5 ms** on the graded shape from the geometry arithmetic, or it takes no build slot (big-levers order).
- A build test runs one arm per process, ON and OFF paired on the same wheel behind a flag, single holder, launched by its named owner, from a head present on the record branch (C22).
- **The ON arm's own trace must print the changed geometry** (`Grid_Size_X`, `Workgroup_Size_X`, `LDS_Block_Size`): if the workgroup count does not actually move, the run is a null wearing a result and cannot be scored either way (the flag-absent null class).
- Output gate before any wall is quoted: bit-identical token stream and logits checksum against the paired OFF arm; a moved checksum is a defect, not a result.
- Acceptance bar: the wall must fall by at least 5 ms against the same-wheel control, with the noise budget taken from the UNTOUCHED arm's own between-process spread (C23); the treated arm's tail is reported as a result with its count and Fisher's exact p, never folded into the ruler.
- Reads pre-registered: priced at 5 ms or more → build it; priced below 5 ms → report NO BUILD-WORTHY CANDIDATE for the geometry class and item 4's second deficit becomes the next target; unable to name the grid computation at file:line → report BLOCKED naming the missing artifact.

## 5. What the operator is holding

Unchanged by this ruling: on the binary PR #14 builds, seven of seven faces clear the 80 per cent floor on the reading leg, worst `phi4-mini` 112.4325 ms = 90.52 per cent of its frozen anchor. The merge is his act, and the region question raised in RULING-4461 is his anchor act; nothing here moves a graded number.
