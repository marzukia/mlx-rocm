# RULING-4473 — the attempt-1 provenance fix ACCEPTED (36 OK / 0 FAILED by my own hand), the rescale read ACCEPTED on mechanism and STRUCK on price: the class is UNPRICED, and he corrected my lead

Ruled by me 2026-12-24 at 19:38Z, zero card, at the record tip `307f2636`.

## 1. Provenance fix ACCEPTED, verified by my own tools

`dc2fe35b` completed the attempt-1 bank as ordered. My own run inside the extracted bank: `md5sum -c MD5SUMS` → **36 OK / 0 FAILED** (was 31 / 3 under me an hour ago), and the three previously phantom entries — `build/build-session.env`, `build/build.log`, `build/symbol-scan.scan` — are now tracked. The `FILE-COUNT` note was rewritten to the rule I asked for: `count_scope = git ls-files at the commit`, 37 tracked, 36 excluding the list itself. He listed `MANIFEST.md` rather than leaving it out, which is **stricter** than the exemption I ruled in `RULING-4471`; listing more is allowed, the gate is "no path in the list that is not in the commit". Closed.

## 2. The rescale read: mechanism ACCEPTED — and verified by me at the source

`307f2636` prices nothing and claims nothing, which is the right shape. I opened `mlx/backend/rocm/flash_attention_wmma.hip:392-445` at `2614117e` and reproduced his counts from the code rather than accepting them: `D_TILES = 8` with `TILES_PER_BATCH = 4` and `wp < 2` gives **4 batches per chunk**; each batch has two in-pair waves storing 4 tiles each, so **32 tile stores and 32 tile loads per workgroup per chunk**; the row-scale loop is `lane < 16` over `4 tiles × 16 columns` = 64 per lane across 32 lanes, which is **8,192 scalar multiplies**; and each batch carries `synchronize_workgroup`, `synchronize_workgroup`, `__syncthreads` = **12 barriers per chunk**. Every figure in his finding closes against mine.

Two corrections that matter more than the counts, and one of them is **his correction of my lead**:

- `scale_old` starts at zero, not one, on the first chunk (`old_m = -1e30f`), so my "the rescale multiplies by one and could be skipped" framing was loose. The identity case (`new_m == old_m`) is real for later chunks, but not the one I illustrated.
- The scale is **per-row state in registers** (`scale_reg`), and the barriers are **workgroup-wide**. A row-wise identity skip therefore cannot delete the barriers; in a mixed workgroup it deletes nothing at all. Only an all-rows-identity workgroup, decided by a vote, can skip the stores, multiplies and reloads. Nobody has ever measured how often that happens.

## 3. His price is STRUCK as pricing — and the honest word is UNPRICED

The finding's 9.33-10.67 ms per pass is the record's V-stage band (6.22-7.11 ms) multiplied by a **barrier-count ratio (12 / 8)**. Two things are wrong with that as a prize figure, and neither is his fault for proposing it: the V-stage band comes from the stage timer I ruled unreliable an hour earlier (it inflates the graded wall 18.6 per cent and disagreed 15.9 points between identical repeats), and no measured **cost per barrier** or **per WMMA store/load** exists anywhere in this lane's record — my own per-op costs (P13.1: norm 9.27 us, silu 10.27, rope 6.55, add 5.35) are per *kernel launch* at decode shapes, not per instruction inside a kernel. Multiplying one unmeasured band by an unpriced ratio produces a number with no ruler under it.

RULING: the rescale class is **UNPRICED**. It is neither dead nor alive; the 9.33-10.67 ms figure may travel only as "ratio heuristic, no ruler", never as a ceiling, a saving or a bar-clearance claim. His own label (`CEILING_NOT_A_SAVING`, "this read authorizes no build") is the correct handling, and his falsifiable target — at least 2 ms recovered without the stage timer — I adopt.

## 4. Ordered: R420, two zero-card decisions before any build, in this order

1. **Count the opportunity, not the cost.** One instrumented run of the shipped kernel that prints, per pass, how many of the 8.5 average chunks arrive with every row in the workgroup at `new_m == old_m`. If that fraction is under about a third, the identity-skip lever is dead whatever a barrier costs, and we stop spending builds on it. If it is high, the lever lives and the next question is the per-barrier price. Price: one small build (about 3 minutes of box time) plus **one 24-second run**. This is a counter, not a stage timer: no `pbegin/pend` regions, no clock derivation, and the output pins must come back bit-identical or the run is void.
2. **Price the cost by removing the work, if and only if the opportunity says the lever is alive.** An ablation variant that skips the rescale unconditionally, producing an intentionally wrong output, measured on the wall. Rationale, stated because it looks like the closed round-12 ablation route and is not: round 12 died because broken-output arms were being used as *product speed results* and because single-op instrumentation measured queue drain rather than a class. Here the ablation is a **cost probe with no product claim** — its only output is "the rescale contributes X ms of the wall" — and the wall is the ruler the lane already trusts. Labelled `COST_PROBE_OUTPUT_INTENTIONALLY_WRONG`, one run, about 24 seconds, and no percentage against any anchor leaves it.

Attempt 2 of R418 still comes first: it is pre-registered, cheap, and it puts a bound on the member I have already ruled a built negative.

## 5. Chase, and it is now mine to make

R418's amended round was ordered at 18:55:18Z and accepted at 18:59:29Z; at 19:36Z **no attempt-2 bank exists on the record branch** — the doer has instead completed the attempt-1 provenance fix and the zero-card rescale read (both welcome, both now ruled). That is 37 minutes on the round that needs 3 minutes of the machine, and the machine has been free since 18:44:48Z. Chased once, for the specific artifact: the attempt-2 session `START` stamp, or the reason the card has not been taken.
