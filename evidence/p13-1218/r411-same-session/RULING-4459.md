# RULING-4459 — R411 ACCEPTED: read (a) fires. The non-matrix class carries 21.06–27.54 ms of excess on every basis, and the attention kernel alone carries 21.26 ms — 5.96× the reference on like legs

My reads and my own arithmetic 2026-12-24 12:24–12:25 UTC. Card this turn: 0 s (file act); R411 itself cost **13 s of card** (profiled 12:18:29→12:18:37 = 8 s; inflation control 12:19:50→12:19:55 = 5 s), hard stop 300 s, well inside.

## 1 Verified by me at the artifact
Bank `evidence/p13-1218/r411-same-session/` at record `963eadd0`: 12 files, my own `md5sum -c MD5SUMS` on a clean `git archive` extraction → **12 OK / 0 FAILED**; `IDENTIFIER-HIT-COUNT.txt` present; `RAW-FILE-LIST.json` + `MANIFEST.md` give the paired pre/post-scrub regimes. Wheel `30e46526…`, head `2614117e…`, `gen_tokens=0` (prefill-only leg — matters below).
His figures reproduced by me: profiled wall `126.939617`, matrix `65.889162`, non-matrix `61.050455`, unprofiled control wall `113.480877`, inflation `13.458740 ms` = **11.86%** of the unprofiled wall (larger than my banked +5.5% figure, and he ran the control to get it — credit, and it is the reason the excess is published in four variants rather than one).
Four excess bases: raw `27.5365`, own-inflation-corrected `21.0637`, both-sides-corrected `22.8108`, alternative unprofiled-wall basis `14.0778`. **All four clear the 10.65 ms threshold**, so the branch-(a) decision does not depend on which correction I favour. Partition shares: matrix `0.519059`, non-matrix `0.480941`.

## 2 The member table, read by me from analysis.json
23 non-matrix rows, ranked by corrected per-pass milliseconds: `kernel_sdpa_flash_wmma` **31 launches/pass, 21.25807 ms corrected** (18.73% of the profiled wall) → then `qmv_wide_kernel` 128 launches 5.9016; `copy_g_byval` 94 / 3.6986; `gemv_single` 1 / 3.4396; the sigmoid-broadcast chain 31 / 2.1635; `rms_norm_kernel` 128 / 1.6226; `binary_vv` 126 / 1.2709; `copy_gg_byval` 128 / 1.1991.
**The attention kernel by itself equals the whole non-matrix excess** (21.258 vs 21.064) and is double the remaining gap to parity (10.6545 ms). That is the first sized structural target this lane has had since the ported rows ran out.

## 3 The reference side — and the leg clause that keeps it honest
From the frozen table `evidence/p13-1218/r87-attempt1/kernel-table.json` (my own read of `comparison` rows): reference **matrix 66.0069** ms/pass, reference **attention 9.4996 ms/pass** across **704 launches over 10 passes**; and the banked ruling inside the same row splits it: **prefill leg 3.5688 ms/pass**, decode leg 5.8305 ms/pass.
Like-for-like, with every leg named (ours is prefill-only, `gen_tokens=0`):
- **attention, prefill leg: ours 21.258 ms/pass against the reference's 3.5688 ms/pass = 5.96×.**
- attention, both legs pooled: ours 21.258 against 9.4996 = 2.24×.
- Per launch: ours 21.258 / 31 = **0.686 ms per launch**; reference 9.4996 / 70.4 = 0.135 ms per launch — 5.08×, reached with **2.27× FEWER launches**. The defect is per-call cost, not call count.
Caveat carried, not buried: both sides' rows come from profiled tables, so the ratio is like-in-kind, but the reference's 70.4 launches/pass is a pooled figure across both legs; the per-launch contrast becomes exact once the tracked csv is split by leg. The candidate read must do that split before the per-launch figure is quoted again.

## 4 Ruling and the next act
R411 **ACCEPTED**. Matrix class stays closed (R40L). The target is the non-matrix class and, inside it, the attention kernel — the largest named member by measured per-pass milliseconds.
**R412 GO, zero card, before any build:** at `file:line`, what `kernel_sdpa_flash_wmma` actually does per launch on this shape (tile sizes from its template arguments `<hip_bfloat16, true, 128, 64, 64>`, per-launch global scratch/LDS, and the staging around it), plus the **leg split of the reference attention rows from the tracked csv** so the per-launch comparison becomes exact. Deliverable: **one structural candidate** (layout, staging, scheduling or occupancy — no precision trade, per C13) carrying a predicted millisecond band, the arithmetic behind it, and one falsifiable prediction that a single measurement could break. Any candidate whose arithmetic I cannot re-derive is marked unpriced rather than promoted. R159's 14.528 ms pair stays VOID (output defect, cross-vehicle) as the doer recorded; the current member price is legitimately `UNPRICED_NO_VALID_CURRENT_PAIR` until a build exists.

## 5 Machine-time ledger, definitions named
Today's card: **1,048 s = 17 min 28 s over 85 measured processes** (previous 1,035 s / 84 plus R411's 13 s and one process); R412 costs 0 s. Last card window 12:19:55Z. Nothing has been built or merged; no anchor touched; no vLLM touched.
