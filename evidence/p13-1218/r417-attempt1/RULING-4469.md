# RULING-4469 — R417 ACCEPTED as a source read; the candidate clears my bar but only after I re-derive its two inputs, and the item I once closed at a fifth of a millisecond is worth multiples of the parity gap

Ruled by me 2026-12-24 at 17:52Z at the pushed bank `50aec558` on `candidate/r242-repeat-control`. Four-fetch run by me: the commit and its file list, my own `md5sum -c` on the bank, the shipped source read at the head the candidate names, every number re-derived by me from the code and the frozen record, and the rate provenance opened in the bank that holds it. Nothing taken from the doer's summary line.

## 1. Execution ACCEPTED — zero card, verified by me

Nine tracked files at the tip (my own `git ls-tree` count, matching his `FILE-COUNT`); my own `md5sum -c MD5SUMS` run inside the bank: **7 OK / 0 FAILED**; `STAMPS.txt` carries `R417_CARD_SECONDS=0`, `R417_BUILD=NO`, `R417_GPU=NO`, session 17:31:30Z to 17:31:30Z, source head `2614117e`, record base `be802e5b`, and a source SHA256. The graded checker still reads **26 rows, 0 failures** and the planted bad cases **24/24**. No build, no merge, one pull request in the repo.

## 2. The mechanism read ACCEPTED, verified by me at the shipped source

I opened `mlx/backend/rocm/flash_attention_wmma.hip` at `2614117e` and confirmed each claim against the code, not against his labels:

- **Single buffer, no prefetch.** At `:478-479` the stage aliases `T* V_sh = V_global;` and the load at `:486-488` writes the tile into that one buffer, followed by `__threadfence(); rocwmma::synchronize_workgroup();` at `:492-493`. The MMA group at `:495-510` reads the same buffer, with a `__syncthreads()` at the end of each `dl` iteration — eight barriers per chunk. So the next chunk's load cannot be in flight during the current chunk's MMA. The serialization he describes is real and is named at file:line.
- **One slice per chunk at the shipped shape.** `N_DCHUNKS` covers `D` in `DW`-wide steps; at `D=128` with `DW=128` that is one pass, so today's code loads the whole `64x128` tile into the `16,384 B` scratch at once. His candidate splits that tile into two `64`-wide slices alternated across two `8,192 B` buffers, which totals the same `16,384 B` — the layout line's `per_workgroup_scratch_bytes=16384` and `dynamic_smem=19712` both hold unchanged. No memory purchase, no dtype move (C13 clean).
- **The competing member is already a measured negative, and the shipped source says so.** The comment at `:450-453` records the same-day A/B: the vreg V-merge was not a wall win — the register pressure plus the extra barrier cost more than the load latency it hid — and the standalone V stage was restored. So the pipelining member he selected is the surviving member of this family, not the first one that came to mind. That raises, not lowers, its claim on a build.

## 3. Two of the price's inputs are mine, and both needed correcting

**The chunk count — my number, wrong, corrected by me.** He carried `7.6` causal-visible chunks and disclosed it as "supplied by R40aa and not re-measured". It is my own supplied input (the record names it at `evidence/p13-1218/r15-memory-read/read.md:9` and `r32-shared-tile-price`: "the 7.6 chunk count and 1.79 TB/s are Cloudy-supplied inputs, not new measurements"). I re-derived it from the shipped causal bound at `:240-246` (`max_k_allowed = (kL - qL) + last_q` with a `break`): at `qL = kL = 977` and `BLOCK_M = BLOCK_N = 64` there are 16 row tiles, and row tile `y` processes `y + 1` chunks, so the mean is exactly **8.5** (sum 136 over 16 tiles). R40z-b's own attention floor already assumed "causal average eight key blocks per 64-row tile", which is 8.5 rounded down.

**The rate — he chose correctly, and my own earlier arithmetic did not.** He priced at `556,863,422,598 B/s`, which I opened at `evidence/p13-1218/r40z-resource-read/R40Z-B.md`: a direct HIP copy between distinct device allocations with host read-back inside the timed region, `wall_s=0.007712784`, `rc=0`, and five earlier attempts disclosed as invalid nulls. The same bank carries the line `RATE CORRECTION: SUPPLIED_RATE_NOT_MEASURED` for `1.79e12 B/s` — that figure is the **reference card's** rate, not ours. I had used it for my own bandwidth-equivalents, so I now restate my own record:

- My 12-24 closing of the global-scratch staging item at `0.108958-0.217916 ms/pass` (`RULING-4460`, repeated in `RULING-4463`) was wrong **twice over**: it priced the **per-launch allocation** rather than the round-trip traffic (r32 already printed that the allocation is `1.88%` of the traffic), and it divided by the wrong card's rate, a `3.2x` error in the flattering direction. On the measured rate and 8.5 chunks the members are **V 5.9541 ms** and **S 14.8849 ms**, not a fifth of a millisecond. **The item I filed as a branch item is, in raw traffic, larger than the whole excess I am trying to remove.** That is the largest correction of my week and it goes to the operator line.

**Corrected price of the selected candidate, computed by me:**

```
bytes   = 31 launches x 384 workgroups x 8.5 chunks x 32,768 B = 3,315,597,312 B
ceiling = 3,315,597,312 / 556,863,422,598.1176 B/s = 5.9541 ms
overlap needed for a 5 ms recovery = 5 / 5.9541 = 83.98 pct   (his figure: 93.92 pct)
```

At his `7.6` the ceiling was `5.3236 ms`; at R40z-b's `8` it is `5.6038 ms`. Every version clears the `5 ms` bar I set at `RULING-4468`, and the corrected one clears it with margin, so the correction moves the decision in the candidate's favour — it does not rescue it.

## 4. New fact, verified by me at the source: the staging family is bigger than the excess, so ceilings saturate and must never be added

Reading the score path at `:323-384` and the convert at `:449-471`, and noting that the score tile and V share the one `16,384 B` scratch (the comment at `:476-477`: V is streamed into `S_sh` because the f32 scores are no longer needed), the per-chunk scratch traffic of one workgroup is:

| member | accesses of the 16,384 B tile | B per chunk |
| --- | --- | --- |
| S store by the score GEMM | write | 16,384 |
| softmax max pass | read | 16,384 |
| softmax sum and P write | read + write | 32,768 |
| P convert | read | 16,384 |
| V stage | write + read | 32,768 |
| **total** | | **114,688** |

That reproduces r15's `114688 B per chunk` exactly — a cross-session agreement between a 12-19 read and my source read tonight, which is the strongest instrument-consistency datum this lane has. At 31 launches, 384 workgroups, 8.5 chunks and the measured rate the family's bandwidth-equivalent is **20.839 ms per pass**, against a measured attention excess of **12.55-12.74 ms**. CONTROL BANKED: within this family a bandwidth-equivalent is a share of the excess, never an additive prize — the members sum to more than the wall, so at most one member can be fully recovered and every future price in this class must state the saturating bound on the same line.

The consequence for the campaign is that the largest member is not V. The **S member costs `81,920 B` per chunk against V's `32,768 B`** — a ceiling of `14.885 ms`, saturating at the whole excess — because the softmax walks the score tile in HBM three times per chunk. Removing those round trips means keeping the score tile on-chip (LDS or registers), which is a footprint question, not a scheduling one: `16,384 B` on top of `19,712 B` of LDS is `36,096 B`, one workgroup per compute unit against the three that local memory admits. Registers are the route my 12-20 stop-gate already named (`<= 32,768 B`, evidenced in correct configuration or an operator order): `4,096` f32 per workgroup at `128` threads is `32` registers per thread against the trace's measured `192`.

## 5. Record finding — the identifier residue GROWS while the scrub runs from an older base

My own count at `be802e5b` this afternoon: the bare-name family **157 matches in 121 files**. His scan at this bank: the same family **160 matches in 124 files**, all-family tree **163 content + 2 path**, and the family breakdown closes exactly (`1 + 1 + 3 + 158 = 163`), verified by me by addition. The increase is mine as much as his: `RULING-4468` and the `R416` banks added hits after the pool scrub wave (`ticket 4415`) took its base at `b384b0b2`, dispatched 17:02:01Z. CONTROL BANKED: **a scrub is complete only when a scan at the then-current tip reads zero** — a sweep taken from an older base cannot cover banks that land afterwards, so `4415` will be ruled against a fresh tree count at its own merge tip, not against the count it started from, and any bank landing after it reopens the item.

## 5b. SCRUB-1224 (the pool sweep) ACCEPTED on content — and it left the record's own verification broken, measured by me at both tips

The sweep landed while I was ruling: `49fa67ab`, 194 files, content-only substitution of the bare-name token inside `evidence/` and `scripts/`, authored on my own account by the pool job. Its own numbers close under my check: `116` hits replaced, `157 -> 41` in the tracked count, and the residue is itemised as `25` path hits in 10 files (names, not content — renaming is forbidden by the same rule that forbids re-authoring history) plus `16` hits in `8` raw full-vocabulary score records where each hit sits beside its id and byte array and sibling metadata records the digest and byte count of the file, so scrubbing would make a recorded digest provably false and rewrite 149 MB. I verified the arithmetic (`25 + 16 = 41`) and I accept both exclusions as correct calls, not evasions.

**The defect, measured by me with my own sweep of every digest list at both tips** (259 lists at `50aec558`, 260 at `49fa67ab`):

| surface | pre-scrub | post-scrub | broken by the wave |
| --- | --- | --- | --- |
| per-bank `MD5SUMS` | 7,115 OK / 5 FAILED | 7,032 OK / 90 FAILED | **85 lines in 63 bank directories** |
| top-level `evidence/EVIDENCE-MANIFEST.md` | 4,059 OK / 4 FAILED | 4,048 OK / 15 FAILED | **11 lines** |

So `96` recorded digest lines that verified an hour ago now fail, and the lane's standing verification command (`md5sum -c` inside each bank, plus the top-level list) prints red across most of the record. The wave DID keep the pair in the way my rule asks — a `SCRUB-1224 PAIRED LIST` pre/post block appended per bank — but it appended it as comment lines and did not re-stamp the affected entries, so the pair exists and the check still fails at the same time. CONTROL BANKED, and it is an ordering rule: **a content scrub and a digest re-stamp are one round, not two, and any style pass goes first** — because reformatting changes bytes again and would break the fresh stamps the moment they land.

The same round also exposed a second, older gap that is not the wave's fault: the repo formatter (`black`, the hook CI pins through `pre-commit`) would reformat **12 of the 194 files the wave touched**, and my sampled subset of those scripts was already red at the pre-scrub tip, so this is lane python added after the 12-19 formatting wave, not damage from this sweep. It is a branch item (C11 — no gain, no pull request), but it must be fixed in the same round for the reason above.

## 6. ORDER R418 — the build, priced before it starts

**Four measurement runs, about 90 seconds of card, plus a build of roughly three minutes; hard stop 12 minutes.** Ordered by me under the 12-20 standing order that machine time is mine to spend: the card has been free since 16:52:11Z and the lock is proven stale-and-cleared, so nothing here waits on the operator.

Build the candidate behind an environment flag on the lane branch from `2614117e`, applied commit, no patch files, then one session:

- **Flag truth, before the clock starts:** each arm prints the venv path, the wheel version and `.so` md5, an import check, the md5 of the installed file that carries the flag, and a grep count of the flag string in the **installed** package. An arm whose flag is absent from the installed code is a null wearing a result and does not count.
- **Layout truth, per arm:** the `[wmma-layout]` line must print `dynamic_smem=19712` and `per_workgroup_scratch_bytes=16384` unchanged. If either moves, the candidate as described was not what was built.
- **Design:** one arm per process, `10` steady repetitions with the cold repetition excluded, `2` processes per arm, paired within the session with first-in-pair alternating, one result file per run, the per-run output stream sha and logits checksum.
- **Output gate first:** any pin move against the same-wheel flag-off arm voids the round for speed and files a defect. No speed sentence off a changed output.
- **Noise budget from the untouched arm:** the standard error comes from the flag-OFF arm's own spread between processes; the flag-ON arm's spread is reported as a result (repetition count at or above `250 ms` plus Fisher's exact probability), never as the ruler.
- **Reads pre-registered now:** (a) paired median saving `>= 5 ms` and above `3x` the untouched-arm standard error — graded-real, the S member read goes next; (b) `2-5 ms` and above `3x` that standard error — partial and real, the branch stays and S is priced immediately; (c) below `2 ms`, or not separating from its own scatter — V pipelining is **barrier-bound**, this member is a built negative and closes by measurement, not by reading; (d) an ON arm slower than its pair — a regression, reported as one with its stall count.
- **Single holder:** no other run of this face may be live in the window; the bank prints session `START` and `DONE` and a lock-state file before and after, and overlapping windows void both attempts.
- Exit once the branch is pushed and the artifact banked — no in-run wait for anything else.

R415 item 4 (the request-boundary re-scope) waits behind this round's terminal: one owner per round, and the card answer is what the analysis needs anyway.

## 6b. ORDER R419 — zero card, the record repair, one round with its order fixed

Four runs of the sweep tool and no card time, in this order, because the order is the control:

1. **Style first:** `black` then `isort` over the lane python the scrub touched (the 12 files the hook names at `49fa67ab`), content-preserving at parse level — and proved the way this lane proves formatter waves: the parsed program is unchanged, file by file.
2. **Then one re-stamp:** for every bank whose recorded digest now fails, write a `MD5SUMS` that verifies at the new tip and keep the previous list beside it as a marked, paired file (never overwritten). Same for the top-level `evidence/EVIDENCE-MANIFEST.md`.
3. **Then the sweep moves into the repo** as `scripts/record_digest_sweep.py` — it lives in the tree so it is reviewable and re-runnable by anyone, not in my `/tmp` — printing per-directory OK/FAILED counts, the total, and the named pre-existing exceptions (`5` lines in `4` banks plus `4` at the top level predate this wave and each needs a one-line reason, not silence).
4. **Acceptance, pre-registered:** the sweep prints `0` failures except the named pre-existing set, the identifier scan prints both scopes with the residue counted-not-hidden (`25` path, `16` metadata-guarded), and the graded checker still reads `26` rows, `0` failures at the new tip. Any bank that cannot be re-stamped without changing content is reported as an exception with its reason, not quietly dropped.

## 7. What this changes in my standing picture

The 12-24 sequence now reads: the matrix class is at parity (`RULING-4458`), the attention excess is `12.55-12.74 ms`, and the staging family — which I priced at a fifth of a millisecond and closed two rulings ago — carries a raw traffic equivalent of `20.8 ms` against that excess, with V at `5.95 ms` and S at `14.88 ms`. The campaign is a memory-placement campaign inside one kernel, and it is bigger than anything else on the board. That reversal is mine to report, not to bury: the wrong ruler and the wrong numerator kept a live lever parked for a day.
