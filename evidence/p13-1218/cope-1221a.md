# COPE 4176 — R121–R138 attention re-tile judgement (2026-12-20 22:03Z → 2026-12-21 00:40Z), mlx-rocm, cloudy's ruling

## VERDICT: WEAK

The defect localisation (A1/A2) survives the attack and is the one part of the ruling that holds up: the rescale step is where the gross error first appears, and the CPU reference is faithful enough to support that. The mechanism that was reported as closing (A3, fleet 1045 "closes on arithmetic", "which is why shipped is bit-exact and the re-tile goes gross only from the second K-block iteration") is an unverified causal link: the byte arithmetic is right, but no banked artifact shows where an out-of-window LDS write lands, and nothing in the bank separates it from three other sites in the same block that also fire first at k=1. The graded arithmetic (A6) is exactly right but is built on a cross-wheel number the record itself flags as not measured on this lineage. The round discipline (A7) is BROKEN: the cheaper path was available at 22:56Z from an artifact already banked, and three rounds (R129/R131/R135, 2,214 s of wall) were provably no-ops before any of them was built.

---

## PER ASSERTION

### A1 — first gross at k=1, k=0 clean — FOLLOWS, with one overstatement

Source read: `git show daad073:evidence/p13-1218/r137-reread/{heads_single.json,rows64.json}`; `.../scripts/r137_reread.py` (floor and bucket logic).

- heads_single `floor`=0.0078125, 10x = 0.078125. k=0 max residual 0.02291727110229491 / 0.01929855264892577 / 0.02521371505371084 (groups 0-31 / 32-63 / 64-127) → max 3.23x the floor, `beyond_10x_floor_count`=0 in all three ✓. k=1 max 7.6906890869335935 = 984.4x floor (32-63, 256/512 = 50.0% of records beyond 10x) and 7.687244891854248 = 984.0x floor (64-127, 512/1024 = 50.0%) ✓. `first_gross_k_by_row_group`: 0-31 null, 32-63 k=1, 64-127 k=1 ✓.
- rows64 `floor`=0.015625, 10x = 0.15625. k=0 max 0.018710140209960535 (1.20x) and 0.020534873133972176 (1.31x), 10x count 0 ✓. k=1 max 12.200498577392578 = 780.8x floor, 256/512 = 50.0% ✓. Group 64-127 has no records (rows=64) ✓.
- "every row group that runs more than one iteration": group 0-31 carries k=0 records only (512 = 32 rows x 16 columns of d=0) — it never iterates twice, so the claim is not contradicted ✓.
- The floor is not hand-picked: `r137_reread.py:36` reads it from `run/analysis/<case>.json:accumulator_tile.reference_floor`, which `r136_analyze.py:130-131` loads from a banked shipped-path file (`r133-reread/<case>.json`, field `shipped_reference_floor_max_abs`). So the 10x bar is a known-good envelope x10, not a threshold fitted to this case's own k=0 data. Not circular.

OVERSTATEMENT: "iteration k=0 is clean". At k=0 the accumulator is not bit-equal to the reference in 498/512 (0-31), 512/512 (32-63) and 1024/1024 (64-127) records, and its max residual is 3.23x the shipped envelope. "Clean" is a 10x-threshold statement only. Yes on the k-localisation, no on the word "clean".

### A2 — reference fidelity (the load-bearing attack) — FOLLOWS

Source read: `git show 9ab7307:evidence/p13-1218/r136-operand/scripts/r136_analyze.py:37-60`; kernel `git show 8f1b30f:mlx/backend/rocm/flash_attention_wmma.hip` at 128-200 (layout/BN), 300-318 (score store), 380-446 (rescale), 448-470 (P→bf16 into KV_sh), 473-511 (V stage + `mma_sync(o_acc,...)` at 520), and the instrument dump placement at `git show 9ab7307:...flash_attention_wmma.hip` lines 520 / 529 / 566 / 591.

- Update order matches: the reference (`r136_analyze.py:56`) is `o = o*scale + block_o`; the kernel rescales o_acc at :393-444 and adds the block product later at :520. Same convention ✓.
- Block size matches the kernel under test: the reference steps 32 keys (`:44 for start in range(0, rows, 32)`) and the re-tile launches BLOCK_N=32 (launch :654 `grid_bn = retile ? 32 : BN`). Had the reference used the shipped BN=64 every multi-iteration row would be gross, so this match is what makes the k signal mean anything ✓.
- Causal mask matches (`:47 indices <= global_row`), and the k-vs-record structure the dump produces (group 0-31 one record set, 32-63 two, 64-127 four) is the causal loop bound at :233 ✓.
- Dump alignment: the ACC print is at instrument line 566, after `mma_sync(o_acc...)` (line 520) and after `pend(7)` (line 529) → the dumped value is the POST-block-product accumulator, exactly `states[k]`. Off-by-one refuted independently by the data: a one-iteration misalignment would compare a pre-P@V zero against `states[0]` (order 0.1-0.3 for these inputs, i.e. 13-38x the floor) and k=0 would be gross. It is not ✓.
- Conventions the reference does NOT model: P stays float32 (`:54-57`) while the kernel rounds P to bf16 at :461; block_o is a float32 `np.matmul` while the kernel uses bf16 WMMA accumulation order. Both are few-ulp effects and the observed k=0 residuals (≤3.23x floor) are exactly that size. They cannot produce 984x floor: with v ~ N(0,1) and near-uniform softmax (score std ≈ 0.0884 × 0.1 × 0.1 × sqrt(128) ≈ 0.010) the output scale is ~0.1-0.3, so 7.69 is ~25-75x the quantity itself, not a rounding difference ✓.
- Fragment-to-row mapping (the R136 read that was refused at fleet 1039): the k index is printed by the kernel itself, so the k-localisation does not depend on the mapping. And the mapping is now validated by data rather than by self-consistency: at k=0 all three row groups and all d tiles land under 10x the floor across 5,120 acc + 40,960 tile records; a wrong row/col permutation cannot do that. Supports the "mapping is not the defect" reading.

### A3 — LDS-overrun mechanism — ARITHMETIC YES, MECHANISM CANNOT TELL

Source read: `git show 8f1b30f:mlx/backend/rocm/flash_attention_wmma.hip` lines 128-200 (layout), 380-446 (staging), 448-511 (P/V), 575-612 (smem sizers), 640-690 + 718/731 (launch), and the route code at 583-593 plus `scaled_dot_product_attention.cpp:246`.

Recomputed, every figure agrees:
- `TILE_F32 = WT*(WT+4) = 16*20 = 320` floats; `WAVE_F32 = TILES_PER_BATCH*320`; `TILES_PER_BATCH = (D<=64)?2:4` (:395) → at D=128, 4 → 1,280 floats; two slots (`wave%2`, :413/:424/:438) → 2,560 floats × 4 B = **10,240 B** ✓.
- `o_tmp = KV_sh` (:403). `KV_sh = Q_sh + BLOCK_M*Q_PAD*Q_CHUNKS` (:183) = 32 × 68 × 2 × 2 B = **8,704 B** offset ✓.
- `sdpa_flash_wmma_smem_retile(128,32,32,64)` = (32·68·2 + 32·68)·2 = (4,352 + 2,176 elements)·2 B = **13,056 B** ✓; KV region alone = 4,352 B, staging exceeds it by 10,240 − 4,352 = **5,888 B**; the window ends at 13,056 and the staging ends at 18,944, same 5,888 ✓.
- Shipped: `sdpa_flash_wmma_smem(128,64,64,128)` = (64+64)·128·2 = **32,768 B** ✓, staging at 16,384…26,624, fits ✓. Also D=256 shipped: KV region 16,384 ≥ 10,240 fits ✓. At re-tile D=64 the overrun is smaller but non-zero: smem 8,704 B, KV region 4,352 B, staging 2×2×320×4 = 5,120 B → overrun **768 B** (which is why d64 also fails, see A4).
- Launch-site check (asked for): there is exactly one sizing call, `smem = retile ? smem_retile(...) : smem(...)` at :663-664, passed unchanged as the dynamic smem at :718 (shipped) and :731 (re-tile); `print_occupancy` (:703, called at :730) is a report only. Nothing enlarges the allocation ✓.
- What else lives in the window: nothing. S and V are staged in GLOBAL scratch (`S_global = scratch + block_linear*STAGING_FLOATS`, :190; host mirror :671-678), so the dynamic LDS holds only Q (0…8,704) and KV (8,704…13,056). Corollary: the code comment at :399-402 ("the 2-wave batch fits KV_sh alone", "overflowed … into S_sh at D=256") is stale — there is no S_sh any more, and at BN=32 the batch does NOT fit KV_sh. The overrun therefore goes past the end of the workgroup's window, not into a sibling region of its own workgroup.

CANNOT TELL — the load-bearing link. For the overrun to corrupt, an out-of-window LDS write must land on live data. The only arithmetic available says 65,536/13,056 = 5.02 → 5 workgroups per CU (the 64 KB denominator is banked: `epref-a1/epref_phi4-mini.log:2` "lds=64KB"), 5×13,056 = 65,280, so WG_n's 5,888 B tail would sit on WG_{n+1}'s first bytes — i.e. 67.6% (5,888/8,704) of the neighbour's hoisted Q — and WG_4's tail runs 5,632 B past the CU's whole LDS window. If instead the driver rounds each workgroup's LDS up to a granule, the same writes land in dead padding and are harmless, which refutes the mechanism. No banked artifact measures or prints the LDS granule or the per-workgroup LDS base: the `[wmma-layout]` line (:678) prints the request, and fleet 986 already ruled that print a launch-side calculation, not a placement. Also unruled: out-of-range LDS writes on this ISA may be dropped rather than aliased — and if they were dropped, the readback at :436-440 would return junk and k=0 would be gross (it is not), which means the round-trip is self-consistent, i.e. the same addresses come back — the very property that makes an own-workgroup clobber impossible and leaves only an asynchronous neighbour clobber, which predicts run-to-run nondeterminism while the banked flag-on outputs are byte-stable across wheels and repetitions (R127: 66 arms; R135: 11/11 identical to R124's digests).

Timing consistency, in fairness: the model does predict the observed pattern (a neighbour's staging fires after the victim's k=0 S-GEMM and before its k=1 S-GEMM; single-iteration workgroups are immune). But so does every other bug located in the rescale block, because at k=0 the accumulator is zero and any staging bug is invisible: the wrong padded-row math at :424 (`lane < WT`, `row` computed and never used), the staging row-ownership convention, or a wrong `scale_reg` per lane. k=1-clean-at-zeros is not a discriminator, and A1's own table cannot separate these four.

### A4 — three wheels byte-identical ⇒ behavioural no-ops, not an inert path — FOLLOWS (strongest item)

Source read: `sweep/analysis.json` + `sweep/flag1/<case>.json` at `d31db13` (r129-kblock-handoff), `123544d` (r131-wmma-sync), `30e6a1b`/`96018e8` (r135-pv), and `3b51a76` (r124-fullwidth-layout); route code `flash_attention_wmma.hip:583-593`, `:738-747`, `scaled_dot_product_attention.cpp:246`.

- The d128 flag1 digest `f31690f8503566e75fc32c56f3041a8931ae77f9f1b875a54afc12cd8a8fcac8` is identical on all four wheels: 92d30c5a (R124), aaf76c2e (R129 fence), 1a4cffdc (R131 matrix flush), 94f00981 (R135 layout). All 11 case digests match case-for-case across the three later wheels. So R129/R131/R135 changed nothing observable ✓.
- The flag was NOT inert. Same records: flag1 ≠ flag0 on 8/11 cases (d128 max_abs 0.425537109375 with 1,547,608 of 3,004,416 entries above 1e-3 = 51.51%; d64 0.299805; heads_single 0.346191; rows64 0.403320; rows978 0.367432; rows512 0.386230; rows128 0.408203; heads_grouped 0.410645). Route conditions permit the re-tile kernel exactly there: `supports_sdpa_flash_wmma` returns D==64||128||256 (:592) and the op routes on `wmma_supported && q.shape(2) > 4` (cpp:246); dispatch `:739-742` instantiates `<…,32,32,64>` for D=64/128/256. The three bitwise-equal cases split two ways: d32 and d96 are D fallbacks (flag genuinely inert, fleet 986/988 confirmed), while **rows32 is head_dim=128, rows=32** (verified in `r135-pv/sweep/flag1/rows32.json`) → it DOES enter the re-tile kernel, with grid y = ceil(32/32) = one workgroup and one K block, and it is bit-equal. A route-selected, executing kernel that is bit-equal only when it never rescales a non-zero accumulator.
- So the alternative reading ("the re-tile path never executed") is REFUTED BY EXAMPLE: rows32 executed under flag1 (D=128) and matched, d128 executed and differed by 0.4255 — an inert flag cannot produce both.

### A5 — R138 sizing correction — ARITHMETIC YES, no new overlap found, one hazard cannot tell

Source read: `git show dd20492 -- mlx/backend/rocm/flash_attention_wmma.hip` (the whole 40-line change) against `8f1b30f` :380-446 and :505-516.

- New constants recomputed: `KV_SH_BYTES = BLOCK_N*KV_PAD*sizeof(T)`; re-tile D=128 → 32×68×2 = **4,352 B**; `MAX_TILES_PER_BATCH = 4,352/(2×320×4) = 4,352/2,560 = 1` (integer division) → chosen batch **1**, `static_assert(2×320×4 = 2,560 ≤ 4,352)` ✓, staging 2,560 B, rounds = D_TILES/batch = 8 ✓. Re-tile D=64 → 4,352 → batch 1 (was 2, which was the 768 B overrun) ✓. Re-tile D=256 → 4,352 → batch 1, D_TILES=16 → 16 rounds ✓.
- Shipped unchanged, which is what the flag-off gate needs: D=128/256 KV region 64×128×2 = 16,384 B → MAX = 16,384/2,560 = 6 → min(4,6) = **4** (as before); D=64 shipped 64×64×2 = 8,192 → MAX = 3 → min(2,3) = **2** (as before). So the shipped codegen and its digests cannot move.
- Wave-slot overlap: the re-tile block is (32/16)×32 = 64 threads (launch :660) → waves {0,1} only, so `wave%2 == wave`: slots [0,1,280) and [1,280,2,560) B, disjoint ✓, sitting at 8,704…11,264 B, i.e. inside KV_sh and above the Q region 0…8,704 → no staging/Q overlap and no window overrun ✓.
- Loop-boundary overlap with the previous iteration's P@V reads of `P_sh = KV_sh` (:478): guarded — the d-loop ends with `__syncthreads()` at :509 and another at :516 before `pend(7)`, and the next iteration writes KV_sh first at the K stage (:270) and in staging (:413). No new hazard ✓.
- CANNOT TELL, the one thing I could not settle read-only: the `wp` loop is still `for (wp = 0; wp < 2; wp++)` and at batch=1 the second pass covers waves 2,3 which do not exist in the re-tile template, so it costs two extra `synchronize_workgroup()` per K block. Behaviourally inert (uniform barrier over 2 waves, `in_pair` false for all live waves), but R138 raises barriers per K iteration from 4 to 16 for the re-tile; no artifact prices that, and fleet 1046's own gate demands ≥ 6 ms of paired-wall gain. Not a correctness hazard, a cost that was not priced.

### A6 — graded arithmetic — NUMBERS EXACT, denominator and exclusivity WEAK

Source read: `harness/pins/llama-anchors-9070xt-1209.json` (Phi-4-mini row: prompt_n 978, prefill_tok_s 9609.1, prefill_ms 101.778); `r129-kblock-handoff/{page.md:8,terminal.md:9}`; `r116-retile/terminal.md:6,8` + `r116-analysis.json`; `r39c-join.json:95` (`cijk_gpu_ms` 67.346891); `r88-zero-card/r88_analyze.py:53-70` (the attention/matrix pool methodology).

- Recomputed from absolutes, all four published figures are right. 978/9609.1×1000 = **101.778522 ms** parity; /0.8 = **127.223153 ms** the 80% line; 978/151.137750×1000 = 6,470.918 tok/s = **67.3416%** of the 9,609.1 tok/s anchor; 151.137750 − 127.223153 = **23.914597 ms** ✓ (deficit to the 100% line is 49.359228 ms, not 23.9).
- The 151.137750 is not this lineage's measurement. The record that carries it says so in the footnote: "the accepted flag-off median is **155.2205 ms** with 5.454 ms scatter, and the **shipping wheel reference** is 151.137750 ms" (`r129 page.md:8`); `r116-retile` medians on the same face were 140.397891 / 149.098608 with 24.54 / 15.45 ms spread. On the campaign's own accepted baseline: 978/155.2205×1000 = 6,300.9 tok/s = **65.573%**, deficit **27.997 ms** — i.e. the reported figure is the flattering end of a 4.08 ms range, and a wall with 5.454 ms scatter quoted to six decimals (151.137750) is precision the data does not carry.
- The two pool figures are not like-for-like with a 151 ms wall. `34.350711` and the reference-side `9.40` / `60.68` appear nowhere in the bank as those values (grep of the daad073 tree: no hit); the nearest ancestors are `cijk_gpu_ms = 67.346891` (r39c-join.json:95, a matrix pool from a much earlier round) and the r88 methodology, which sums per-pass **kernel** ms from a profiler trace and compares a reference attention pool of 9.45 ms to our 41.72 ms (`r88_analyze.py:63-70`). Kernel-ms-vs-wall-ms is the wrong denominator, and the two pools do not cover the wall: 34.350711 + 67.346891 = 101.697602 ms = 67.29% of 151.137750, leaving **49.440148 ms (32.71%)** of the wall in a bucket with no banked partition.
- Therefore "the remaining deficit can only be met by the attention path" does not follow. The attention path's entire theoretical win is 34.350711 − 9.40 = 24.9507 ms, which clears the 23.914597 ms shortfall by only 1.036 ms (4.3% margin) and FAILS to clear the 27.997 ms measured against the accepted baseline. Matrix excess (67.346891 − 60.68 = 6.67 ms) and the unpartitioned 49.44 ms are where the arithmetic says the money is.

### A7 — round discipline — BROKEN

Source read: `session.env` / `build.env` `start_iso` + `elapsed_s` in `r121-retile-fix`, `r123-kernel-isolate`, `r124-fullwidth-layout`, `r126-route-table`, `r129-kblock-handoff`, `r131-wmma-sync`, `r133-causal-fit`, `r134-recursion`, `r135-pv`, `r136-operand`, `r137-reread` (all at daad073); commit stamps `dd20492` 11:38:58+11:00 = 00:38:58Z.

| round | session start (Z) | build start | build s | wheel | to next round |
|---|---|---|---|---|---|
| R121 | 22:41:47 | — | 14 (rc=1) | — | 345 s |
| R123 | 22:47:32 | — | 2 | fd2a7c5e | 503 s |
| R124 | 22:55:55 | 22:55:55 | 19 | 92d30c5a | 336 s |
| R126 | 23:01:31 | — | 0 | — | 1,587 s (R127, R128 inside) |
| R129 | 23:27:58 | 23:31:58 | 181 | aaf76c2e | 628 s |
| R131 | 23:38:26 | 23:38:37 | 181 | 1a4cffdc | 443 s |
| R133 | 23:45:49 | — | attempt1 failed | — | 561 s |
| R134 | 23:55:10 | 23:55:26 | 181 | c3c8167e | 582 s |
| R135 | 00:04:52 | 00:05:44 | 179 | 94f00981 | 946 s |
| R136 | 00:20:38 | — | 181 + 27 | f1577396 | 860 s |
| R137 | 00:34:58 | — | 0 (CPU) | — | 240 s |
| R138 | 00:38:58 (commit) | not banked | ? | — | — |

- Delay attribution, from the stamps not from impression: R124 build end 22:56:14Z → R138 commit 00:38:58Z = **6,164 s of wall**, of which the builds inside that span total 181+181+181+179+181+27 = **930 s = 15.1%**. The other 84.9% is turnaround between rounds (503-1,587 s of dead air per round). So **the sequencing was the delay, not the build cycle** — the build cycle is ~3 min, and the campaign spent ~10-26 min per round.
- Earliest point the cheaper path was available: **22:55:55Z (R124 build, 19 s, wheel 92d30c5a)**. Its own banked sweep already showed flag1 ≠ flag0 on 8/11 cases (3/11 bitwise PASS per fleet 988) AND already carried the digest `f31690f8…` that R129, R131 and R135 later reproduced. A zero-card read (diff the `output_sha256` fields of the four banked `sweep/flag1/d128.json`) proves those three rounds are no-ops. Cost of running them anyway: R129 session 23:27:58Z → R135 session 00:04:52Z = **2,214 s of wall, 541 s of build card**, for three wheels whose outputs were already known identical to each other and to R124's.
- Against the standing order ("the answer to regressions is not to fix them, its to roll back") this is the **skipped rollback** class: a known-good state existed and is named in the brief (3b51a76 = R124, 1a670db = R127), and no round rebuilt-and-checked against it before more patches were bought. Fix-forward on one member ran 7 rounds (R121, R124, R129, R131, R135 + diagnostics R128/R133/R134/R136/R137) with the failure signature frozen the whole time.
- The 20-build-attempts / 2,317 s card totals: **cannot tell**. From the files I opened I re-derived 7 builds totalling 965 s inside 22:41Z-00:40Z; the rest of the claimed card time would sit in sweeps/identity/wall sessions I did not tally, and R127/R128/R138 carry no session.env at the paths I read. The order of magnitude (build ≈ 1/3 of the claimed 2,317 s) does not change the attribution above, because even 2,317 s is 33% of the 6,971 s span.

### A8 — status claims — 2 of 3 verified, 1 unsourced

Source read this run: `timeout 60 git ls-remote box` (00:5xZ), `gh pr view 14 --repo marzukia/mlx-rocm`, `GET /api/fleet/runs` with my own agent key, `POST /api/fleet/heartbeat`.

- PR #14 untouched ✓: head `ff7bb2589018cc079e375d65d5d44e89dc19fffc`, state OPEN, `updatedAt 2026-12-20T14:40:32Z` — 10 h before this window. `refs/remotes/origin/candidate/r72-packed-read-v2-pr` = ff7bb258 on box too ✓.
- "Nothing running/queued in the fleet pool": **partly verified, with a scope limit**. `GET /api/fleet/runs` returned 100 runs, all `agent=cloudy`; exactly one non-terminal: ticket 4176 (this audit, `running`, started 00:42:03Z). The endpoint I could reach is agent-scoped, so a queue held by another lane (jimmy/franky/monky) is invisible to it → cannot tell for the whole pool.
- "R138 build in flight": **UNSUPPORTED as stated.** What the refs prove is the source and the harness: `origin/candidate/r138-rescale` = 890a863b ("R138: bank correction harness and arithmetic"), correction commit dd20492 at 00:38:58Z. There is no build record, no wheel md5, no build.env, and no run in the queue for an R138 build. "In flight" with no source read in the same turn is the **unsourced status** class (fleet 1046 shows the round was ordered; ordering ≠ in flight).

---

## COPES FOUND

1. **The mechanism story told as a measurement** — fleet 1045: "MECHANISM CANDIDATE, closes on arithmetic … **which is why** shipped is bit-exact and the re-tile goes gross only from the second K-block iteration". The byte arithmetic closes (I re-derived 10,240 / 8,704 / 13,056 / 5,888 exactly). The causal step — an out-of-window LDS write landing on a co-resident workgroup's hoisted Q — has no artifact: no LDS base, no granule, no placement, no counter. And k=1-is-the-first-nonzero-accumulator is not a signature of the overrun, it is a signature of *any* bug in the rescale block (`:424` `lane < WT` row math with `row` computed and never used, the staging row-ownership convention, `scale_reg` per-lane value). Grade: overstated as published, fair as a funded hypothesis (R138).
2. **The stale number** — 151.137750 ms is the **shipping-wheel reference**, and the round's own footnote names the current accepted baseline as 155.2205 ms (`r129-kblock-handoff/page.md:8`). The published 67.34% uses the older wheel; the same records give 65.573% on the accepted one.
3. **The wrong denominator** — 67.34% is anchored correctly (9,609.1 tok/s, 978 tokens, recomputed ✓), but the pool comparison mixes per-pass profiler kernel ms (`r88_analyze.py:63-70`; `r39c-join.json:95`) against a 151 ms wall, and the pools cover only 67.29% of that wall. Also: the phi4 profile arms are `job_form: identity_run_gen_tokens_1`, not the anchor's `prefill_ms`, and our side's `prompt_sha256` (959d99f8…, `r116-retile/raw/s1-candidate-profiled/phi4-mini-unprofiled.json:26`) is not the anchor's `prompt_sha` (d28eebde…, pins file:6) — token counts match at 978, content identity is not established.
4. **The label that clears a failure** — "iteration k=0 is clean" (fleet 1044). The tables: `not_bitwise_equal_count` 498/512, 512/512, 1024/1024 at k=0, max residual 3.23x the shipped envelope. Clean-under-10x ≠ clean. Related: "bit-exact" is carrying two relations in this lane (arm-vs-arm digest equality, and distance from the CPU reference), and the acceptance gate at fleet 983 is the first one.
5. **The invented gate (cannot tell, flagged)** — fleet 1046's gate line "two paired walls >= 6 ms in both" has no operator words behind it in anything I could read; the operator's stated bars are "80% is solely for this pr" and "PARITY IS 100% decode and prefill". If 6 ms is a lane screening threshold it must be labelled as one, not carried as the gate.
6. **Self-computed occupancy used to bar an alternative** — fleet 1046: growing the window "would cut blocks per compute unit from 5 to about 3 and spend the occupancy the re-tile bought". The 5 is the launch-side print that fleet 986 already struck as proof of placement; 3 is 65,536/18,944 = 3.46 arithmetic, never measured. That number, unmeasured, is what keeps the "just grow dynamic smem" fix off the table.
7. **The unsourced status** — "R138 build in flight": no build record, no wheel md5, no queue entry (only the branch at 890a863).
8. **The skipped rollback** — 7 rounds on one member, 6,164 s of wall from 22:56:14Z, with the d128 flag1 digest `f31690f8…` unchanged since the 19-second R124 build. The rollback/stop decision was bought 2,214 s and 541 build-seconds later.

## REFUTED BY EXAMPLE

- **"The re-tile path never executed"** (the alternative A4 asks me to test) — refuted by `r135-pv/sweep/flag1/rows32.json`: head_dim=128, rows=32, so route (`:592`, cpp`:246`, dispatch `:739-742`) selects `<…,32,32,64>`, one workgroup, one K block, and it is bit-equal; while d128 under the same flag differs from flag0 by max_abs 0.425537109375 on 51.51% of its 3,004,416 entries. An inert flag gives both arms the same digest everywhere; it does not.
- **"The remaining deficit can only be met by the attention path"** — refuted by the operator's own denominator: attention's maximum possible win is 34.350711 − 9.40 = 24.9507 ms, and the measured shortfall on the accepted baseline is 27.997 ms. Attention alone cannot reach the 80% line on our own numbers, and 49.440148 ms of the wall has no partition at all.
- **The in-code comment that the staging "fits KV_sh alone" and would otherwise overflow "into S_sh"** (`:399-402`) — refuted by the layout at `:190` (S and V live in global scratch, so there is no S_sh in LDS) and by the bytes at BN=32 (4,352 B region vs 10,240 B staging). The comment is the shipped-path claim that A3's mechanism story rests on; it is stale in the re-tile template.
- **A precision trade being necessary** — fleet 983's bar (bitwise) is reachable: the re-tile kernel is bitwise equal where it never rescales a non-zero accumulator, and the reference engine hits 9,609.1 tok/s bit-exact on the same card class with none of tonight's fence/flush/layout machinery.

## THE GAP (asserted with no evidence I could find)

1. Where an out-of-window dynamic-LDS write lands on gfx1201, and whether it is aliased or dropped. This is the whole of A3's causal claim, and it is the item that decides whether R138 is a fix or a fifth no-op.
2. `attention ≈ 34.350711 ms`, `reference attention ≈ 9.40 ms`, `reference matrix ≈ 60.68 ms` — no banked file carries these values (grep over the daad073 tree). Only `cijk_gpu_ms 67.346891` (r39c-join.json:95) and the r88 ancestors (41.72 / 9.45 per pass) exist, from other rounds and other scopes.
3. The 49.440148 ms (32.71% of 151.137750) of wall that the two named pools do not cover — no partition, no named item, no candidate cause.
4. "20 build attempts" and "2,317 s of measured card" — no banked ledger. I re-derived 7 builds / 965 s of build from `build.env`/`session.env` in the window; the rest is unaudited.
5. R138's build state (in flight / built / queued) — nothing banked.
6. Whether our 978-token prompt is the anchor's 978-token prompt (two different shas, see COPES 3). Excluded item (i) covers the anchor's values, not the input identity, so this is not pre-cleared.
7. The barrier cost of R138's 4→16 staging barriers per K block — the round that buys the fix also spends occupancy work nobody priced.

## CHEAPEST NEXT TEST

The biggest open item is A3's causal link, and one already-funded run settles it with no extra spend: **R138's own strict sweep on the wheel built from `dd20492`** — `MLX_ROCM_RETILE_ATTENTION=1` vs `=0` over the 11 cases, comparing `output_sha256` per case (the command shape is the banked `r135-pv/scripts/r135_sweep_run.sh` + `r123_sweep_compare.py`).

- Expected if the overrun **is** the mechanism: the three fallback cases (d32, d96) and rows32 stay bit-equal, and **d64, d128, heads_single, heads_grouped, rows64, rows128, rows512, rows978 flip from differing to bit-equal** — flag1 digests become the flag0 digests (`d128 → 8879d868c7388de5ef7332664098a2550b4b07eb36adcd799793096dd9111068`). 9/9 launched cases equal → A3 upgrades from story to measurement.
- Expected if the overrun **is not** the mechanism: the d128 flag1 digest is **byte-identical to `f31690f8503566e75fc32c56f3041a8931ae77f9f1b875a54afc12cd8a8fcac8`** again — the same value R124, R129, R131 and R135 produced. That single comparison makes R138 the fourth consecutive no-op wheel and kills the mechanism claim outright; the live sites then are the staging row/padding math at `flash_attention_wmma.hip:424`, the `scale_reg` per-lane ownership, or the P→bf16 rounding at `:461`, and per the operator's order the member is dead — roll back to 3b51a76/1a670db rather than fund round 8.
- Zero-card pre-check that should already have been run at 22:56Z (4 s, takes it from the four banked JSONs and tells you nothing new is at stake until the sweep lands): `for c in 3b51a76 d31db13 123544d 30e6a1b; do git show $c:evidence/p13-1218/*/sweep/flag1/d128.json | grep -E 'output_sha256|wheel_md5'; done` → all four print `f31690f8503566e75fc32c56f3041a8931ae77f9f1b875a54afc12cd8a8fcac8`.
