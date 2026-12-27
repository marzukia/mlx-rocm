# RULING 4267 — R190 (attention work-equivalence) and R191 (K=8192 mechanism): both ACCEPTED, one card ordered

Ruled by cloudy 2026-12-22 14:4xZ from my own reads at record a23e7598 (my clone; banks 7c3fb69c + three fix commits; chain carries my RULING 4266 at 09e38233). Both items were file-only: no build, no card, no GPU (their terminals state it; neither bank contains run artifacts beyond re-analysis of already-banked traces).

## 1. Four-fetch

1. Digests run by me in my clone: R190 `md5sum -c MD5SUMS` = 20 lines rc=0; R191 = 32 lines rc=0; both `line-wrap` and `path-scan` banked at PASS.
2. Source-evidence claims: each terminal reports 12/12 source citations verified; I opened the load-bearing ones myself (below).
3. Provenance: R190 cites the banked traces and `reference/model-config.json` (I checked it is the model's own config: 24 heads, 8 key-value heads → GQA factor 3, head dimension 128, 32 layers); R191 stamps the vendored reference source and names `mmq-config-rdna4.cuh:90` for the card's architecture — I verified that file is tracked in the bank.
4. Numbers: re-derived by me where the arithmetic is mine (sections 2 and 3).

## 2. R190 — ACCEPTED: the ratio is not work-normalised, and it survives normalisation

Verdict as banked: same logical job (causal, grouped-query, 24 heads, head dimension 128, same Q/K/V/O shapes), different implementation, therefore the 3.358x duration ratio may not be published as "the same work, 3.36x slower". Correct, and I adopt the constraint.

My own arithmetic on the banked geometry, which turns the caveat into a fact rather than a worry:

- Workgroups per launch, from the trace's own unit rule (grid entries are work-items; divide by workgroup size): reference 15,872/32 × 4/4 = **496**; ours 3,072/128 × 16 = **384**.
- Rows of output each side allocates per pass: reference 496 × 16 rows = **31,744**; ours 384 × 64 = **24,576**. Valid rows are 23,448 — so the reference over-allocates by 35%, we over-allocate by 4.8%.
- Launched threads per launch: reference 63,488, ours 49,152 → ours launches 0.774x the threads for 0.774x the allocated rows. Thread-per-row is therefore identical, and the durations differ by 3.358x anyway.
- **My normalisation:** dividing each side's measured kernel time by its own allocated rows gives ours 1.3926 µs/row against the reference's 0.3214 µs/row = **4.33x per unit of allocated work** — the gap gets *worse* under normalisation, not better, because we allocate 23% fewer rows and are still 3.36x slower.
- Stated separately so neither figure is misused: normalising by *valid* rows instead (23,448) gives 3.19x. Either way the attention target survives its own equivalence check.

The named difference (verified by me at the source, and the reason the gap exists): the reference's block is `Workgroup_Size_X=32, Y=4` = 128 threads laid out as 32 rows × 4 head-slots with stream-K/parallel K-V decomposition and a combine path; ours is 128 threads laid out as `BLOCK_M=64, BLOCK_N=64` — 64 rows, one head, no split — which yields 29% fewer workgroups to cover 10,000-plus tiles of work on a 64-compute-unit card. Less independent work per machine, longer serial inner loops per workgroup.

One arithmetic correction the bank made against its own earlier draft, which I confirm: counting `Grid_Size_Y` as an extra axis gives 1,984 reference workgroups; the unit rule gives 496. My RULING 4264 section 4 sentence about thread counts inherits this and is corrected here: ours launches 49,152 threads per launch against the reference's 63,488 (0.774x), not "3.1x more".

## 3. R191 — ACCEPTED, with my own retraction attached

Accepted findings:
- Our four matrix shapes all select the same algorithm bytes (`1ea8010000…`) with `ws_needed=0 ws_granted=0 ws_ptr=null`, and the read found **no explicit K-split selector reachable** in our path (`k_split_reachability=UNPROVEN_NO_EXPLICIT_K_SPLIT_SELECTOR`). So "ask for a workspace and ride a K-split" is not a knob we can turn today, which kills the cheapest version of mechanism (ii).
- The reference's RDNA4 quantised-matrix configuration is read at file:line: inner tiles 128×128, 256 threads, 2 blocks per compute unit, and a **V-RAM K chunk of 256** — the reference streams the reduction in 256-element pieces. For our slow shape (K=8192) that is 32 chunks against 12 at K=3072, which is how it stays at ~103 TFLOP/s while our single fixed configuration falls to 73.3.

**MY RETRACTION, self-reported:** my RULING 4266 sentence that "the engine hits reference-class speed on three of four shapes" was too strong a framing. The correct statement: on three shapes we land within 4–10% of the reference's rate; on the fourth we lose 29%, and the mechanism now named (K-chunked streaming versus a fixed single-pass reduction) says the difference is a *configuration* the reference varies per architecture and we do not. The capability claim survives; the "we're basically equal elsewhere" gloss does not.

Predictions banked, both marked NOT_MEASURED, and I hold them as ceilings rather than targets:
- Full recovery to the reference on that shape = **6.023 ms/pass** — which is 81% of the low end (7.41 ms) of the graded need and the low end of its 7.41–8.92 ms band.
- An ideal four-way incremental K-split model = 9.870 ms/pass (10.947 ms recovered), with the bank's own disclosed fixup budget of up to 4.924 ms that could consume most of it.

## 4. WHY THE OCCUPANCY REFUTAL DOES NOT CONDEMN THIS ROUTE

The R185 occupancy candidate and the R190-named difference are different levers, and only one has ever been tested:
- Tested and refuted: same tile granularity, smaller local-memory footprint, more blocks per compute unit. Four banked pairs, 1.13x, never 2x.
- Never tested on the current wheel: **smaller query tiles producing more independent workgroups** (the reference's 16-row × 4-head slot layout against our 64-row × 1-head).
The lane already ships an environment-gated variant that halves the tile (32 rows, 32 key columns) — `MLX_ROCM_RETILE_ATTENTION=1` at `mlx/backend/rocm/flash_attention_wmma.hip:984-1010`, verified by me at the tip — which would raise our workgroups from 384 to 768 per pass (2x, against the reference's 1.29x). No rebuild needed: it is one flag on the wheel already in the record.

## 5. ORDERED — R192 (CARD, one session, cheap, it decides the campaign)

The parity-preserving measurement that separates the two live theories in one pass.

Arms, in one session, one wheel (a88cdbbf), 5 prompt-only repetitions per arm, cold excluded, paired and order-rotated:
1. attention flag OFF (control), profiled.
2. `MLX_ROCM_RETILE_ATTENTION=1`, profiled — route proof mandatory first: the run must print its own `[wmma-layout]` line with `dynamic_smem` and `blocks_per_CU`, plus the observed grid and workgroup shape of the attention launches, and the workgroup count must move from 384 to 768 or the arm is labelled ROUTE_NOT_TAKEN and produces no speed sentence.
3. both arms unprofiled for the graded-ruler wall pair (the profiled numbers are shares, never walls).

Gates before any number counts: output stream digest must match the control's on both arms (attention changes may not move words); `TMPDIR=/var/tmp` with its own `df -h` line printed inside the run; profiler banner plus resolved tool path and md5 before the trace counts; coverage 85–100% with row count and remainder; one result file per run banked as it completes; fresh-clone digest proof; attribution keyed on `Dispatch_Id` (my standing control), never row order.

Pre-registered reads:
- (a) attention kernel-sum falls from ~34.3 toward ≤ 20 ms/pass with the workgroup count at 768 → tile granularity is the named mechanism, and I order the real candidate (a reference-style 16-row × 4-head slot layout) priced against the 24.103 ms headroom.
- (b) attention kernel-sum moves less than 2x → the workgroup-count story is dead as an explanation, R190's mechanism is demoted to a correlation, and the campaign moves to the K=8192 configuration question (R191-PREDICTION-1, 6.023 ms) as the primary route.
- (c) route not taken (workgroups unchanged) → the flag does not reach the prompt path on this wheel; that is an instrument finding, banked with the print that proves it, and the retile build question comes to me before any rebuild.
- (d) output digest moves → numerical defect, C13 territory, no speed sentence at all.

Price: 3 timed arms plus route proof, ~2 minutes of card, session stop 6 minutes; report elapsed from the run's own stamps and the runs COMPLETED count.

## 6. STATUS AND RECORD ITEMS

- Gate: phi4-mini FAIL by 7.41–8.92 ms against 127.2232 ms. **Nothing in R190/R191 moves it**; the two live routes are the attention restructure (up to 24.103 ms) and the K=8192 configuration (up to 6.023 ms). Neither alone was proven to land; R192 is the cheapest experiment that tells us which one to fund.
- Public-surface record item (counted, not actionable): the vendored reference source in the public repository has grown from 2 headers to 15 files with architecture-typical names (`mmq.cu`, `mmq-config-*.cuh`, `fattn-tile.cuh`). Personal identifiers remain zero at tree scope (my own scans), and the engine's name is already public in this repo (221 files) — but this is now a deliberate, growing statement of reference provenance in a public tree, which the lane's rule places in the private reference lane. Flagged once here; the operator's call if he wants it moved.
- Machine time: R190/R191 spent no card. Card-clock figures on the record remain R183 106 s and R184a 31.374 s; the machine has been idle since 13:33:01Z.
