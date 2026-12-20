# COPE-60 — mlx-rocm gdn-fused, waves R52-R60 (2026-12-20 00:29Z -> 02:25Z)

Fresh reviewer. Read-only: no builds, no card runs, no model loads, no GPU, no nm/objdump.
Lane tip audited: e2746d3. **The lane moved three commits while this audit ran**
(`git log e2746d3..bac9bd0`): `74a8196` R60 revert of the 977 guard,
`8057feb` "bank R60 paired control read C" (evidence dir `r60-paired-control`, sessions
02:31:07Z and 02:35:09Z), `bac9bd0` "R62 rollback GQA attention" (325 lines deleted, no card
run). Local `refs/heads/gdn-fused` = `bac9bd0`; the remote-tracking ref here is stale at
`6dcf34a`. The R60 result is included below because it is the direct test of A1.

## VERDICT

**BROKEN** — not on the raw numbers (they reproduced digit-for-digit wherever I could
recompute them), but on the judgements that ended rounds: **A2** (the "4.1% environment
shift"), **A4/A6** (the mistral figure parked as UNRESOLVED) and **A1's "the guard is why"
framing**, which the lane's own R60 paired control falsified the moment it was run.
R59 and R57 are what reached the operator, and both withhold a bar figure the data supports.
A1 mechanism (**HELD**: guard -> WMMA -> `hits=0`) but its wall claim is **INCOMPLETE**:
removing the guard recovers 536.8 -> 208.9 ms, and the remaining +56.1 ms against the board
control in the same session is the R58 GQA edit sitting in the lane head. A3 **WEAK**
(engine-wide scope from two single-matrix probes). A5 **WEAK** (measurements reproduce; the
priced 3x prize is an assumption the bank's own numbers do not support).

## PER ASSERTION

### A1 - the `Mrun == 977` guard is why lane-head builds run 3.46x slow — **HELD on mechanism, INCOMPLETE on the wall (R60 falsifies it as a sole cause)**

Sources read this run: `git show 74a8196`, `git show d757a28`,
`git show e2746d3:mlx/backend/rocm/quantized/qmm.hip` (lines 3845-3860),
`git show 6312ad6:...qmm.hip | grep "Mrun == 977"` (exit 1 - **no guard in the board source**),
`r58-gqa/baseline-build/build.log`, `r59-board-control/*/build.log` (P7-OVERLAY lines),
`r58-gqa/analysis.json`, `r59-board-control/analysis.json`, `r58-gqa/gate2-parent-control/raw/*.json`,
`r47-cope/terminal.md`, `r47-cope/graded/run.log`, `r47-cope/exact978/run.log`, `r47-cope/run-ledger.json`,
`r60-paired-control/analysis.json` (at `8057feb`), `r62` stat at `bac9bd0`, GATE-CHANGELOG R58/R59/R60 rows.

Follows: **yes for the route and for most of the wall; no for "the guard is why".**
- `qmm_prefill_use_wmma()` returning `true` forces the WMMA (exact/fused) arm at the graded
  shape; the dequant+pipe branch below it is never reached, so the dequant cache is never
  consulted (`hits=0 inserts=0`, `cache_peak=0 cap=0`).
- Board source `6312ad6` (19-Dec 18:14 +1100) is an ancestor of `d757a28` and has no guard.
  Every R52-R59 lane-head source (`dd5a748`, `e2746d3`, ...) has it.
- R58 parent control (built `dd5a748`, guard, fresh venv `mlx-rocm-r58-base-dd5a748`, same
  P7-OVERLAY recipe): `path_counts {qmm:QMV 1152, qmm:WMMA 125}`, median 536.8342828005552 ms.
  R59 board control (built `6312ad6`, no guard, same recipe, md5 `7f741814...` reproduced):
  `hits=[0,125,125,125,125] inserts=[125,0,0,0,0]`, median 149.268 ms, `cache_peak=6,272,581,632`.
  Environment held constant, guard flipped -> 3.46x. `536.8342828005552 / 155.2205 = 3.4587` ✓.
- The bank already contained a one-process control: inside one `r47-cope` session
  (ledger 2026-12-19T23:22:10Z, 15 min after `d757a28` was committed) leg B on the production
  `948ec28b` wheel printed `pipe=121/125, WMMA=0` at M=977 while a guard build in the same
  session printed `qmm:WMMA=125` at 521.977433 ms.

**The audit brief's own proposed refutation is refuted:** `948ec28b` does **not** contain the
977 guard (its binary prints `WMMA=0` at M=977; a live guard makes that impossible). So
"pipe=121/125 despite the guard" never happened, and it does not weaken A1.

**The wall half of A1 is now falsified as a sole cause, by the lane itself (commit `8057feb`,
`r60-paired-control/analysis.json`, attempt2 02:35:09Z-02:37:13Z):** the revert build `74a8196`
prints the graded state correctly — `hits [0,125,125,125,125] inserts [125,0,0,0,0]
cache_bytes_peak=6272581632`, identical to the board control — yet its median is
**208.85328494478017 ms** against the same-session board control **152.76363457087427 ms**,
delta 56.0896503739059 ms. Cloudy's status is
`READ_C_WALL_SCATTER_NO_VERDICT`. So the guard was one real brake (536.8 -> 208.9) and the
residual is the R58 GQA attention code still in the tree (which R62 then deleted with 325
lines and no measurement). A1 as written — "the guard is why fresh builds run 3.46x slow" —
would have been refuted by one extra line in R58's own analysis: the candidate and its parent
both printed `qmm:WMMA=125`, so the parent control was never a fair 155.2205-equivalent.

**But the cited byte evidence is a cope** (see COPES, cross-state pairing):
`cache_after_bytes 1,231,059,512` is the *rep-0 transient* and it appears in the **board**
wheel too (`r54-attempt1` rep0 = 1,231,059,512, `r55-phi4` rep0 = 1,231,059,512, both wheel
`7f741814`, both `hits=0 inserts=125`). Pairing it against the board's warm `cache_peak
6,272,581,632` compares a cold rep of one build with a warm peak of another. The
discriminating prints are `path_counts`, `hits/inserts` and `cache_peak 0 vs 6.27e9`, which
the bank does carry.

### A2 - "same binary, different environment => walls shift more than my band" — **BROKEN (confounded: rep-count/position)**

Sources read: `r59-board-control/analysis.json` + `board-run2/board-run-final/board-run-final2` raws,
`r54-attempt1/raw/phi4-mini-unprofiled.json`, `r55-phi4/raw/phi4-mini-unprofiled.json`,
`r58-gqa/analysis.json`, GATE-CHANGELOG R59 row, `evidence/p13-1218/wave-terminal.md` (R59 section).

Follows: **no.** Five runs of the byte-identical board binary (md5 `7f741814096164ab1883328c11882965`)
are in the bank. Steady reps = reps 1..n (rep0 is cold in every one: 806-3203 ms).

| run | reps | steady n | steady walls (ms) | steady mean | steady median |
|---|---|---|---|---|---|
| r54-attempt1 (banked env) | 10 | 9 | 157.0 144.6 149.4 152.5 158.3 162.1 159.7 154.7 152.6 | 154.548 | 154.698 |
| r55-phi4 (banked env) | 10 | 9 | 158.0 145.5 150.8 153.6 165.9 160.7 154.3 152.0 154.3 | 155.014 | 154.311 |
| r59 board-run2 (fresh env) | 5 | 4 | 145.1 147.1 152.7 154.7 | 149.894 | 149.899 |
| r59 board-run-final (fresh env) | 5 | 4 | 147.2 146.5 151.3 153.3 | 149.575 | 149.268 |
| r59 board-run-final2 (fresh env) | 5 | 4 | 145.5 147.8 149.5 155.4 | 149.555 | 148.671 |

Position ramp, both 10-rep runs: mean of steady positions 1-4 = **150.875 / 151.968** ms;
mean of steady positions 5-9 = **157.487 / 157.450** ms. The wall climbs ~6.6 ms (+4.4%)
inside a single process. A 5-rep run's whole steady window *is* positions 1-4.

Position-matched comparison (the only honest one): fresh env 149.575/149.555/149.894 vs
banked env 150.875/151.968 -> the environment is **0.6-1.6% lower**, inside the 5.454 ms band.
Extrapolating the banked ramp, a 10-rep run in the R59 environment lands near 153.4 ms -
a **wall PASS**. The 4.1% "environment law" is a cross-rep-count median comparison, exactly
the warm-up/position ramp cloudy himself banked (the mistral R57 process-2 climb 292 -> 360 ms
and the R52 mistral shape show the same signature).

Also note R59's own JSON records `board-run2` with `wall_gate: true` (delta -5.32 ms); the
round terminal quotes only the two runs that missed, by 0.50 and 1.08 ms.

**Protocol change:** an in-environment paired control replaces the frozen board denominator
(155.2205 +/- 5.45) with a moving one. That is a gate/denominator change, not instrumentation,
and the operator's standing order is "no deviating the gate" / "You wait on me for gate
changes". Verdict: **cannot rule a wall FAIL on this protocol without the operator.**

### A3 - "the arithmetic-path scope applies to EVERY published error-versus-f64 number" — **WEAK (scope over-generalised from 1 of 125 matrices)**

Sources read: `r53-witness-guard/analysis.json`, `r53-witness-guard/provenance.json`,
`r53-witness-guard/scripts/r53_witness_guard_attempt1.py`, `r55c-llama31/result.json`,
`r55c-llama31/terminal.md`, `r43-arbiter/terminal.md`, GATE-CHANGELOG R53 acceptance row.

Follows: **partly.**
- Both witnesses are one matrix each. r53: `changed_elements=0 of 614596608` =
  200,064 x 3072, and 200,064 is exactly the graded `last_logits_shape [1, 200064]` -> the
  **output projection** of `Phi-4-mini-instruct-q8full`. r55c: `table_shape [128256, 512]`
  packed uint32 -> dequantized (128256, 4096) = 525,336,576 -> the **lm_head** of
  Llama-3.1-8B-4bit. The probe body is `mx.dequantize(..., dtype=mx.float64)` chunked plus
  `mx.matmul(hidden, weight_chunk.T)` - the projection only, from an engine-loaded hidden state.
- The trace says the graded step runs **125** dequantized GEMMs (4 per layer x 32 layers,
  `n/rep = 124.8` Cijk launches). The witness covers 1 of those 125, and that one matrix is
  ~0.02% of the step's FLOPs (lm_head at M=1: 2 x 1 x 200064 x 3072 = 1.23 GFLOP against
  6.30 TFLOP of per-layer GEMMs).
- The two mean_abs figures 0.05660729498283299 / 0.06546096856297538 (`r43-arbiter`
  terminal lines 13-14) are cold/routed engine logits **against that same CPU-f64 projection**,
  so 100% of them is projection-stage arithmetic. The claim is trivially true for those two
  numbers; it is not established for the whole-model ladder or the normalized contrasts, whose
  error also carries the other 124 matrices and 31 upstream layers.
- "MLX float64 dequantize returns values already rounded to the scale dtype" is a source/
  behaviour reading. The counts measure weight **value representability** (0 elements move
  under a bf16 round), which is a necessary condition, not a measurement of the multiply dtype.
- Self-limiting datum cloudy already holds: phi4 q8 = 0/614,596,608 bf16-changed, llama31 4bit
  = 19.5767% bf16-changed with 9-11 significand bits. So the representability half is
  checkpoint-specific, and cloudy's own R54b label is `CONFOUNDED_BF16_COARSER_THAN_F16`.
  R55c's ruling field nevertheless records `engine_wide_instrument_property: HOLDS`.

### A4 - the mistral state defect and the R57 UNRESOLVED — **arithmetic HELD, mechanism and gate BROKEN**

Sources read: `r57-pre-registered.md`, `r57-mistral/analysis.json`, all four `r57-mistral/process-*/raw/*.json`,
`r55b-mistral/raw/mistral-7b-unprofiled.json`, `r52-mistral-prefill/raw/mistral-7b.json`,
`r52-mistral-prefill/corrections.md`, `r57-mistral/terminal.md`, `r58-gqa/gate2*/raw/*.json`.

- Arithmetic verifies exactly: `8707375104 - 8589934592 = 117440512` and the R55b/R57 dry run
  prints `requested_allocation_bytes = actual_allocation_nbytes = 117440512` with `DRY_RUN_OK`.
- The pre-registered rule was applied as written and every statistic reproduces:
  face `308.94353799521923` (median of 308.94353799521923 / 324.36148496344686 / 308.9366548229009),
  sample-SD/sqrt(3) `5.140463235491071`, 3-SEM `15.421389706473212`,
  |321.29159818004246 - face| `12.348060` < 15.421 -> UNRESOLVED, no board row. Follows: yes.
- **The mechanism story is not measured.** `cache_peak = 8707375104` is *constant* in all
  40+ reps of R52, R55b and R57 processes 1/2/4, and `hits=0 inserts=219 evictions=219` every
  rep, so the 117,440,512-byte overage is a permanent condition of the 7B face - it does not
  discriminate the 3 reps that died (R54 mistral rep1, R55b profiled rep2, R57 process3 rep1)
  from the ~37 that did not. The dry run allocated that exact size successfully in all four
  processes. "One cause explains the crashes" is a mechanism narrative, not a result.
- **"Degrades with repetition" rests on 1 of 3 processes.** Process 1: 293.5 295.2 then flat
  308-312 (median 308.9435). Process 4: 295.3 295.5 then flat 308.5-309.9 (median 308.9367 -
  0.0068 ms from process 1). Only process 2 climbs monotonically (292.3 -> 359.9, spread 67.6).
  The 6.73% "cross-process floor" is one climbing process plus one R52 session at 329.80 ms.
- **The direction of the gate is wrong and it cost a board figure.** 321.29159818004246 ms is
  the wall at 80% of the 4197.9 tok/s pin (1079 tokens). Lower wall = faster = better.
  308.9435 ms -> 3492.5 tok/s -> **83.20% of the pin**; process 4 the same; process 2
  324.3615 -> 3326.4 tok/s -> **79.24%**, i.e. 0.95% under the line and inside the operator's
  "+- 5% is considered a pass". R52 (same wheel `7f741814`, same 1079-token face) measured
  329.7968 ms -> 77.94%. So across the wave, with one unchanged binary, the mistral face moved
  ~6.3% to the pass side of the minimum prefill floor and cloudy published
  `board_row: NOT_PUBLISHED_UNRESOLVED` on a two-sided significance band, with the terminal
  ordered percentage-free (commit `44d9584`). A two-sided band answers "can we resolve 83.2%
  from 80.0%?"; it cannot say "the bar is not met".

### A5 - the attention target — **measurements reproduce; the priced prize is unsupported**

Sources read (recomputed from raw, not from the partition JSON):
`r55-phi4/profile/phi4-mini/trace/1962780_kernel_trace.csv` (19,821 rows, 34 distinct kernels,
total GPU 1498.118 ms), `r55-phi4/raw/phi4-mini-profiled.json`, `r56-attention-code-read.md`,
`r47-cope/graded/run.log` (shape census), `r55-phi4/analysis.json` via GATE-CHANGELOG R55 row.

Per steady rep (8 segments with 31 flash launches each, gap-segmented at 20 ms):

| class | ms/rep | share | launches/rep |
|---|---|---|---|
| gemm_pipe (Cijk dequant GEMMs) | 67.82 | 47.0% | 124.8 |
| attn_flash (`kernel_sdpa_flash_wmma`) | 38.83 | 26.9% | 31.0 |
| other (norms, rope, copies, swiglu, adds) | 23.22 | 16.1% | 1413.5 |
| qmv (decode-side matvecs) | 13.49 | 9.3% | 256.0 |
| attn_decode (sdpav_1pass) | 0.98 | 0.7% | 64.0 |
| dequantize | 0.03 | 0.0% | 2.9 |
| **total GPU** | **144.37** | | |

- 31 attention launches per step and 38.83 ms/step **confirm** the 31-launch and 38.81 ms cells
  (cloudy's 38.81 is the 10-rep average including the cold rep; steady-rep mean is 38.83 - no
  material drift). 31 launches for a 32-layer model is real in the bank; worth one sentence in
  the next terminal, not a claim.
- The attention share reproduces at 25.9% of total traced GPU time (388.1/1498.1) and 26.9% of
  the steady-rep GPU time; the R55 board-side partition printed **0.250966** (25.1%). Two
  different numbers are live for the same quantity.
- "2.3x the average dense launch" uses the most expensive class as the denominator
  (Cijk mean 542.7 us/launch, flash 1252 us -> 2.31x). Against the mean *non-attention* launch
  (58.3 us) an attention launch is **21x**. The chosen denominator flatters the case that
  attention is ordinary.
- FLOP arithmetic from the config (24 Q / 8 KV heads, D=128, 32 layers, causal at 978):
  attention 188.2 GFLOP/step = **2.90%** of the step's ~6.49 TFLOP -> "3-6% of the arithmetic"
  is at or below the low end. At 38.83 ms attention runs **4.85 TFLOP/s**; the pipe GEMMs run
  6.30 TFLOP/step in 67.82 ms = **92.9 TFLOP/s**. Attention is ~19x off the same card's dense rate.
- **The /3 is not a legitimate bound.** GQA sharing removes KV re-streaming, not FLOPs: the
  score/PV work per query head is unchanged, so a 3x cut to 12.94 ms/step demands the flash
  kernel run at 14.6 TFLOP/s. And the traffic model the bound assumes fails on the bank's own
  numbers: expanded KV read = 188.2 GB/step, which in 38.83 ms needs **4.85 TB/s** - above any
  GDDR-class card (the trace's agent is a 128-SIMD gfx12x part), so the re-streamed KV is being
  served mostly out of cache, where sharing buys much less than 3x. Honest range for the prize:
  **0 to ~26 ms, unpriced**; the 25.87 ms figure is the top of a box, and it is also the number
  the round was sold on.
- Denominator check on the landing: 79.2% at 128.4 ms implies a reference wall of 101.8 ms
  (= 155.2205 x 65.6%), so the percentage denominator is the accepted phi4 reference and is
  used consistently; the start wall for the landing, though, is the R55 measured 154.311 ms
  while the "28.0 ms needed" is measured from the board 155.2205 ms - mixed by 0.9 ms (0.6 pt
  on the percentage). Against the R59 5-rep wall (149.0 ms) the same prize lands 76.3%.
- "still short of 80" is the honest half of the published sentence, and R56 does disclaim
  closing 28.0 ms. The over-claim is presenting a traffic-box top edge as the round's price.
  Note also that R58 then measured the fix going the other way (+44.4 ms on the parent), and
  that experiment was itself run on a guard build where the attention class is 38.8/536 = 7.2%
  of the wall instead of 26.9% of a correct 144 ms wall.

### A6 - the progress ledger (the operator's actual question)

Elapsed figures are from the logs' own START/DONE stamps (`2026-...Z`, ISO) in each round dir.

| round | kind | stamp elapsed | what it changed about the minimum prefill bar |
|---|---|---|---|
| R52 witness (bf16 dtype) | CPU | not stamped here - cannot tell | nothing (dtype side-quest) |
| R52 mistral prefill | card | 18 s | a board-adjacent datum: 329.7968 ms = 77.94% of the 4197.9 tok/s pin, 8.505 ms under the 80% line of 321.2916 ms |
| R53 witness guard | CPU | 182 s | nothing (arithmetic-path scope) |
| R54 attempt 1 | card | 21 s | one datum + one loss: phi4 154.698108 ms wall PASS (65.5% of the 101.8 ms reference); mistral died, partition not published |
| R54b llama31 guard | CPU | 21 s | nothing; later self-labelled CONFOUNDED |
| R55 phi4 | card | 22 s | a target priced: phi4 154.311296 ms wall PASS + attention share partition (0.250966) |
| R55b mistral | card | 22 s | nothing recognised: measured 309.0012 ms = 83.18% of the pin, filed as an instrument finding |
| R55c llama31 census | CPU | 15 s | nothing |
| R56 attention read | 0 card | - | a candidate banked: 25.87 ms/step claimed (upper bound, unverified) |
| R57 mistral tie-breaker | card | 89.55 s (55.39 s of paired run stamps + 4 process arms) | **the wave's only bar-clearing datum** - 308.9435 ms = 83.20% of the pin, above the 80% line - withheld: `board_row NOT_PUBLISHED`, percentage-free terminal |
| R58 GQA K/V sharing | builds + card | 92 s total (build logs 10 s + ~30 s; card split stamp-ambiguous) | nothing: gate 2 killed the lever on a guard build (581.210 vs 536.834 ms, both ~3.5x the 155.2205 board) |
| R59 board control | 4 builds + 3 runs | 158 s total (141 s builds, 17 s card) | nothing: `BUILD_ENVIRONMENT_DRIFT`, and it blocked the R41 bisect and the GQA retest |
| R60 paired control (guard revert) | 2 attempts, builds + paired runs | 96 s + 124 s session windows (02:31:07->02:32:43, 02:35:09->02:37:13) | a labelled bar figure that was never graded: control 66.62% of the 9609.1 anchor, candidate 48.73%, both under the 80% line; status `READ_C_WALL_SCATTER_NO_VERDICT` |
| R62 GQA rollback | 325 lines deleted | no card run | nothing measured; it silently changes the denominator back |

- Rounds producing **no** gradeable bar datum: **9 of 14** (R52-witness, R53, R54b, R55b, R55c,
  R58, R59, R60, R62).
- Attribution: **cloudy's brief design** - the dtype/witness line (R52-witness, R53, R54b, R55c,
  239 s of CPU) is a question he set that cannot move the prefill bar, and the operator had
  already forbidden detours off it; **instrument state** - the 117,440,512-byte allocation death
  (R54, R55b, R57 process 3) and the still-live R46 guard (R58, R59) made card rounds
  non-informative; **the question asked** - R59 asked "is the environment drifting?" using a
  5-rep protocol against a 10-rep denominator, which was the wrong question; **doer execution**
  - only R58's compile namespace failure (attempt 1) is a worker fault.
- **Lane wall-clock vs card:** the wave spans 00:29Z -> 02:25Z = **1 h 56 min = 6,960 s** of
  lane window (R60/R62 add ~18 more minutes to 02:47Z). Stamp-derived run+build elapsed inside
  the audited window = **606 s (10.1 min)**. Of that, CPU-only witness runs = 218 s, builds
  ~180 s, so **graded-face card time is ~200 s (3.3 min) = 2.9% of the window**; R60's paired
  control adds two more 5-rep arms (4-5 s each). The other ~97% is agent reasoning, manifests,
  commit/push and verdict bookkeeping. **No round in this wave produced a 10-rep steady-n=9
  phi4 figure against the 155.2205 denominator after the guard was in the tree.**

## COPES FOUND

1. **cross-rep-count median mixing + confounded comparison** (A2): `r59-board-control/analysis.json`
   `median_ms 149.26792599726468 / 148.6712759360671` (steady n=4) against `accepted_ms 155.2205`
   (steady n=9), no position correction. Same-binary positions 1-4 differ by 0.6-1.6%, not 4.1%.
2. **moved denominator / invented gate** (A2, A4): the in-environment paired control (R59 proposal)
   replaces the frozen board wall with a moving one, and the 3-SEM two-sided band (R57) replaces
   the operator's one-sided >=80% floor. Both are gate changes; "no deviating the gate".
3. **mechanism story as measurement** (A4): "cache_peak exceeds cap by exactly the failing
   allocation => one cause explains the crashes". The overage is constant in 40+ reps and the dry
   run allocated those bytes successfully; the crashes are 3 of ~40 reps.
4. **label-that-clears, inverted** (A4): `UNRESOLVED_STATE_CONTROLLED_FOLLOW_UP` and a
   percentage-free terminal applied to a face that is 3.2 points above the 80% floor.
   `board_row: NOT_PUBLISHED_UNRESOLVED` withheld a pass instead of clearing a defect.
5. **footnote-void / unsourced status** (A1 evidence, A6): the byte pair
   "1,231,059,512 vs 6,272,581,632" is a **cross-state pairing** - the same 1,231,059,512 is the
   cold rep-0 value of the *board* wheel (`r54-attempt1`, `r55-phi4` rep0), so it does not
   discriminate the guard. R60's revert is a committed engine change with no banked measurement.
6. **wrong denominator** (A5): "2.3x the average dense launch" divides by the single most
   expensive kernel class; against the mean non-attention launch it is 21x. The R55 partition
   says 25.1% attention share, the headline says 25.9% - a **stale number** for one quantity.
7. **environment excuse / hardware excuse class** (A2/A1): round terminal `BUILD_ENVIRONMENT_DRIFT`
   while the round's own control (board source, same overlay recipe, `hits=125`, 149 ms,
   `cache_peak 6,272,581,632`) isolates the guard, not the environment.
8. **regression-as-follow-up** (A4/A5): the R58 GQA +44.4 ms and the R57 process-2 monotone
   climb (292 -> 360 ms) are both banked as unexamined side effects, and the GQA retest is
   `NOT_RUN`.
9. **scope creep presented as engine-wide** (A3): `engine_wide_instrument_property: HOLDS` from
   one matrix per checkpoint, 1 of the 125 quantized GEMMs in the graded step.
10. **mechanism story closing a round** (A1/R60): "the guard is why the lane head is 3.46x off the
    board" was filed as the finding and designed the next round; one paired control later the same
    day the guard accounted for 327 of the 381 ms and the residual +56.09 ms is the lane's own R58
    GQA edit. R58's own `path_counts` print (`WMMA=125` in candidate AND parent) already said the
    "parent control" was not a board-equivalent denominator.
11. **no-verdict as a terminal + unmeasured rollback** (A6): `READ_C_WALL_SCATTER_NO_VERDICT`
    closes R60 holding two labelled percentages (control 66.62483694380053% and candidate
    48.732066852181916% of the 9609.1 tok/s anchor) and hands the operator nothing to grade; R62
    then deletes the GQA code (325 lines) with no card run, so the wall state of the tree the next
    round measures on is unsourced.

## REFUTED BY EXAMPLE

**The A2 environment law, refuted by five runs of one binary (md5 `7f741814096164ab1883328c11882965`):**
r54-attempt1 steady positions 1-4 mean **150.875 ms**, positions 5-9 mean **157.487 ms**;
r55-phi4 positions 1-4 mean **151.968 ms**, positions 5-9 **157.450 ms**;
r59 (three separate fresh-environment runs) positions 1-4 mean **149.894 / 149.575 / 149.555 ms**.
At matched positions the "drifting" environment is **0.9-1.6% faster**, well inside the 5.454 ms
band. The 4.1% headline is what you get for comparing a 4-rep steady median with a 9-rep steady
median of a wall that climbs 6.6 ms inside one process.

**The A1 refutation proposed in the audit brief, itself refuted:** `git show 6312ad6:...qmm.hip |
grep "Mrun == 977"` returns nothing (board source predates `d757a28`), and the `948ec28b` graded
leg printing `pipe=121/125, WMMA=0` at M=977 in `r47-cope` proves that wheel's binary has no live
guard. So no build in the bank shows the guard active with the cache still engaged.

**The "one cause explains the mistral crashes" claim, refuted by the constant:** `cache_peak
8707375104 / effective_cap 8589934592` in every rep of R52 (10), R55b (10), R57 processes 1, 2, 4
(27) - and 37 of those ~40 reps did not crash; the dry run allocated the failing 117,440,512 bytes
successfully in all four processes.

## WHY WE ARE NOT MAKING PROGRESS

The graded job has had its fast path deliberately switched off, and its worst candidate left
switched on, since the R46 "measurement guard": for fourteen rounds every lane-head build printed
`qmm:WMMA=125` at the graded shape instead of `pipe=125`, i.e. 536.834 ms against the board's
155.2205 ms, and R58 and R59 made their round-ending decisions on that inflated denominator - R58
killed the attention lever on it, R59 blamed a phantom build-environment drift for it. When the
guard was finally reverted (R60) the wall came back to 208.85 ms, not to the control's 152.76 ms:
the leftover 56.09 ms is the GQA edit still in the tree, since deleted (R62) without a measurement.

The one round that produced a prefill figure at or above the minimum bar - R57's mistral face at
308.9435 ms, which is 83.20% of the 4197.9 tok/s reference pin against an 80% floor, with the
third process at 79.24% (inside the operator's own +-5% tolerance) - was filed UNRESOLVED with no
board row because of a two-sided 3-SEM band and a percentage-free terminal, so the operator never
saw a bar decision to make.

Of fourteen rounds inside roughly two lane hours, about 200 seconds were card time and nine
produced nothing the prefill bar could use, because they were designed as dtype, instrument and
build-environment questions rather than as bar questions - and the phi4 bar figure has not been
measured once on the 10-rep protocol the bar's own denominator requires.

## THE CHEAPEST NEXT TEST

R60 already ran the guard-revert test, so the cheap test has moved on. The tree now carries the
unmeasured R62 GQA rollback, and the lane has not produced one 10-rep steady-n=9 phi4 figure
since the guard went in. **Run ONE phi4-mini graded arm, 10 reps, on the current tree and read it
against the frozen 155.2205 +- 5.45 ms denominator with the 10-rep steady window - no new
protocol, no in-session control - and check the route counters print `pipe=125`/`hits=125`.**

**The cheapest check that would have prevented the largest loss: assert the printed route at the
graded shape before accepting any wall or candidate comparison** - "`WMMA=125` with `hits=0` at
Mrun=977 means this build carries the R46 measurement guard, so no wall from it is comparable to
155.2205 ms". It cost **zero extra card seconds** (the counters were already printed, and R58
gate1 already recorded `qmm:WMMA=125` matching between candidate and parent and called it a PASS),
and it was available the whole time from R46 onward, re-checkable at 02:04Z (R58 gate1) and
02:18Z (R59 board control, `hits=125` at 149 ms sitting next to the 536 ms guard build). It would
have prevented R58 killing a lever on a 3.46x denominator, R59's 141 s of builds chasing an
environment law, and fourteen rounds of wall bookkeeping on a build that cannot take the fast path.

Cost: ~30-60 s CPU build (R59's board builds took 28 s and 57 s per the stamps) plus ~22 s card
(R55's identical arm stamped 22 s). Total ~22 s of card. It is required because both R59 and R60
ran their wall gates on 5-rep arms (steady n=4) against a 10-rep (steady n=9) denominator.

It is cheaper than everything it gates:
- the parked R41 bisect and the GQA retest (R58 spent a build cycle and 92 s on a comparison that
  stays uninterpretable until this arm says where the clean wall is);
- the R59 proposal to register an in-environment paired control - a gate/denominator change that
  needs operator sign-off plus a protocol registration. If the 10-rep arm lands in band, the
  "walls shift more than my band" premise dies for free and the gate stays where the operator left
  it. Note R60's own board control printed 152.76 ms where R59's identical binary and identical
  5-rep protocol printed 148.67/149.27/149.90 ms: ~2% session-to-session scatter on top of the
  in-process ramp, which together cover the whole 4.1% "drift" without any environment law;
- a second 117 MB allocation/instrument round, since the phi4 bar figure - not the mistral state
  mystery - is the thing the minimum bar is waiting on.

Second, and it costs zero card seconds: put the R57 mistral figure to the operator as a question
("83.20% of the pin, 79.24% worst process, 219 evictions/rep churn state - is that a board row?"),
because it is a bar decision, not a gatekeeper ruling.

## OUT OF SCOPE / NOT RE-DERIVED (marked cannot-tell)

Frozen anchor values (155.2205 ms, 101.8 ms phi4 reference, 4197.9 tok/s mistral pin, 5.454 ms band),
the decode-leg battery provenance, and all pre-R52 medians were taken as given per the audit
standing exclusions (audited in cope 4152/4153). R52-witness elapsed time is not stamped in the
dirs I read - cannot tell. The R58 card-vs-build second split inside its 92 s total is
stamp-ambiguous (build logs do not all carry DONE pairs) - cannot tell precisely; the card share
is at most ~60 s. The identity/bandwidth class of the traced GPU was read from
`1962780_agent_info.csv` (128 SIMDs, gfx12x) and no vendor spec sheet was consulted, so the
"4.85 TB/s is above this card" sentence is an order-of-magnitude argument, not a spec check.
