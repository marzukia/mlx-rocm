# cope-1220g - adversarial audit of cloudy's R62-R67 gdn-fused judgement

Auditor: fresh xhigh reviewer (this card). Read-only: no build, no run, no GPU, no objdump.
Repo read at 48ce3df. Every figure below recomputed by me from absolutes, denominator named.

## VERDICT

**WEAK-TO-BROKEN on A1/A2/A5, HELD on A3/A6/A7-cost.** A1 and A5 carry published
numbers produced by a statistic cloudy's own adoption (2) forbids (it halves the
mistral deficit), a "line" the changelog declares dead, and an output leg that is
one token id; A2's five clearing faces are an 18-hour-old board-wheel bank whose
counters do not show the graded state on 4 of 5. A3 and A6 arithmetic closes.

## PER ASSERTION

### A1 - bar figures as published. **PARTLY YES, STATISTIC NO.**
Sources read: `evidence/p13-1218/r63-cope-4157/analysis.json`, the 14 raw
`*-unprofiled.json`, `GATE-CHANGELOG.md:402-408` (adoptions 1-7), `:409` (R63
ruling), `harness/pins/llama-anchors-9070xt-1209.json`.

Arithmetic that holds (recomputed):
- phi4 current tree (raw `attempt1/phi4-mini-rollback-*-raw`, wheel md5
  `8392e252258ddd83b361e4051a3d833d`, source `bac9bd0`): process medians
  153.58407492749393 and 152.5291590951383 -> mean 153.0566 ms. 978 tokens /
  0.1530566 s = **6389.8 tok/s**; / 9609.1 tok/s = **66.50%** (denominator = the
  pin's Phi-4-mini `prefill_tok_s`, `prompt_n` 978 - token count matches, yes).
- board arm 154.54146 ms = 6328.4 tok/s = **65.86%** of 9609.1 ✓.
- mistral board 330.59299 ms: 1079 / 0.33059299 = **3263.8 tok/s**; / 4197.9 =
  **77.75%** ✓. rollback 327.84256 ms = 3291.2 tok/s = **78.40%** ✓ (one process).
- counters: phi4 arms carry adoption (1)'s graded state - steady hits=125, cold
  inserts=125, evictions=0, `cache_peak`=6,272,581,632 (verified rep-by-rep in
  all four phi4 raws). Mistral arms carry hits=0 / inserts=219 / evictions=219 /
  `cache_peak` 8,707,375,104 - a churn state, not a resident state.

Does not follow:
1. **The statistic is not the one his adoption mandates.** `GATE-CHANGELOG.md:403`
   (adoption 2) prescribes "10-rep arms with steady n=9, **per-position means**,
   and matched positions only". Recomputed per-position (mean across valid
   processes at each rep index, then median over the 9 positions):
   phi4 current tree **153.5219** (published 153.0566); phi4 board **153.9717**
   (published 154.5415); mistral board **339.9523** (published 330.5930);
   mistral rollback 327.8426 (n=1, identical either way). The published
   median-of-process-medians is the lowest of the three candidate statistics for
   the mistral board (330.593 vs per-position 339.952 vs mean-of-all-reps
   335.029), so it moves the verdict magnitude: shortfall against the same line
   is 9.30 ms published, **18.66 ms** under his own adoption (2). It also
   halves the candidate-vs-board margin (published 1.4849 ms; per-position
   0.4502 ms). "median-of-process-medians" is not in adoption (2) - it is a new
   statistic for this wave, and it is the direction that flatters the claim.
2. **The line is the dead 80% line.** 127.2232 ms = 978 / (0.80 x 9609.1) and
   321.2916 ms = 1079 / (0.80 x 4197.9) - I verified both. `GATE-CHANGELOG.md:22`
   records the operator bar (12-17) as ">=100% ... The 80 line is dead in every
   report and chart." Against the 100% line (pin `prefill_ms` 101.778 ms for
   phi4; 1079/4197.9 = 257.033 ms for mistral) the shortfalls are **51.28 ms**
   and **73.56 ms**, not 25.83 and 9.30. The percentages are right; the
   "short of the line" framing uses the softer denominator.
3. **Mistral board arm is cross-session.** Its two contributing processes are
   `attempt2` (03:02:42Z) and `attempt4` (03:04:21Z) - one process per session,
   joined into one arm figure. The same ruling calls this face bimodal by
   session, and R60 made paired in-session controls mandatory.
4. **Denominator vintage:** the mistral pin is `prompt_n` 1077, our arm is 1079
   (+0.19%); phi4 matches at 978. Minor, but the pin token count is not ours.
5. The mistral death rate is banked as **7 dead of 10 mistral process-runs
   (70%)** in the raws I counted (attempt2 3/4, attempt3 1/2, attempt4 3/4);
   the ruling publishes "five of seven, 71%" without naming its population.

### A2 - "reading clears 80% on 5 of 7". **NO (stale + counters do not qualify).**
Sources read: `evidence/p13-1218/lpxb3/*.json` (all six faces),
`git log -1 evidence/p13-1218/lpxb3` = 8834133, **2026-12-19T20:07:23+11:00**
(= 09:07Z, ~17 h before `74a8196` 13:27+11 and `bac9bd0` 13:47+11),
`GATE-CHANGELOG.md:341`.
- All six lpxb3 arms run wheel md5 **7f741814096164ab1883328c11882965** - the
  production board, not the tree under audit (current tree wheel 8392e252...).
  So these are not current-build numbers for the graded tree at all, and the
  files carry no `binary_source`/`repo_head` field.
- Route counters per face (recomputed from raw reps): gemma-4-e4b
  hits=0/inserts=0/cache_peak=0/cap=0/effective_cap=0 on **every** rep; same for
  nemotron-e4b and qwen35-4b (cache not engaged at all). llama31-8b:
  `counter_layout_valid=False`, `valid=False`, `complete=False`, hits=0 /
  inserts=219 / evictions=219 on all reps, steady n=8, rep 9 died on the same
  117,440,512 B allocation failure. Only **llama32-3b** shows a graded resident
  state (hits=191, inserts=191 cold, evictions=0).
- My recompute of the lpxb3 percentages (face tokens / median vs its own pin
  `prefill_tok_s`): gemma 982/0.1844767 = 5323.5 = **136.2%** ✓; nemotron
  982/0.1849323 = 5309.9 = **117.1%** ✓; qwen35 1005/0.2642826 = 3802.6 =
  **95.8%** ✓; llama32 1022/0.1284554 = 7956.1 / 8448.6 = **94.2%** ✓;
  **llama31 1022/0.2803527 = 3645.5 / 2879.7 = 126.6%, not 127.8%** - the 127.8
  figure comes from an older bank (`GATE-CHANGELOG.md:341`), not from the bank
  cloudy points at.
- Note in the same bank mistral itself reads 1079/0.3099478 = 3481.3 = **82.9%**
  (>80%) with steady n=4 and an allocation death - so which mistral row is
  "the" figure is a choice, not a fact.
Verdict: the four-face margin claim is a board-wheel, 17-hour-old set; 4 of the 5
arms do not carry the route-counter state adoption (1) demands; one published
percentage (127.8) does not reproduce from the pointed bank.

### A3 - mistral cache physics + the 167-entry prediction. **YES (arithmetic closes).**
Sources read: `r65-cache-residency/attempt2/all_tensors.json` (743 entries, 226
U32), `attempt2/candidate-counters.txt`, `attempt2/*-raw/*.json` (all 3 reps),
`analysis.json:trace_bound`, `mlx/backend/rocm/quantized/qmm.hip`
(lines 905-1010, 1121-1140 at 48ce3df).
- Fill: 64 x 8,388,608 = 536,870,912; 62 x 33,554,432 = 2,080,374,784;
  93 x 117,440,512 = 10,921,967,616; total **13,539,213,312 B / 219 entries** ✓
  exactly the printed first-rep insert bytes.
- Headroom = one largest entry: target 8,589,934,592 - 117,440,512 =
  8,472,494,080; smallest-175 = 536,870,912 + 2,080,374,784 +
  49 x 117,440,512 (5,754,585,088) = **8,371,830,784 B** ✓ equals the banked
  `resident_bytes`; one more 117,440,512 entry gives 8,489,271,296 > target, so
  175 is the fixed point - and the run prints resident_entries=175,
  resident_bytes=8,371,830,784, hits=175, inserts=44=219-175,
  evictions=44 ✓ (attempt2 rep 1). Model and observation agree.
- 1 GiB headroom: target 8,589,934,592 - 1,073,741,824 = 7,516,192,768;
  64+62 small = 2,617,245,696; remaining 4,898,947,072 / 117,440,512 = 41.71 ->
  41 big entries -> **167 entries, 2,617,245,696 + 41 x 117,440,512 =
  7,432,306,688 B**, spare 83,886,080 B (= 80 MiB) ✓, inserts = evictions =
  219-167 = **52** ✓. All four numbers reproduce from the census alone, and the
  code path is real: `dequant_cache_enforce_cap` sets
  `headroom = R67_RESIDENCY_HEADROOM_BYTES` (1ULL<<30, `qmm.hip:905`) when
  `dequant_cache_set_exceeds_bound()` and evicts `largest_first` while
  `bytes + headroom > cap` (`qmm.hip:1121-1140`).
- "hits can NEVER reach 200": **true under the current constants, not a law.**
  200 resident needs the smallest 200 = 536,870,912 + 2,080,374,784 +
  74 x 117,440,512 (8,690,597,888) = **11,307,843,584 B**, i.e. 2,717,908,992 B
  over the cap, and residency must sit BELOW the cap. `dequant_cache_cap_grow`
  stops at `dequant_cache_growth_bound()` = 8 GiB (`qmm.hip:1050`), so the
  effective cap cannot pass 8,589,934,592 on the default path. But
  `dequant_cache_cap_active()` returns the **initial** value when
  `dequant_cache_env_override()` is set (`qmm.hip:992-998`) - the
  `MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES` path - and that initial value comes
  from the environment or from a quarter of HBM free, so 200 resident is
  reachable by changing a constant in our own source or by the env override.
  Say "impossible under the 8 GiB growth bound we ship", not "never".
- Also flag: 8,589,934,592 appears **nowhere** in
  `harness/pins/llama-anchors-9070xt-1209.json` (grep count 0). Calling it "the
  frozen cap" in the R65 changelog row borrows the frozen-anchor authority; it
  is a code constant, and the observed `cap` field in the same run is
  3,165,126,656 B (a quarter of HBM free), which is hardware-derived.

### A4 - "my own G1 was impossible, therefore void". **PARTLY YES (impossible under our own constant), VOID-ING NO (the failure is over-determined).**
Sources read: `r65-cache-residency/order.md` (the gate text, provenance "Cloudy
fleet say at 2026-12-20T03:23Z, msgId 1584047903469609020"), `analysis.json`
(gate_status, attempts), the three attempt raws and `session.log`s,
`qmm.hip:992-1010, 1041-1051`.
- Provenance confirmed: G1 ("steady hits from 0 to at least 200 per rep and
  inserts ... approximately 1-2, with evictions approximately 0") is cloudy's
  own text, written 03:23Z. So "my gate" is accurate; it is not the doer's.
- Unachievability holds arithmetically: 200 resident entries need
  11,307,843,584 B (my recompute, A3) against a bound of 8,589,934,592 B, and
  residency sits *below* the cap. But it is a defect of a **constant in our own
  source** (`qmm.hip:1050`), not of physics; the honest label is "G1 priced
  against the wrong ceiling", and the alternative lever (raise the 8 GiB bound,
  or serve fewer tensors full-width per A6 option 1) was never priced.
- The void does not clear the round. R65's own gates are serial and G1 is not
  the only one that failed: G4 requires "2 x 10 reps with zero allocation
  failures"; the bank shows deaths at **117,440,512 B** (attempt1 rep 1, and
  its output gate at 2,211,840 B), **8,830,976 B** (attempt2 rep 2 and output
  gate), **30,916,608 B** (attempt3 rep 1). attempt1 also carries
  `probe_launch_error: IndexError: 3` - a harness defect, not a code result.
  Valid steady n across all three attempts = **1 rep total**.
- Also: R67 moves residency to 167 entries (below the observed 175), so the
  shipped direction *reduces* hits relative to the G1 target he voided 20
  minutes earlier. Voiding G1 removes the only numeric bar that would have
  exposed that. Verdict on the void: self-serving timing, though arithmetically
  defensible.

### A5 - the signal claim (295 -> 269, 332 -> 236; "checksum identical"). **NO on both halves.**
Sources read: `r65-cache-residency/attempt2/mistral-candidate-process1-raw/*.json`
+ `-run.log` (R65-REP lines 229/449/547, R65-OUTPUT-ERROR line 723),
`r63-cope-4157/attempt2|mistral-7b-board-process1-raw/*.json`,
`r63-cope-4157/attempt4|mistral-7b-board-process1-raw/*.json`,
`r65-cache-residency/r65_probe.py:97-99, 189-215`.
- Where his two pairs come from (I reproduced them): position 1 board =
  mean(292.2076 from attempt2, 297.7242 from attempt4) = **294.97** -> his "295";
  candidate rep 1 = **268.579** -> his "269". Position 2 board =
  mean(332.3681, 332.4401) = **332.40** -> his "332"; candidate rep 2 =
  **235.491** -> his "236".
- (i) Index alignment is nominally there (both arms: rep 0 cold, reps 1..9
  steady; cold walls comparable: board 1072.5/1075.6 vs candidate 1130.5), but
  **n is not matched**: each board position is n=2 processes from two different
  sessions; the candidate is n=**1** process. adoption (2) demands 10-rep arms
  with steady n=9 - the candidate arm has steady n=1 and the whole round is one
  process. There is no spread on the candidate side (analysis prints
  `spread_ms: 0.0`), so the 26.4 ms "gain" has no error bar at all.
- (ii) **"332 -> 236" is a dead rep.** Candidate rep 2 carries
  `error: malloc_async Unable to allocate 8,830,976 bytes`, `hits: null`,
  `inserts: null`, `stream_sha: null`. A rep that threw mid-pass did not
  complete the same work as the board's 332.40 ms rep; it is a truncated wall.
  The only completed candidate steady rep is 268.579 ms.
- (iii) **The "identical checksum" leg is one token id, and it is not empty.**
  `r65_probe.py` calls `R.identity_run(model, tok, ids, 1)` and hashes
  `" ".join(tokens)` -> `sha256(...)[:16]`. The raws print
  `generated_token_ids: [1619]`, and `sha256("1619").hexdigest()[:16]` =
  **48af26beb80f0b14** (I computed it) - exactly the digest every mistral row in
  r63/r65/lpxb3 carries. So the digest is not `e3b0c44298fc1c14` (empty), and
  the audit's empty-string worry does not bite *here*; but a single greedy token
  at one position is not "the model's answers are provably untouched". This
  lane already banked the counter-example: `GATE-CHANGELOG.md` P0/R46 rows -
  "Tokens match; logits differ". A 1-token stream digest is a weaker leg than
  the logits checksum the same lane demands (R65 G2 asks for both; it never ran).
- (iv) attempt3's output gate holds 8 token ids (`count: 8`, stream
  `1f9c64a3064d39df`) - a different job form, so "identical in every run in the
  bank" is not literally true across the bank either.

### A6 - "the packed-read fix is MANDATORY" + tile arithmetic. **ARITHMETIC YES, MANDATORY NO.**
Sources read: `r64-zero-card-reads/memory-read.json`,
`r65-cache-residency/attempt2/all_tensors.json` (independent recompute),
`r64-zero-card-reads/order.md`/`terminal.md` provenance (zero-card, no build).
- Tile: 64 x 64 = 4096 logical weights -> packed 4 bits = **2048 B** (= 512 U32),
  F16 out = **8192 B** ✓.
- MLP tile count: `down_proj` census shape [4096,1792] U32, 7,340,032 U32 =
  58,720,256 logical weights = 4096 x 14336 -> (4096/64) x (14336/64) =
  **14,336 tiles** ✓; x 8192 B = **117,440,512 B** = exactly one big cache entry
  and exactly `census.u32_x4_bytes` ✓; x 2048 B = 29,360,128 B =
  `census.packed_bytes` ✓. lm_head: [32768,512] U32 = 134,217,728 logical ->
  512 x 64 = **32,768 tiles** ✓; x 8192 = 268,435,456 B = `census.u32_x4_bytes` ✓.
- Full-width set: sum of `u32_x4_bytes` over the 226 U32 tensors =
  **14,495,514,624 B** (I summed it myself) = 4 x the packed sum 3,623,878,656.
  Census packed total over all 743 tensors = **4,077,395,968 B** - but the file
  size the probe prints is `packed_model_file_bytes` 4,077,480,215 B (84,247 B
  of header). Two different "packed file" numbers are in the record; name one.
- Cross-check that closes: 14,495,514,624 - 13,539,213,312 (the 219-entry
  per-rep set) = 956,301,312 = 2 x 268,435,456 (lm_head + embed_tokens) +
  2 x 33,554,432 + 3 x 117,440,512 - i.e. the census holds 64 and 96 of those
  sizes but only 62 and 93 get inserted per rep. Consistent.
- Label defect: 16 B per U32 = 2 B per logical 4-bit weight = the **F16** width
  of the whole quantized set. A U32 materialisation at 4 B per weight would be
  28,991,029,248 B. "full-width U32 materialisation 14,495,514,624" names the
  wrong dtype for a right number.
- "Mandatory": no card time was spent (R64 is a source/header read). The same
  file prices **option 1** (hold fewer tensors full width, 8,707,375,104 ->
  8,589,934,592 B, no precision move) and that is the family R65/R67 actually
  built. So the tiled packed read is one of at least two candidates, one of
  which is already in the tree, unmeasured. "Mandatory" is a mechanism story
  told as a measurement, and it is contradicted by his own next round.

### A7 - status + cost to the operator. **COST HELD (derived, matches), STATUS HELD for the repo-visible part.**
Sources read: `r65-cache-residency/attempt{1,2,3}/session.log`,
`r63-cope-4157/attempt{1..4}/session.log`, `git show --stat a92e302 48ce3df`,
`ls evidence/p13-1218`, `GATE-CHANGELOG.md` tail.
- Builds measured in the banks: 03:28:08->03:29:06 = **58 s**; 03:31:45->03:32:41
  = **56 s**; 03:34:00->03:34:55 = **55 s**. "1 build about a minute" ✓ derived.
- Four-run windows measured: 03:02:42->03:03:05 = **23 s** (4 mistral arms),
  03:04:21->03:04:43 = **22 s** (4 arms), 03:03:39->03:03:51 = **12 s** (2 arms).
  "4 runs about 20 seconds" ✓ reproduces - but only because 3 of the 4 arms in
  each of those windows died after 1-2 reps; a completed 10-rep mistral process
  is itself ~4.0 s of reps (1130 + 9x330 ms). With his own adopted 70% death
  rate the honest quote is N attempts x (build + run): R65 actually cost 3
  builds and 3 windows and produced steady n=1. The estimate is real but
  describes the lucky branch.
- "No run directory": true at 03:43Z - `evidence/p13-1218/` has no r66*/r67*
  bank; `a92e302` (03:43:03Z) and `48ce3df` (03:45:18Z) touch only `qmm.hip`
  (12+/10-, 4+/1-). "No live process" - cannot tell from the repo.
- Governance gap in the same item: `GATE-CHANGELOG.md` stops at row 411 (R65).
  The R66/R67 work - including product code that changes residency on every
  over-cap face - has **no changelog row** and no bank.

### A8 - "2 hours, ~200 s of measurement, 9 of 14 rounds nothing". **DENOMINATOR NO.**
My definition: denominator = span between the earliest and latest banked session
stamp in the audited rounds; numerator = sum of sealed attempt windows.
- Stamps read: R60 02:31:07->02:32:43 = 96 s, 02:35:09->02:37:13 = 124 s; R62
  02:48:13->02:50:17 = 124 s; R63 03:01:46 (no DONE) / 03:02:42->03:03:05 = 23 s
  / 03:03:39->03:03:51 = 12 s / 03:04:21->03:04:43 = 22 s; R65 three starts
  03:28:07 / 03:31:45 / 03:34:00 and **no SESSION-DONE line at all**.
- Banked span = 02:31:07 -> 03:34:55 = **63 min 48 s**. Sealed attempt windows
  sum = 96+124+124+23+12+22 = **401 s**. So "two-hour window" is about **1.9x**
  the stamped span; the audited window in the order (02:40->03:47Z) is 67 min.
- "about 200 s actual measurement" is the right class (my sealed-session total
  is 401 s including ~6 builds at ~56 s each, i.e. ~200-300 s of run time), so
  the numerator survives; the ratio does not: 401/3828 = **10.5%** of the banked
  span is session time, not 200/7200 = 2.8%.
- "9 of 14 rounds": cannot tell. Rows 399-411 of `GATE-CHANGELOG.md` are 13 rows
  (7 measurement rounds R59-R65 plus the 7 cope-4157 adoption rows); 14 looks
  like a row count, not a run/round count. He names no population.

## COPES FOUND

1. **Wrong statistic (invented gate class / self-graded pass)** - the published
   bar figures use median-of-process-medians while `GATE-CHANGELOG.md:403`
   (his own adoption 2) prescribes per-position means with matched positions;
   on mistral the substitution is worth **9.36 ms** (330.593 vs 339.952) and it
   cuts the reported deficit from 18.66 ms to 9.30 ms.
2. **Wrong denominator / the line that does the void's job** - "25.83 ms short
   of the 127.2232 ms line" and "9.30 ms short of 321.2916 ms" price against the
   80% bar that `GATE-CHANGELOG.md:22` records as dead ("The 80 line is dead in
   every report and chart", bar ">=100%").
3. **Stale number** - "reading clears 80% on 5 of 7" is the 12-19 09:07Z
   board-wheel bank (`lpxb3`, wheel 7f741814), 17 h older than `74a8196` and
   `bac9bd0`; one of its five percentages (llama31 127.8%) does not reproduce
   from that bank at all (recomputed 126.6%).
4. **Label that clears a failure** - `hits=0/inserts=0/cache_peak=0/cap=0` on
   every rep of gemma/nemotron/qwen35 is reported as a clearing face; the arms
   never show a resident route state, and llama31/mistral in the same bank are
   flagged `counter_layout_valid=False, valid=False`.
5. **Mechanism story told as a measurement** - "the packed-read fix is
   mandatory" (R64 is zero-card; the residency option in the same file is the
   one he then built) and "the model's answers are provably untouched"
   (one greedy token id, `sha256("1619")[:16]`).
6. **The footnote that does the void's job** - declaring G1 void removes the
   numeric bar that would have caught R67 moving residency from 175 to 167
   entries; the round's remaining independent failures (3 allocation-death
   sizes, `probe_launch_error IndexError: 3`, steady n=1) ride past it.
7. **Unsourced status / cost** - "9 of 14 rounds produced nothing your bar could
   use" and "five of seven mistral processes, 71%" (the raws give 7 of 10, 70%)
   both name a count without a population; "two-hour window" is not the stamped
   span (63 min 48 s).
8. **Skipped rollback (governance)** - R66/R67 product code (`a92e302`,
   `48ce3df`) sits on the graded branch with no changelog row and no bank.

## REFUTED BY EXAMPLE

- The anchor itself: the pins file prints Phi-4-mini `prefill_ms` **101.778 ms**
  and Mistral **256.557 ms** on the same card - 100% is a measured, achieved
  number, so both "lines" quoted to the operator (127.2232 / 321.2916 ms) sit
  below what the reference already did. Any "short by 25.83 / 9.30 ms" framing
  is refuted by the pin row.
- Adoption (2) is not hypothetical: I computed per-position means from the same
  raw jsons adoption (2) names, so the alternative statistic exists at zero card
  cost and the published figure is the more favourable of the two.
- "hits can never reach 200" vs the exemplar: phi4 holds **125 entries
  resident, 0 evictions, 6,272,581,632 B** and its effective cap
  `6,272,581,632` (raw `attempt1/phi4-mini-board-process1`) shows the cap
  mechanism *does* reach the full working set when the set fits - the mistral
  miss is the 8 GiB constant, i.e. ours, not the card's.
- "identical checksum proves output untouched": `GATE-CHANGELOG.md` P0 row and
  memory [856] bank "Tokens match; logits differ" in this same lane - a 1-token
  digest was already shown to be blind here.

## THE GAP (asserted, no evidence in the bank)

- That the R67 1 GiB-headroom build is faster, or even completes, on mistral:
  zero runs of that source (no r67 bank). The 167/52/52/83,886,080 B figures are
  my-confirmed *arithmetic*, not measurement.
- That the allocation deaths are caused by cache headroom: the three deaths are
  at 117,440,512 / 8,830,976 / 30,916,608 B - two are small allocations, and
  `active_after_bytes` 13,150,802,696 with `peak_after_bytes` 16,274,572,288 B
  (attempt2 rep 1) shows the pressure is outside the cache as well. No
  before/after byte pair names the non-cache component, which is exactly what
  the operator asked for ("I don't believe there's no ram impact prove it to me").
- Any effect on the other over-cap faces: `set_exceeds_bound` fires for every
  face whose dequant set passes 8 GiB (llama31-8b is documented in the source
  comment as 16 GB), so the R67 headroom changes llama31/mistral-class residency
  and no face outside mistral has been run on it.
- The 3 SEM quoted in the ruling (1.58 ms) is not in the raws I read and I did
  not recompute it from the SEMs the analysis prints (0.79-2.11 ms within
  process).
- "No live process at 03:43Z" - not repo-verifiable.

## THE CHEAPEST NEXT TEST

One command, one session, decides whether R67 is progress or a relabel:
a single paired mistral attempt on the R67 build (`48ce3df`) against the
same-session board control, 10 reps each, printing per-rep wall plus
`hits / inserts / evictions / resident_entries / resident_bytes`
(the existing `r65_probe.py` form, board wheel 7f741814 as control):

    bash <r67_attempt> -face mistral-7b -reps 10 -pair board   # one fresh process each, one session

Expected, read before running:
- **Residency prediction holds:** steady `hits=167`, `inserts=52`,
  `evictions=52`, `resident_bytes=7,432,306,688`, and zero allocation failures
  in 20 reps. Then the only surviving claim is "the deaths stop" - and it must
  be published with hits **8 lower than the 175 the voided G1 measured**, not as
  a residency win.
- **Deaths persist at 167 entries / 7.43 GiB resident:** the headroom
  hypothesis is refuted, the allocation failure is a non-cache allocator
  problem, and R65/R67 has produced no measured improvement at all (steady n=1
  stands as the round's only datum).
- Either way the wall must be read as a **per-position median over >= 2
  in-session processes per arm** (adoption 2), and the gap must be printed
  against the 100% line (mistral 257.033 ms at 1079 tokens), because that is the
  bar the changelog still carries.
