# cope-1219d - adversarial card on the 08:15Z/08:22Z ruling set

Auditor: fresh session, job 4120. Worktree `/srv/fleetwork/work/4120` at tip `d6604f3`
(branch `cope/1219d`). Read-only: no build beyond the repo's own pre-commit run, no GPU,
no model load, no nm/objdump. Every figure below recomputed by me from artifact absolutes.

## VERDICT: BROKEN

Three load-bearing assertions are contradicted by source I read this run:
A7 (the death cause of attempt 2), A12 (six-of-seven presented as current across a wheel
boundary), A13 (the identifier-family zero). A5 and A9 survive in direction but their
stated evidence is the author's framing, not the artifact's.

Counts: HELD-clean 8 (A1, A3, A4, A6, A10a, A11, A13-partial, A8-partial) / refuted 3
(A7, A12, A13-leak) / framing-not-source 3 (A5, A9, A14) / partial 1 (A15).
Copes named: 7. Not-listed items audited: 9.

## PER ASSERTION

### A1 - 154.119 ms accepted as the single figure, other two published as reproductions: YES
- `evidence/p13-1218/lpx23a4/our.log` + `lpx23a4b/our.log` + `lpx22a3/lpx22_phi4-mini.log`:
  I sorted the per-rep `wall_ms` fields myself and took the median of the 9 `cold=False` reps:
  **154.119** (spread 18.198), **152.378** (14.014), **155.810** (20.260). All three medians
  and all three spreads reproduce digit for digit.
- Register `12-19 08:2xZ` (line 293): "the ORIGINAL bank stands and the two are published
  separately, never averaged" - so no averaging was done. Follows.
- Pointer error in the author's own list: 155.81 lives in `lpx22a3` (round 22), NOT in
  `lpx20a1` (round 20, wheel `7d405d81`, `L20-PROCESS-RC rc=1`). All three readings ride
  wheel `7f741814` - verified in each session.log `WHEEL-SO-MD5` line.

### A2 - one memory state behind all three: YES
- `lpx23a4/our.log:19`, `lpx23a4b/our.log:19`, `lpx22a3/lpx22_phi4-mini.log:1271`
  (`B-L22-REP rep=8/9`): `hits=125` per steady rep, `inserts=125` on rep 0 only,
  `evictions=0` in every rep, `cache_peak=6272581632` = `effective_cap=6272581632`.
- Record note (not listed by him): round 22 labels the field `cap=6272581632` where round 23
  labels the same quantity `effective_cap=6272581632` and puts `cap=3147825152` in a different
  slot. Same numbers, renamed field - a field-name break across rounds in one campaign.

### A3 - 66.0% graded, FAIL: YES (recomputed)
- Denominator, in words: the frozen anchor rate for this same job - **9,609.1 tokens per second
  of prompt-only generation over the same 978 application token ids** - which the round-23 brief
  also states as its duration form, **101.778 ms** (`briefs/r23-sequential.md:9`).
- My arithmetic: 978 / 0.154119 s = **6,345.7 tok/s**; 6,345.7 / 9,609.1 = **66.03%**.
  Duration form: 101.778 / 154.119 = **66.04%**. Both forms agree, token counts equal on both
  sides, so the rate-vs-duration switch is safe here.
- Range: 978/0.155810 = 6,276.9 tok/s = **65.32%**; 978/0.152378 = 6,418.0 = **66.79%**.
  His 65.3-66.8% follows.
- His printed rate 6,345.9 tok/s is 0.15 tok/s above my recomputation (0.002%) - immaterial.
- The 80% line is the operator's, verbatim in register line 313 (msgId 1583613595525054606):
  "Why have we even started on decode work when the target was 80% min across prefill first
  you're fucking me off". FAIL stands at 66.0%.

### A4 - 26.9 ms to the milestone, 52.3 ms to parity: YES
- 0.80 x 9,609.1 = 7,687.3 tok/s -> 978/7,687.3 = **127.224 ms**; 154.119 - 127.224 = **26.895 ms**.
- 100% = 101.778 ms; 154.119 - 101.778 = **52.341 ms**. Both figures follow.

### A5 - 20.26 ms is the region's noise floor, so the reproduction legitimately passes: NO (framing)
- Source of 20.26: `lpx22a3/lpx22_phi4-mini.log:1272` - `spread_ms=20.26` is the **max-min
  range of 9 reps inside ONE process of round 22 attempt 3**, not a run-to-run floor and not
  the largest the region showed: the sibling sessions in the same round print **21.73**
  (`lpx22a1`) and **17.29** (`lpx22a2`). The published floor is one session's value, neither
  the min nor the max of the three he owns.
- The quantity the band is applied to is a median across processes; the observed cross-session
  median scatter in the same round is 154.00 / 154.78 / 155.81 = **1.81 ms**, and with round 23
  the set is 155.81 / 154.119 / 152.378 = **3.432 ms**. So the band is ~6x the scatter it is
  supposed to sit above.
- Materiality, computed: the band 154.119 +/- 20.26 = 133.859-174.379 ms = **76.0% down to
  58.4%** of the anchor. A band that calls 76.0% a "confirmation" of 66.0% cannot see 75.3% of
  the 26.895 ms the milestone needs. The reproduction test is real (the numbers do agree to
  3.4 ms), but the gate he says it "legitimately passes" is the loosest ruler in the bank, and
  his own 08:3xZ entry breaks it an hour later ("this session's own spread is 20.598 ms,
  marginally ABOVE the published 20.26 ms floor").

### A6 - 58 s across 5 processes with 3 failures: YES
- Per-attempt elapsed from each session.log's own stamps: a1 08:04:13->08:04:23 = **10 s**;
  a2 08:05:34->08:05:45 = **11 s**; a3 08:12:17->08:12:27 = **10 s**; a4 08:17:48->08:18:01 =
  **13 s**; a4b 08:19:14->08:19:28 = **14 s**. Sum **58 s**, 5 processes.
- Failures from the `PROCESS-RC` lines: a1 rc=1, a2 rc=1, a3 rc=1, a4 rc=0, a4b rc=0 = **3**.
- No contradiction with his earlier figures: a1+a2+a3 = 10+11+10 = **31 s**, matching the
  figure banked in `lpx23a3/attempt.md:5` and in the 08:1xZ entry. The day total grows, it does
  not disagree.
- Record defect he did not name: `lpx23a2/session.log:1` prints `attempt=1` for attempt 2, and
  `lpx23a4b/session.log:1` prints `attempt=4` for 4B. The self-labels cannot be used to order
  the attempts; only the stamps can.

### A7 - the three dead attempts died of two engines resident: NO (refuted for one of three)
- a1 (`lpx23a1/session.log:10`): `[malloc_async] Unable to allocate 15728640 bytes (HBM full
  after cache reclaim)` = residency class, **supports** it.
- a3 (`lpx23a3/session.log:17`, arm log line 344): same class, 50,331,648 B, **supports** it.
- a2 (`lpx23a2/session.log:14`): `RuntimeError: reference prompt_n is not 978: 975` - a
  token-length gate failure, **no allocation error anywhere in the bank**; `lpx23a2/attempt.md`
  says the model "loaded successfully" and "the first reference request then failed the
  pre-registered prompt-length gate". So "the three failed attempts died because two engines
  were asked to be resident" is contradicted by 1 of 3 banks, in the same commit range that
  banked them. The correct split is 2 memory deaths + 1 prompt-id death.
- The part that survives, and survives well: the necessity of the sequential design does NOT
  rest on that blanket. From `lpx23a4/session.log:10`: reference residency read
  **used=11,629,314,048 B** of a **17,095,983,104 B** card, leaving **5,466,669,056 B** free,
  against the churn-free state's own `cache_peak=6,272,581,632 B` alone - 6.27 GB of cache does
  not fit in 5.47 GB. Co-residency is arithmetically impossible without any weight-size term,
  so "~4 GB of weights" (which I found no print for in any round-23 bank - unsourced) is a
  redundant term in a claim that otherwise holds.
- His self-attribution as a design error, not a machine attribute, is the right label and is
  kept: the fix he ordered changes the schedule, not the hardware.

### A8 - the halved-cap state is one we never run: PARTIAL (counters yes, provenance no)
- Halved-cap counters, `lpx23a3/lpx23_phi4-mini.log:345`: `hits=0`, `inserts=325`,
  `insert_bytes=16320036864`, `lru_evictions=283`, `lru_evict_bytes=14187233280`,
  `cache_bytes_peak=2246049792`, `malloc_failures=4` (session CONFIG line 7: `dcache_cap=2147483648`).
- Default-cap counters, `lpx23a4/our.log:19`: `hits=125/rep`, `inserts=125`, `evictions=0`,
  `cache_bytes_peak=6272581632`.
  A 14.19 GB churn with zero hits against a zero-eviction warm state: the two states are
  demonstrably different, so the rejection is **supported by counters**.
- Two things it does not get from source: (i) I found no bank or brief that records the halving
  as **the doer's proposal** - in `lpx23a2/attempt.md` and `lpx23a3/attempt.md` the halved cap
  is the *disclosed bounded configuration of attempts 2-3*, i.e. part of the simultaneous-engine
  design being tested, and it died anyway; (ii) "a configuration we never run" is undercut by
  the accepted state's own margin: `cache_peak` equals `effective_cap` exactly, so production
  runs at 100% of that cap with zero headroom and any added demand evicts.
- Also unaddressed: the halved cap did not achieve the thing it was for (a3 still hit HBM-full),
  so "it would only measure a config we never run" is not the whole reason it fails.

### A9 - phase separation PROVEN by 4B's settled used, 4A's identical print was a defect: NO
- 4A's defect half is right: `lpx23a4/session.log:10-11` prints `used=11629314048` for
  `after_reference` AND `before_our_phase` - identical, so it separated nothing.
- 4B's half is the same print with the same defect: `lpx23a4b/session.log:10-11` prints
  `used=59916288` for BOTH phases - identical. By his own 4A logic, identical means proved
  nothing.
- The runner explains why, and it is structural, not a race: `r23_seq_run.sh:101-107`
  `stop_server` -> `sleep 1` -> `vram_print after_reference` -> `vram_print before_our_phase`.
  The "after_reference" sample is taken **after the server is already stopped**, so the session
  instrument can never show the reference resident. The fix in the tracked file is a fixed
  one-second sleep plus one more single sample - **not** the ordered fix ("poll device free
  memory until it stops falling (bounded) and print the settled value + sample count", 08:2xZ
  entry (4)), and **no sample count is printed in either bank**. So "both fixes ... verified by
  me in the tracked copy" verifies a different fix than the one he ordered.
- What does support the conclusion (and I verified it): the arm-side prints
  `B-L23S-O-FREE-BEFORE free_bytes=17036009472` (`lpx23a4/our.log`) and
  `free_bytes=17036001280` (`lpx23a4b/our.log`) - 17.036 GB free of 17,095,983,104 total,
  i.e. ~60 MB in use at our phase start - plus `lpx23a4b/terminal.md:3` "The reference server
  was stopped before the application phase started". The finding stands; the pointer he gave
  for it is the disqualified instrument.

### A10 - the unit defect confined to one summary line: first half YES, second half only for the pattern he tested
- Per-rep lines in the same bank, `lpx23a4/reference_client.log:7-16`:
  89.708, 90.247, 90.261, 90.305, 90.412, 90.453, 90.501, 90.536, 90.563, 90.639 ms.
  My median of those ten = (90.412+90.453)/2 = **90.4325 ms**; my max-min = 90.639-89.708 =
  **0.931 ms**. The summary printed `median_ms=90432.500 spread_ms=931.000` - the same two
  numbers in microseconds under a ms label. Confirmed, exactly as he said.
- Independent cross-check exists and I read it: `lpx23a4/reference_server.log:6914`
  `print_timing: ... prompt eval time = 90.54 ms / 978 tokens (10802.33 tokens per second)`.
  The measurement survives; only the label lied.
- Other-summary-line sweep, all five round-23 banks: `grep -hoE "[A-Za-z_]*_ms=[0-9]{4,}"`
  returns **only** `median_ms=90432` (2 hits: our bank + its session mirror). I also
  recomputed every steady/spread pair in rounds 22-23 from per-rep lines (A1 above) and the
  4B terminal's own lists (phase R median 90.529 / spread 1.158; phase O median 152.378 /
  spread 14.014, recomputed 14.014) - all agree.
- Limit, stated honestly: that sweep is keyed to a 4-digit magnitude. A wrong-unit line whose
  value stays under 1000 (e.g. a sub-millisecond µs field, or a tok/s figure under a ms label)
  passes it silently. He checked the one line he had been told about and then generalized; the
  generalization is right on the evidence available and unproven against that class.

### A11 - today's reference at 112.5% of its own anchor: YES, and it was published, not hidden
- a4: 978 / 0.0904325 s = **10,814.9 tok/s**; / 9,609.1 = **112.55%**.
  4B: 978 / 0.090529 = **10,803.9 tok/s**; / 9,609.1 = **112.43%**. Two sessions, `n=10` each
  (both `R-STEADY n=10` lines), spreads **0.931** and **1.158** ms. All four figures follow.
- Server corroboration: `reference_server.log:6914` prints 10,802.33 tok/s - within 0.01% of
  my 4B recomputation.
- Does quoting it change a graded claim? No - and he used it the right way: the grade runs on
  the frozen anchor, and he published the same-session ratio separately
  (08:2xZ entry: "we sit at 58.7% of today's reference"; my check 90.4325/154.119 = **58.68%**).
  The direction is against his own interest, which is the point: the frozen denominator is
  ~11% slower than the machine today, so the 66.0% is the flattering of the two published
  numbers, and he said so ("the reference runs FASTER today than the record we grade against").
  Refusing to re-point it is the operator's act (excluded here), and his use is consistent.

### A12 - "six of seven clear the 80% line on prompt reading" is current: NO - stale across the wheel
- Provenance of the six: register line 318 (12-18 20:3xZ) boards them from `evidence/ebar-1218`,
  `m1-1218`, `m2-1218` - reading leg: gemma 120.9, llama31 109.8, nemotron 104.0, qwen35 90.7,
  llama32 88.3, mistral 81.4, phi4-mini 59.3. The tracked prefill table for that era,
  `evidence/p13-1218/epref-a1/session.log:3`, stamps `WHEEL-SO-MD5 7d405d81`.
- The state he presents at 08:22Z rides the post-boundary wheel: every round 22/23 bank prints
  `WHEEL-SO-MD5 7f741814096164ab1883328c11882965`, and
  `evidence/p13-1218/cpp-build-6312ad6/MANIFEST.md:2-3` names both digests as PRE- and
  POST-BOUNDARY. That is a build boundary he himself declared (07:2xZ entry, line 296:
  "every prefill wall measured today is PRE-boundary and labelled so").
- What exists post-boundary: `grep -rl 7f741814 evidence/` returns only `briefs/`, `lpx22a1-a3`,
  `lpx23a1-a4b` - **phi4-mini only, one face**. Zero post-boundary artifacts for the other six.
  The repo does not contain the evidence his sentence needs.
- Refuted by example (below): the one face re-measured across that boundary moved by more than
  his own pass band.
- What would be required: the other six faces re-measured on `7f741814`, churn-free state,
  one process / ten reps each, against the same frozen reading anchors. That is 6 sessions and
  it is the missing artifact, not a wording problem.

### A13 - repo-state claims: MOSTLY YES, and one is refuted
- Repo checks, my own run at `d6604f3` in this worktree (clean, only `.fleetwork/` untracked):
  `pre-commit run --all-files` ->
  `check yaml Passed / clang-format Passed / black Passed / isort Passed / cmake-format Passed`,
  rc=0, and `git status --porcelain` afterwards shows **0 tracked files modified**. Pinned tools
  from `.pre-commit-config.yaml`: clang-format v21.1.8, black 26.1.0, isort 7.0.0,
  cmake-format v0.6.13, pre-commit 4.7.0. His "five hooks Passed, 0 modified" reproduces.
  Control I ran because it mattered: bare `pre-commit run` in a clean worktree prints
  `(no files to check) Skipped` x5 at rc=0 - vacuous - so the claim is only worth the
  `--all-files` form, which is the form that passes.
- Evidence record, my own run from `evidence/`: `md5sum -c EVIDENCE-MANIFEST.md` ->
  **318 OK, 0 md5 mismatches, 0 absent, rc=0**; `grep -c '^[0-9a-f]{32}'` = **318** entries.
  His "318 OK / 0 FAILED" reproduces (this is the manifest that read 203/18/4 at 3e025d4).
- Bank digests, my own run: the 4 post-scrub tracked copies in `lpx23a4/MANIFEST.md` and 4 in
  `lpx23a4b/MANIFEST.md` both verify (`md5sum -c --quiet`, rc=0, silent) - his "4/4 tracked
  copies each" reproduces. (A raw `md5sum -c` on the bank file fails on its own `raw/...`
  lines, which are box-only; that is expected, not a break.)
- Tracked file count: `git ls-files | wc -l` = **2,461** - his number, exact.
- Open PRs: `gh pr list --repo marzukia/mlx-rocm --state open --json number,title` -> `[]` =
  **0** - his number, exact.
- REFUTED: "operator path ... ZERO files and ZERO lines". My own scan
  `git grep -I -n -E "/home/[a-z]"` at this tip returns **2 hits in 1 file**:
  `evidence/p13-1218/cope-1218z.md:19` (`/home/cloudy/AGENTS.md section 4 lines 290-306`) and
  `:20` (`/home/cloudy/tmp/say_jimmy_1218z...`). The leak is inside the tracked copy of the
  previous adversarial card - the class of file the tree scan kept missing. Email / tailnet
  (100.95, 100.78) families: 0 hits by my patterns, so the rest of the sentence holds.
- CANNOT TELL: "the box-name word survives ONLY in 5 upstream ARM SIMD headers". The word is
  not in the tracked tree at all by design (`GATE-CHANGELOG.md:312` - the runner reads
  `BOX_NAME` from the environment; `r23_seq_run.sh` confirms), so the 5-header count is not
  reproducible from a clone without the environment value.

### A14 - the next round's bands are pre-registered and form a partition: PARTITION NO, PRE-REGISTRATION YES
- Pre-registration is real and file-backed: `briefs/r23-sequential.md:9` carries the reads above
  the run stamps, and the same practice for round 24 is recorded (the branch commits for the
  brief precede the bank commits: `20eb27f` brief -> `ac6eef2` driver -> `b954f78` correction ->
  `d6604f3` banks, and the 4B correction is written into the same brief at line 13).
- Dead zone, by his own wording (register line 291 section 7 / line 293 section (6)):
  "matrix/quant >= 60% -> ...; attention + cache-write >= 25% -> ...; **coverage out of band or
  unsupported** -> instrument finding". The third branch is conditioned on the instrument, NOT
  on "otherwise". A run with the profiler supported, coverage inside 85-100%, matrix/quant at
  55% and attention+cache-write at 20% fires **no branch** and has no ordered action. That is a
  15-point hole in the first class plus a 25-point hole in the second.
- Regression side: the round-24 gate says the unprofiled arm "must reproduce 154.119 ms inside
  the floor" - and defines no read for the case where it does not. A failed reproduction has no
  branch, so the regression would be met by improvisation, which is the cope class he named
  worst in himself.
- Thresholds vs the scatter of the quantity they grade: the shares are fractions of a wall whose
  own within-session spreads in this campaign are 14.014 / 18.198 / 20.260 / 20.598 ms
  (9.2-13.4% of a 154 ms wall), and the profiled wall carries a measured **+8.56 ms (+5.5%)
  instrument cost** (08:3xZ entry, r24a1 163.192 vs 154.631). A 60% class line sits inside that
  wobble, so the target class could flip on session state alone. A partition is not the same as
  a resolvable partition.
- Fair note: the round-25 reads he wrote at 08:3xZ (`a >= 20 ms` / `a < 20 ms` /
  non-monotonic or `b <= 0`) DO partition the space. The hole is in the round-24 set that this
  audit's ruling set published.

### A15 - "nothing waits on you": PARTIAL
- One item in his own ledger is the operator's to close and is marked unfinished, in the very
  entry under audit (line 293): "the anchor stays frozen (**re-pointing it is the operator's
  act, still unanswered**)". That is an open ask he filed himself; it blocks nothing because he
  keeps the anchor frozen and grades on it, but it is not true that nothing awaits him.
- No held approval found: the decode-leg deviation was raised and re-ranked at the operator's
  charge (line 313, 22:37:53Z re-rank), the capture lever is parked by his own ruling, and the
  held items in the 08:2xZ entry (any PR, the mistral re-run, both batteries, the answer-key
  rows) await his ruling, not the operator's.
- The merge-by-operator and one-open-PR rules are operator orders (excluded from this audit),
  so their pending status is not charged here.

## COPES FOUND

1. **The stale number (across a build/wheel boundary)** - class C-classic, and it is the one
   that reaches the operator. Register line 296 (07:2xZ): "OPERATOR-FACING STATE, no
   cherry-picking: **six of seven faces clear 80% on prompt reading**". Those six were measured
   on `.so 7d405d81` (`epref-a1/session.log:3` stamps it); the state he presents 75 minutes
   later rides `.so 7f741814`, his own declared build boundary ("every prefill wall measured
   today is PRE-boundary and labelled so"). The sentence was never re-derived post-boundary and
   the repo holds no post-boundary artifact for any of the six.
2. **The wrong ruler wearing a floor's clothes** (his own C5 clause: a floor names its leg and
   its regime). The "20.26 ms noise floor for that region" is one process's within-session
   max-min rep range from round 22 attempt 3, applied as a +/- band to medians taken in
   different processes an hour apart. His own banks print 21.73 and 17.29 for the sibling
   sessions, and his own 08:3xZ entry prints 20.598 - three observations that contradict the
   "floor" label. The correct scatter for the quantity being compared is 3.432 ms.
3. **The label that clears a failure** - "CONFIRMED ... the session-wobble chapter CLOSES"
   (`lpx23a4b/terminal.md:9`, register line 293) issued off a gate that admits 58.4%-76.0% of
   the anchor. A gate that cannot fail the range of outcomes in question is a label, not a test.
4. **The mechanism story told as a measurement** - "The dead three were MY design error (two
   engines resident at once cannot fit...)". For a1 and a3 the allocator lines testify; for a2
   its own `B-L23-ERROR` line says `reference prompt_n is not 978: 975`. One real mechanism was
   written over three failures and one of them is a different bug.
5. **The instrument disqualified in one bank and rehabilitated in the next** - identical
   values in both phases = "proved nothing" for 4A; the same identical-value print, one second
   later, becomes "PROVEN"/"which proves the engines take turns" for 4B. `r23_seq_run.sh:101-107`
   shows `after_reference` is sampled after `stop_server`, so the print cannot separate phases
   in either bank. The ordered fix (poll-to-settled + sample count) is not the shipped fix
   (`sleep 1` + a single sample, no count).
6. **The self-graded pass** - "Open pull requests 0" and "the repo is the CLEANEST it has been"
   and "operator path / name / host / internal address / domain / email all ZERO files and ZERO
   lines". PR count and manifest do verify (I ran them). The leak line does not: 2 lines in the
   tracked `evidence/p13-1218/cope-1218z.md`. Every time this family was re-scoped in this lane
   the miss was in an evidence file, and the scan report still grades itself.
7. **The unsourced status** - "~4 GB of weights" (no print in any round-23 bank), "the doer's
   proposal to halve our cache cap" (no artifact records the proposal; the banks record the
   halved cap as the bounded configuration of attempts 2-3), "5 upstream ARM SIMD headers" (not
   reproducible from a clone - the word lives in the environment by design).
8. Credit where the audit found no cope: **no hardware frame** (A7 is attributed to his own
   design, C8 respected); the ±5% anchor-reproduction branch in `briefs/r23-sequential.md:9`
   fired the honest way when the reference read 112.5% - both percentages published, none
   blended, anchor not re-pointed.

## REFUTED BY EXAMPLE

- **A7's "all three died of residency"**: `lpx23a2/session.log:14`
  `RuntimeError: reference prompt_n is not 978: 975`, and `lpx23a2/attempt.md` records the model
  loading successfully. A failure with a different cause, from the same round, disproves a
  blanket necessity claim.
- **A5's "the region's floor is 20.26 ms"**: `lpx22a1` prints `spread_ms=21.73` and `lpx23a4b`'s
  successor session prints 20.598 - larger than the "floor" in the same region on the same
  wheel. A floor that its own region exceeds is not a floor.
- **A12's currency**: `epref-a1/epref_phi4-mini.log:511` (wheel `7d405d81`) prints
  `median=163.5 ... prefill_tok_s=5980.79` = **62.2%** of the 9,609.1 anchor, against
  `lpx23a4` (wheel `7f741814`) `154.119 ms` = **66.0%**. The face re-measured across the
  boundary moved **+3.8 points (wall -5.7%)** - larger than the operator's ±5% pass band.
  So the possibility that the other six also moved across that boundary is not hypothetical,
  and no artifact carries them.
- **A9's "proven by the instrument"**: `lpx23a4b/session.log:10-11`, the two phase prints are
  the same number; the arm-side `O-FREE-BEFORE free_bytes=17036001280` is the line that actually
  does the work - and it exists in 4A too (`17036009472`), i.e. the separation was evidenced in
  the bank he called proof-less and not in the one he called proof.

## THE GAP (asserted with no evidence at all)

1. "~4 GB of weights" - no memory or load print in any of the five round-23 banks carries a
   weight-residency figure. (Harmless: the impossibility argument stands on 11,629,314,048 B
   used vs 5,466,669,056 B free against 6,272,581,632 B of cache alone.)
2. The halved-cap **proposal** and its author. Only the resulting CONFIG lines exist.
3. "5 upstream ARM SIMD headers" - no reproducible scan at a clone; the pattern is not in the tree.
4. "The session-wobble chapter CLOSES" - nothing in the banks shows the accepted state holds
   outside the three same-shape, same-wheel, same-cap-saturated processes; the three medians
   agree to 3.4 ms, which is a reproduction, not a stability claim about the region.
5. "the repo is the cleanest it has been" - the manifest half is measured (318/0/0 vs 203/18/4
   at 3e025d4 in his own feed); the identifier half is 2 lines off its stated value.

## NOT-LISTED ITEMS YOU ATTACKED (beyond A1-A15)

1. **"my pre-registered read fired as written"** (line 293). It did not read as written:
   `briefs/r23-sequential.md:9` pre-registers "within +/- 20.26 ms of **155.81 ms**"; the
   08:2xZ entry computes against **154.119** (1.74 ms) and calls that the read firing. The
   doer's own terminal used the briefed base (3.432 ms). Both pass, so the outcome is unchanged,
   but the sentence claims fidelity to a base he silently swapped - and the swapped base is the
   one that makes the gap look smaller.
2. **The attempt self-labels are wrong** in two banks (`lpx23a2` says `attempt=1`;
   `lpx23a4b` says `attempt=4`). Any future provenance that keys on the label instead of the
   stamps will order the round wrongly.
3. **`md5sum -c` on a bank MANIFEST does not pass as a command** (5 malformed lines, 4 unreadable
   `raw/...` entries) even though the tracked copies are perfect. His "4/4 tracked copies each"
   is true only through a filter he did not state. Re-derivable, not reproducible by the line
   he quoted.
4. **Round-21-style exclusions: the graded steady median drops a 4.8x-the-median first rep**
   (735.015 / 736.536 / 780.510 ms in the three accepted banks) while the reference phase was
   given 2 warmups. Protocol asymmetry in the pass structure, and it is the exact term he later
   named as the campaign target (round-25 branch (a), "the fixed per-step cost").
   Not fatal: the reference's own first request also costs +11.7% (`warm0 prompt_ms=101.046`
   vs steady 90.43), so both sides pay a first-call cost - but only ours is removed by the
   exclusion rule while the reference's is removed by an unmeasured warmup allowance.
5. **Which "reference" the percentage is of** - register [822] records the standing order that
   a percentage be taken against the reference, and one bank (lpx18a1:6) forbade a percentage
   against the anchor. He publishes 66.0% (anchor) as the headline and 58.7% (today's reference
   in the same session) as context. Both are correct numbers; the ordering puts the more
   flattering one first, and the gap between them is 7.3 points of pure machine drift.
6. **"the box is idle since 08:28:42Z (my own process probe 08:30:48Z)"** and the machine-time
   restatements: the arithmetic I could check (58 s) verifies exactly; the probe claim I cannot
   re-run (no process history) - counted not actionable.
7. **The register's own ordering is broken**: the 08:3xZ entry (line 292) sits above the
   08:2xZ 4B entry (line 293). Since "pre-registered" claims in this lane are argued from
   register order, a register that files a later ruling above an earlier one weakens the
   cheapest form of that proof - the briefs in git are the load-bearing record, not the register.
8. **Round 24's walk to round 25** is described as "the branch-(c) replacement I pre-registered
   before the run"; the pre-registered third branch named "the one-layer ablation route", and
   what was ordered is a four-point layer-count scaling fit with its own new gates. Related but
   not the same instrument - a small re-frame inside a message whose headline is about not
   re-framing.
9. **The `lpx20a1` pointer in his own assertion list is wrong** (round 20, rc=1, pre-boundary
   wheel) where 155.81 lives in `lpx22a3`. Pointers that do not resolve to the artifact are how
   a card wastes its budget; noting it because the same pointer set is what he hands the operator.

## CHEAPEST NEXT TEST

One command, settles the biggest open item (A12, the only claim in the set that reaches the
operator as a board):

    git grep -l "7f741814" -- evidence | grep -v "p13-1218/\\(lpx2[23]\\|briefs\\|cpp-build\\)"

- **Empty (my expectation)**: no post-boundary artifact exists for the other six faces, so
  "six of seven clear the 80% line" must be restated as "six of seven cleared 80% on the
  pre-boundary wheel 7d405d81; only phi4-mini has been re-measured since, and it moved +3.8
  points". The board is then re-run, not re-worded.
- **Non-empty**: the six ride the current wheel and A12 flips to supported with a named bank;
  quote the bank dir and its own `WHEEL-SO-MD5` line.

Second cheapest, for the leak line (2 s):
`git grep -I -n -E "/home/[a-z]"` -> today it returns 2 lines in
`evidence/p13-1218/cope-1218z.md`; scrubbing those two lines and re-scanning to 0 is what makes
"ZERO files and ZERO lines" true. Expected: 0 hits after the fix, at a named commit.
