# cope-check 12-19b - the gatekeeper's 03:27Z-04:43Z rulings, round two

VERDICT: BROKEN (provisional - finalised at the foot of this card, same line)

Audited SHA: 3e025d4d318772968e9cb5e8e5fb70ce77206e51 = origin/gdn-fused tip at my fetch
(2026-12-19). The order named 3e025d4 as the tip when the gatekeeper finished; the
local `gdn-fused` ref in the data plane was stale at 84ad05a, so I fetched and audited
the named SHA. Nothing on the branch moved past it during the audit.

Method: read-only worktree at 3e025d4 (`git worktree add --detach`), raw logs read
directly, the repo's own pre-commit and the pinned formatters' `--check` modes run in
that worktree (CPU only), and the GitHub REST API for the CI check lines. No GPU probe,
no build, no commit to gdn-fused. Item labels B1-B11 are the order's, not mine.

---

## B1 - the corrected FLOPs sentence and the r14a8 row

Sources I read: evidence/p13-1218/r15a1/session.log:9 (arm A `per_call=102.6246 ms`,
median 101523.47 us) and :16 (arm B 3.9370 ms); evidence/p13-1218/r15_probe.py (arm A
builds `hid_prefill = (978, 3072)` f32 and the real `(200064, 3072)` f32 table - so arm A
and the r14a8 row are the same op); evidence/p13-1218/r14a8/session.log:49 (in-session
REF wall 208.8275), :51 (instrumented wall 216.9829), :53 (instrument cost 8.1554 ms),
:54 (calls=519, launch_equiv=583), :56 (op_sum 216.31), :58 (LMHEAD_M 90.5547), :116
(run2 LMHEAD_M 90.6945); the model shapes from evidence/p13-1218/lpx18a1/
lpx18a_phi4-mini.log (`[gemm-decide]` lines: M=5120/3072/16384/3072, K=3072, N=978).

Recomputed arithmetic (my own python):
- 2 x 978 x 200064 x 3072 = 1,202,150,965,248 FLOP = 1202.15 GFLOP. CONFIRMED.
- 1202.15 GFLOP / 90.5547 ms = 13.2754 TFLOP/s. CONFIRMED (13.28).
- 1202.15 GFLOP / 102.6246 ms = 11.7141 TFLOP/s. CONFIRMED (11.71).
- Step denominator: 2 x 3.8e9 params x 978 tokens = 7.4328 TFLOP, so the share is
  16.17%. CONFIRMED as a 2*P*T figure. Two other denominators, same shapes: own-shape
  (body 6.3007 TFLOP + projection 1.2022) = 7.5029 TFLOP -> 16.02%; plus the attention
  matmuls (+0.376 TFLOP) = 7.879 TFLOP -> 15.26%. The published 16.17% is the only one
  of those three that excludes attention FLOPs; the denominator is not named in the
  sentence.
- THE RATIO IS INVERTED: 13.2754 / 11.7141 = 1.1333. The in-model rate is 113% of the
  standalone rate, not 88%. The 88% figure is the DURATION ratio (90.5547/102.6246 =
  0.8824). Stating it as "88% of the 11.71 TFLOP/s" is contradicted by the two numbers
  three lines earlier in the same sentence. Direction matters: the instrument reads the
  op 13% FASTER in-model than standalone, which cuts against inflation, not for it.

Attack on the inference - is rate-consistency the entitlement to take the row as the
call's own GPU work? No, and it is not needed:
- Rate-consistency has almost no discriminating power. Any row between 90 and 103 ms
  passes it. It rules out a 10x blunder, nothing subtler.
- The non-uniform floor is quantitatively irrelevant at this row size. The instrument's
  own numbers put the whole serialization cost at 8.1554 ms over 519 calls = 15.7 us per
  call (run2: 18.92 us). Even the worst floor the record contains (27.6541 us/call,
  r11a3/session.log:48) moves a 1-row call by 0.0277 ms, 0.03% of the 90.5547 ms row.
  The floor debate - which does kill the KVSET row (B7) - cannot touch this one.
- A stronger validation the gatekeeper did not cite exists in the same bank: the same
  instrument, the same op label, at the 1-row shape reads 3.9112 ms
  (r11a3/session.log:51) against the independent standalone 3.9370 ms
  (r15a1/session.log:16) - 0.66% apart. The instrument reproduces that op's cost to
  under 1% at the shape where an independent arm exists.
- Run-to-run repeatability: 90.5547 vs 90.6945 ms across the two r14a8 runs (0.15%).
- What is genuinely weak is the partition, not the row. The r14 tool requires the
  coverage line inside 85-100% before publishing (evidence/p13-1218/r14_probe.py,
  docstring lines 7-8), and no tracked script computes it for r14a8 (no r14_analyze.py;
  no tracked file under evidence/p13-1218 names r14a8's coverage). My computation with
  the tool family's own no-launch label tuple (evidence/p13-1218/lpxprint.py:158-167)
  gives launch-class 1135 - 454 = 681, so coverage = 583/681 = 85.6%, 0.6 points above
  the publish floor. Re-classify one label and it moves the other way: treat `Split` as
  a launch and coverage = 583/745 = 78.3% (out of band); treat `SliceUpdate Prod` as a
  view and it is 94.5%. The op-sum matching the instrumented wall (216.31 vs 216.98,
  0.3%) constrains the sum, not the rows.

FINDING B1: the arithmetic holds except the percentage that carries the argument, which
is inverted (113%, not 88%). The conclusion (the 90.5547 ms row is that call's own GPU
work) survives, but not by the route given: it survives on the same-instrument
decode-shape cross-check (3.9112 vs 3.9370 ms), the 0.15% run-to-run repeatability, and
the paired 18A ablation (B2) - and it survives while the partition it sits in stays
unvalidated (coverage never computed in the tracked record; the value I get straddles
the publish gate under a one-label classification change).

---

## B2 - round 18 (lpx18a1): the pair, and the two rulings on it

Sources I read: evidence/p13-1218/lpx18a1/session.log:14-41 (the 20 rep lines and the 10
pair lines - the raw, not the narrative); evidence/p13-1218/lpx18a1/MANIFEST.md;
evidence/p13-1218/lpx18a.py (the timed region and the sha construction);
evidence/p13-1218/lpx18a1/lpx18a_phi4-mini.log:2607-2608 (the wheel's exit counters);
harness/f32_logits.py:116-144 (the flag branch); mlx/transforms.cpp:80-132;
mlx/backend/rocm/matmul.cpp:1067-1088; mlx/compile.cpp:25-46 and :78-80;
mlx_lm/generate.py:425 and mlx_lm/models/phi3.py:203-210 (read in the reference clone
/srv/fleetwork/refs/mlx-lm at 4cfc647 - my version match to the box's mlx-lm 0.32.2 is
UNVERIFIED here, so those two are cited as corroborating, not decisive).

Numbers, re-derived from the tracked rep lines (pairs 1-9, the printed 0.1 ms values):
- deltas: -87.4, -87.2, -87.6, -88.7, -88.0, -85.8, -88.8, -88.1, -87.8
- mean -87.7111 ms CONFIRMED (-87.71); median -87.8 CONFIRMED
- sd: 0.8964 (sample) / 0.8452 (population) from the tracked printed values. The
  published 0.906 does NOT reproduce from the tracked copy; it is within 1.1% and is
  consistent with the probe's unrounded floats (the probe computes the deltas before the
  0.1 ms print), which live on the box, not in the bank. Immaterial, but it means one
  published statistic was computed off data that is not in the repo.
- sem 0.2988 CONFIRMED (0.302 to the same precision).
- REF mean 204.667 ms CONFIRMED (204.7); FIX mean 116.956 CONFIRMED as 117.0 (the
  round-18 commit prints 116.8, the changelog prints ~116.8 - one of the two is wrong).
- all 20 reps printed the same hash CONFIRMED - but that hash is
  `sha256(str(argmax(logits[:, -1, :]))`[:16] (lpx18a.py), the first-token id, ONE
  integer per rep. "One content hash" overstates it: the gate proves the greedy token
  matched, nothing about the logits content. The FIX path's own acceptance claim
  ("the last-position logits are bit-identical to the full projection",
  harness/f32_logits.py:28-30) is not tested by anything in the round-18 bank.

Half one - is the region objection real? NO. It is unproven in the direction claimed and
contradicted by the sources named:
- harness/f32_logits.py:129-131: with the flag on the wrapper slices the hidden state to
  the last row BEFORE the matmul, so the GEMM input is (1,1,3072); with the flag off the
  same line's matmul runs over (1,978,3072). The difference is in the GEMM's input shape,
  not in which array someone asks for afterwards.
- mlx/transforms.cpp:80 (`eval_impl`) walks the tape with the DFS at :112-124 that
  evaluates each input before the node that consumes it: evaluating a `[:, -1, :]` slice
  forces the full Matmul first.
- mlx/backend/rocm/matmul.cpp:1083 `out.set_data(malloc_async(out.nbytes(), ...))` and
  :1085-1087 M/N/K taken from the input shapes: the projection allocates and computes its
  whole output. There is no demand-driven partial GEMM in the engine.
- mlx/compile.cpp:78-80 `is_fusable` = unary | binary | Select | Broadcast, with the
  unary whitelist at :25-46 holding elementwise maths only. Neither Matmul nor Slice is
  fusable, so no engine pass can fold the consumer's slice into the projection.
- Corroborating (version-unverified): mlx_lm/generate.py:425 `logits = logits[:, -1, :]`
  sits AFTER the full model call, and mlx_lm/models/phi3.py:205-208 returns the
  projection at every position with no last-row-only path or flag.
So no file:line supports "a last-row-only demand skips the projection work", and four do
not support the claim. I searched the installed-lib question the only way available here
(no build, no venv): the engine source in the repo tree is the same tree the wheel is
built from, so the four engine lines stand on their own.

Half two - was "not admissible for the graded quantity" the right call?
- What it decides: it is the only ground that keeps the battery's 3.3 ms as the graded
  number and the 62.3% -> 63.6% reading on the board (B3, B10). Accept r18 as admissible
  and the phi4 reading moves off the 63% figure by a wide margin (see B10).
- Against the gatekeeper's own standard, r18 is the STRONGEST phi4 pair in the bank: one
  process, one model load, first-in-pair alternating, and the flag value AND the returned
  shape printed on every rep line (session.log:14-40) - the control that lpxa1 lacks. Its
  paired deltas carry a scatter of 0.90 ms, against 7.0-27.8 ms rep spreads in every
  3-rep single-arm session on the same face (lpxa1 REF 158.7-165.7; lpxprinta1 FIX
  207.9-228.8 (session.log:71); lpx17a1 FIX 205.3-233.1 (session.log:25)). Excluding the
  design that meets the paired-with-one-state rule and keeping the one that does not is
  an inversion of the rule he cites.
- The real defect in r18 is not the region, it is that its FIX wall (117.0 ms) cannot be
  reconciled with the three other proven-flag FIX readings on that face (160.1, 208.6,
  216.7 ms) - and its REF wall (204.7) sits with those FIX readings, not with lpxa1's REF
  (163.4). The FIX class spans 117.0-233.1 ms, a 1.99x range. One of the two session
  families is wrong about something, and nothing in the bank separates them. A candidate
  that IS in the bank and is untested: the REF arm materialises 782.7 MB per rep
  (lpx17a1/session.log:13) on a card whose peak the same session puts at 14.5 GB
  (lpx18a_phi4-mini.log:2608 `active_cache_peak=14529000968`,
  `cache_reclaimed_bytes=17393872360`, `malloc_failures=0`), so an allocator-churn
  component inside the 87.7 ms is plausible - and it would be part of the product path
  too, so it does not rescue the 3.3 ms figure either.

FINDING B2: numbers HELD (the sd and the "content hash" wording are the exceptions). The
region objection is BROKEN - no source supports it and four contradict it. The
inadmissibility ruling is at best an outcome defended by a premise the source refutes,
and it functions to keep the smaller number alive. The honest label for the r18 pair is
"paired, wiring proven per rep, scatter 0.90 ms, NOT reconciled with three other
sessions' single-arm walls on the same face" - usable as an upper-bound signal, not
usable as the graded gain.
