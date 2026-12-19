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

---

## B3 - the "26x disagreement" and the lpxa1 side of it

Sources I read: evidence/p13-1218/lpxa1/session.log:1-4 (START + tool/so md5) and the
phi4 block lines 19-33 (START, LOAD, PROMPT, the two `B-LPX-ENV` control prints, the two
RESULT lines, the DELTA line); evidence/p13-1218/lpx_battery.py:66-76 (the prefill leg =
8 warmup `R.identity_run` + 3 measured `R.identity_run`), :104-121 (the ENV print
content and the delta print), :88-96 (the ARM ORDER); harness/run.py:252-257
(`identity_run` = a full `generate_step` generator run).

What lpxa1 prints per arm: `venv=... mlx=0.32.3.dev20261218+f9619866 mlx-lm=0.32.2`.
That is all. No flag value read at call time, no returned logits shape, no
`B-LPXDBG` line (the debug print did not exist until e368c6d, committed 03:30:05, after
lpxa1 ran at 01:21:44-01:22:50). So the per-arm flag state is not in the lpxa1 bank:
confirmed by reading the raw lines, not by the ruling.

The pair itself (lpxa1/session.log:24-25, 28-29, 32): REF med 163.4 (reps 158.7 / 165.7 /
163.4, spread 7.0 ms), FIX med 160.1 (163.1 / 160.1 / 153.0, spread 10.1 ms), published
delta 3.3 ms. My statistics on those six numbers: mean delta 3.87 ms, pooled se 3.64 ms,
t = 1.06 on 4 df - the pair is unresolved at n=3 even if the flag is granted. Worse, the
order is fixed: lpx_battery.py:88-96 runs PREFILL-REF, DECODE-REF, then sets the env and
runs PREFILL-FIX, DECODE-FIX - no alternation, no rotation. Any drift across that window
lands entirely in the delta, and the reps show a drift-shaped pattern: the REF arm's reps
go 158.7 -> 165.7 -> 163.4 while the FIX arm's go 163.1 -> 160.1 -> 153.0 (monotone
down). The first rep of the FIX arm (163.1) is slower than the first rep of the REF arm
(158.7).

Is the disagreement real? Not as "two valid measurements of the same thing". One side
(r18) is a paired alternating design with the flag value and the returned shape printed
on every rep. The other side (lpxa1) is a fixed-order 3-rep median whose delta is 1/3 of
its own arm scatter and whose flag state the same register calls unproven. A 26x gap
between those two instruments is not a paradox about the machine; it is the expected
result of comparing a proven pair with an unproven one.

What that does to "the graded gain is 3.3 ms": the sentence cannot stand as a graded
gain. The defensible version is: on phi4 the graded battery pair moved 3.3 ms, which is
inside that pair's own rep scatter, with no arm-order rotation and with the flag state
unproven; nothing in the bank establishes a graded gain for this change on that face.

FINDING B3: BROKEN as framed. The gatekeeper ruled the flag state unproven at 03:37Z and
then priced the pair at 03:49Z and 03:56Z; the arithmetic of his own instrument
(3.3 ms against a 7.0-10.1 ms scatter) forbids the reading either way. Calling both
"properly measured" puts the unproven pair on the same footing as the proven one.

---

## B4 - "the repo's full review gate is green at the tip for the first time"

Local half - I reproduced it and it holds: `pre-commit run --all-files` at 3e025d4 in a
detached worktree printed 5 hooks Passed (check yaml, clang-format, black, isort,
cmake-format), rc=0, and `git status --porcelain` was empty afterwards (zero files
modified). Hook-tool versions from the pinned revs in .pre-commit-config.yaml
(pre-commit-hooks v6.0.0, mirrors-clang-format v21.1.8, black-pre-commit-mirror 26.1.0,
isort 7.0.0, cmake-format v0.6.13): clang-format 21.1.8, black 26.1.0,
isort package 0.1.dev1 (the wheel metadata in the hook env reports that string; the pin
is rev 7.0.0). Scope of the run: 2378 tracked paths, of which 219 .py and 524 .h/.cpp.

CI half - it does not exist for these commits. API objects I read (GitHub REST,
account cloudyfromff7):
- GET /repos/marzukia/mlx-rocm/commits/{sha}/check-runs -> `total_count 0` for
  aaf0dbab148a10d9896e12466fe788257d8280ac, for 7ada89c1bcc87022fcca1d9d4b33c317497ff6de
  and for 3e025d4d318772968e9cb5e8e5fb70ce77206e51.
- GET /repos/marzukia/mlx-rocm/commits/{sha}/status -> `state: pending`,
  `total_count: 0`, no contexts, same three SHAs.
- GET /repos/marzukia/mlx-rocm/actions/runs?head_sha={sha} -> `total_count 0`, same three.
- The repository's newest workflow runs are dated 2026-12-18T06:42Z on an older head, and
  GET /pulls?state=open returned an empty list.
The reason is in the tracked file: .github/workflows/build_and_test.yml:3-9 triggers on
`workflow_dispatch`, `pull_request`, and `push` to `main` or `test/*`. A push to
gdn-fused matches none of them, and there is no open PR. So no check run can exist for
these SHAs until the branch is opened as a PR or pushed under a triggering ref.

"Full review gate" is also bigger than the five hooks: build_and_test.yml defines
check_lint (:20) plus build_and_test (:27), mac_build (:80), mac_test (:118),
build_documentation (:142), linux_sanitizer_build_and_test (:151), linux_fedora_build_cpp
(:184) and a "Check generated Python stubs with ty" step (:72). None of those ran -
correctly, builds were forbidden - but then the sentence describes a lint job only.

And the lane's own record gate is red at the tip, which the sentence's second half
("removes a whole class of late-round churn") contradicts: `md5sum -c` on
evidence/EVIDENCE-MANIFEST.md at 3e025d4 gives 203 OK, 18 md5 mismatches, 4 entries
whose file is absent. The same command at dd24d59 (before the black wave) gives 221 OK,
0 mismatches, the same 4 absent. So the two python waves broke 18 digest bindings that
the manifest's own header declares must verify ("a clean md5sum -c run against this file
prints nothing but OK"). All 18 are inside the waved file set. The 4 absent entries are
pre-existing.

FINDING B4: the local half HELD; the sentence as published is BROKEN. He established a
local reproduction of one CI job's hook set, not a green gate at the tip - the
repository reports zero check runs for all three commits, and the tip carries 18 broken
evidence digests. What he needed to read: the two API objects above (both zero), the
workflow trigger block, and one `md5sum -c` against the tracked evidence manifest.

---

## B5 - the three cleanup-wave proofs, re-derived with my own tools

black wave, aaf0dba, 82 files (my own tokenize/ast pass over the blob pairs):
- parsed-program equality 82/82 CONFIRMED.
- comment-token sequences identical 82/82 (so no comment text moved or changed class).
- pragma-class comments (`# noqa`, `# type:`, `# fmt:`, `# isort:`, `# doctest:`,
  `# pragma`, `# ruff:`) in the waved files at the tip: 0 - so the real AST blind spot
  (a lint/type suppression relocating to a different physical line) is empty here, by
  inspection, not by luck.
- import statements untouched (0 files with an order change), so the isort hazard is
  absent from this wave.
- string-concatenation layout: my AST comparison covers every constant, and it is equal,
  so no literal's value changed (stable black does not split string literals).
What parse-tree equality cannot see, and did change here: physical line positions and
file bytes. That matters twice in this repo - the 18 stale evidence digests (B4), and any
tool that keys on source lines. Verdict: content-free PROVEN for the program text; the
wave is NOT content-free for the record layer.

isort wave, 7ada89c, 69 files:
- import-binding sets identical 69/69 CONFIRMED (my own extraction: every bound name
  plus every (module, symbol) pair).
- AST equality FAILS 69/69 - as it must, the import order and statement merges live in
  the tree. So the proof he chose was the weaker one, correctly.
- import STATEMENT count changed in 63/69 files (merges/splits), order changed in 69/69.
- the two order hazards I can decide statically: (i) no import crossed an executable
  statement - the top-level non-import statement skeleton is identical 69/69; (ii) the
  `sys.path.insert` / `os.chdir` anchor that the probes need before importing
  `run` / `f32_logits` still precedes those imports in every waved file (0 breaks).
- pragma comments that isort relocates: 0 (same scan as above).
- the class that is NOT closed: import-vs-import order among modules with import-time
  side effects (registration, monkey-patching, circular imports). Nothing in the bank
  settles it and I could not run the venv here. One `python -c "import <module>"` pass
  over the 69 files (or one probe run per changed tool) closes it.
Verdict: PARTIALLY PROVEN. Binding set and code-position invariance are proven;
order-independence is unproven but cheap to close.

clang-format wave, 3e025d4, 6 files - my own lexer (raw strings with delimiters parsed
properly, backslash continuations joined before tokenizing so multi-line macro splicing
survives, directives kept apart from code, comments kept apart from both):
- code token streams identical 6/6 (507-8807 tokens per file).
- comment lists identical 6/6 (10-264 comments per file) - so `// clang-format off/on`,
  `NOLINT` and pragma-comment classes are preserved verbatim.
- raw-string bodies identical, 5 raw strings in python/src/rocm.cpp (this is where a
  naive stripper breaks: my first attempt's greedy raw-string match produced a false
  "tokens differ" on exactly that file).
- #include sets identical 6/6; include ORDER changed in 3/6 (allocator.cpp, device.cpp,
  primitives.cpp) - matches his own note that 3 differ only by include order.
- hazard census in the pre-wave sources: 0 line continuations, 0 clang-format guards,
  0 NOLINT, 0 multi-line `#define`, 1 `#pragma` (rocm.h), 6 raw-string sites. So the
  stripper-bug classes the order asked about are empty in these files, and my run agrees
  with his result anyway.
- what his proof format does NOT cover: include-order independence. A set-equality proof
  cannot say that moving `mlx/api.h` (device.cpp:2 -> :5-6 region) is compile-neutral.
  Only a compile can, and the wave deliberately did not rebuild ("the wheel md5 boundary
  stands: no rebuild, the .so stays 7d405d81"), so at the tip there is no build evidence
  for the three reordered files.
Verdict: body-identity PROVEN (my own lexer, stronger construction than a
whitespace strip); include-set identity PROVEN; content-free for the BUILD is UNPROVEN
for the 3 files whose include order moved.

Common hole in all three proofs: every proof is stated against the program text, and
none against the record layer the lane itself uses as a gate. The waves changed 18 files
whose digests are pinned in evidence/EVIDENCE-MANIFEST.md and the manifests were not
re-stamped - which is exactly the "late-round churn" class B4 claims was removed.

FINDING B5: python/black HELD (with the named blind spot empty by inspection); python/
isort PARTIALLY PROVEN; C++ body proof HELD but its build claim UNPROVEN; and the
content-free framing as a whole is WEAK because it excluded the one repo-level check
(md5sum -c on the evidence manifest) that actually fails.
