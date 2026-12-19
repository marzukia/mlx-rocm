VERDICT: BROKEN

Provenance correction 2026-12-19: producing fleet job 4115; card branch cope/1219b.

# cope-check 12-19b - the gatekeeper's 03:27Z-04:43Z rulings, round two

Basis, in one line each: three load-bearing assertions are contradicted by the source I
read - the "88% of 11.71 TFLOP/s" ratio (the recomputation gives 113%, B1), the round-18
region objection (no source supports a demand-skipping GEMM and four contradict it, B2),
and "the full review gate is green at the tip" (the repository records zero check runs
for all three cleanup commits and 18 tracked evidence digests fail at the tip, B4). Two
more are unsupported where they carry weight (B3's "both properly measured", B10's
single-session percentage). The rest hold with named corrections: the FLOPs arithmetic,
the round-18 statistics, the card-time and idle claims (exact), the KVSET record
condition, the black-wave proof, and the direction of the prefill attribution.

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
  the tool family's own no-launch label tuple (evidence/p13-1218/lpxprint.py:158-166)
  gives launch-class 1135 - 454 = 681, so coverage = 583/681 = 85.6%, 0.6 points above
  the publish floor. Re-classify one label and it moves the other way: treat `Split` as
  a launch and coverage = 583/745 = 78.3% (out of band); treat `SliceUpdate Prod` as a
  view and it is 94.5%; nothing in the round decides which classification is right. The
  op-sum matching the instrumented wall (216.31 vs 216.98,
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
- provenance of the two published statistics, checked at the source line: the probe's own
  SUMMARY prints mean -148.4 and median -87.8 over ALL 10 pairs (its median is the
  upper-middle element, index n//2). The published mean -87.71 is therefore a manual
  recomputation over pairs 1-9 (mine reproduces it exactly); the published median -87.80
  equals the probe's all-10 figure, and the true middle of pairs 1-9 is also -87.8 - the
  coincidence costs nothing, but the pair-0 exclusion (-694.6 ms, the cold start the
  MANIFEST names) is a human decision on top of the tool's output, not a tool output.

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
  (163.4). The FIX class spans 117.0 ms (median) to 233.1 ms (single rep, lpx17a1) -
  1.99x. One of the two session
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

---

## B6 - "+1.46% for the patched module as a whole" (llama31-8b, decode)

Sources I read: evidence/p13-1218/lpx17b1/session.log:11, 18, 25, 32, 39, 46, 53, 60, 67
(the nine RESULT lines, the raw rep walls); evidence/p13-1218/lpx17b.py docstring (the
arm definitions, the rotation, n=5) and evidence/p13-1218/lpx17b_run.sh (one process per
arm, three rotated rounds).

Re-derived from the 45 printed rep walls:
- A (unpatched) n=15 mean 18.3640, sd 0.4207, median 18.39, min 17.35, max 18.98
- B (patched, flag off) mean 18.5507, sd 0.1976, median 18.46
- C (patched, flag on) mean 18.6327, sd 0.2071, median 18.57
- C-A = +0.2687 ms; se(diff) 0.1211; t = 2.22 (df 28). His means and se and t CONFIRM.
- (18.6327 - 18.3640)/18.3640 = +1.463%. CONFIRMED as the unpaired mean ratio.
- what he did not publish: the 95% CI on that relative gap is +0.09% to +2.84%. The
  sentence carries a point estimate with a bar that almost touches zero.

The three caveats in the order, checked one by one:
1. "the round means rose 18.400 -> 18.620, a drift larger than the arm gap". The round
   means CONFIRM (18.400 / 18.527 / 18.620) but the comparison is wrong: 0.220 ms of
   drift against a 0.269 ms arm gap - the drift is 82% of the gap, not larger than it.
2. "the rotation gives each arm each position once in only three rounds". True, and it
   is the answer to caveat 1, not an additional problem: with each arm appearing exactly
   once per round and once per slot, subtracting a round mean (or a slot mean) shifts all
   three arms by the same constant, so the arm gaps are invariant. My recomputation after
   the round adjustment returns the identical arm means (18.3640 / 18.5507 / 18.6327) and
   the identical +1.463%. An additive session drift therefore CANNOT produce this gap.
   What the design cannot see is the interaction, and it cannot buy the df for it: the 9
   arm-by-round cells carry 8 df, the round (2) + slot (2) + arm (2) terms take 6, and the
   2 that remain are exactly the interaction space. The arm contrast and the round-by-arm
   drift are estimated out of the same two df.
3. The interaction shows up descriptively: the C-A gap per round is +0.462, +0.248,
   +0.096 ms - monotone toward zero as the session warms - and the B-A gap does the same
   (+0.510, +0.080, -0.030; in round 3 the A/B order inverts). A gap that loses 79% of
   itself across three rounds does not support a standing percentage. It is NOT
   statistically proven either: against the within-cell error the interaction gives
   F = 0.92 (2 and 36 df, F.05 = 3.26).
   My own blocked (Youden-square) analysis of the same 45 numbers, which is the model the
   design actually implies: within-cell sd 0.2804 ms (36 df); treatment F = 3.62; round
   F = 2.33; slot F = 1.80; the C-A contrast +0.2687 ms with se 0.1322 (t = 2.03), 95% CI
   [+0.0003, +0.5370] ms = [0.00%, +2.92%] relative. So on its own correct model the gap
   sits on the edge of its own error, with the lower bound at zero.
4. "the comparison crosses two installs" is contradicted by the bank: every arm prints the
   same venv, the same mlx 0.32.3.dev20261218+f9619866 and the same
   so_md5 7d405d81a21a00659cf1dc50689459d8 (session.log:5, 12, 19, 26, ...). One install.
   What differs is the wrapper module file (A loads module_md5 0464d7bb..., B/C load
   7d57c584...) - that is the manipulation, not an install difference.
5. Outlier sensitivity, not stated: A's sd (0.42) is twice B's and C's, and the whole gap
   is carried by two low A reps in round 1 (17.35, 17.58 - lpx17b_A_r1.log). Drop those
   two and A reads 18.5023, the gap becomes +0.130 ms = +0.70%. Medians give +0.98%.
   So the same 45 numbers support "+0.70%", "+0.98%" or "+1.46%" depending on one
   defensible choice, and the choice is not disclosed. (The +0.09% to +2.84% CI printed
   above is the unpaired model he implicitly used; the design's own blocked model gives
   0.00% to +2.92%.)
6. One face is not a lane-wide cost, and the bank says so: the same change's decode leg in
   lpxa1 moved -3.8% (nemotron), -2.4% (qwen35), -1.9% (llama31), +0.4% (phi4), 0.0%
   (gemma), +2.3% (llama32) - 3 faces negative, 2 positive, and the llama31 figure there
   (-1.9%) is the opposite sign to this session's (+1.46%) on the same face and the same
   wheel md5.

FINDING B6: the number is arithmetically right and its warrant is not. As a lane-wide
cost sentence it is BROKEN; as a single-face statement it should read as unresolved
against zero: "on llama31-8b decode the flag-on arm reads 0.7-1.5% slower depending on
how the two low A reps in round 1 are treated; on the design's own blocked model the
95% CI is 0.00% to +2.92% and the gap shrinks monotonically across the three rounds
(0.462 -> 0.248 -> 0.096 ms); the llama31 decode leg of the lpxa1 session reads the other
way (-1.9%)". Two of his three caveats (drift-magnitude, two-installs) are wrong, and the
one that bites (the round-by-arm interaction) is not stated - though with 2 df that
interaction is also unprovable from this run. Denominator for any percentage here: the same
arm's own mean decode wall, 18.364 ms per step, llama31-8b, med5/n=5 x 3 rounds.

---

## B7 - the signed -1.7030 KVSET row: is it actually in the tracked tree?

Sources I read: `git show 8ee236e` (two files touched, one line each:
evidence/p13-1218/r11a3/MANIFEST.md and GATE-CHANGELOG.md); the file at the tip
(evidence/p13-1218/r11a3/MANIFEST.md:4); the raw it cites
(evidence/p13-1218/r11a3/session.log:58 `B-TABLE KVSET n_per_step=64.0 serialized=0.0669
ms floor_corrected=0.0000`, and :48 the floor derivation `per_op_floor=27.65 us`,
27.7845-13.4910 ms over 516.9 calls, "the assumption: the uniform per-call sync floor");
the later measurement of that same class
(evidence/p13-1218/r12a7/session.log:207 `cls=KVSET calls=1920 per_step=64.0
per_call_median=1.08 us (call 0.94 + sync 0.14)`).

Verification:
- the signed value IS in the tracked tree at the tip, in the file the commit touched.
  Record condition MET.
- the arithmetic reproduces: 27.6541 us x 64 = 1.76986 ms; 0.0669 - 1.76986 = -1.70296,
  published -1.7030. CONFIRMED.
- the subtraction is real but its ruler is the one the same branch later measured off:
  the dedicated per-class arm puts that class at 1.08 us per call, so against the live
  per-call cost the row is 0.0669 - (1.08 us x 64 = 0.0691 ms) = -0.0022 ms, and against
  the 1.31 us upper value seen in that family it is about -0.017 ms. The published line
  carries no pointer to that supersession, so the tracked record now holds a signed row
  two orders of magnitude away from the class's measured cost, printed with no caveat on
  the line that carries it.

FINDING B7: HELD as a record condition (the value is in the tree, arithmetic exact),
WEAK as a published figure: the line publishes the value computed off the superseded
27.6541 us uniform floor while the same bank contains the 1.08 us/call measurement that
voids that floor for this class. The cheapest fix is a second labelled line in the same
manifest, not a re-run.

---

## B8 - the pre-registered demand test (four arms, one process, n=5, 20/7 ms)

Source problem first: nothing in the tracked tree contains this pre-registration. I
grepped every tracked .md in the repo for it (no hit) and the p13-1218 dirs carry no new
tool for it. Every earlier round printed its pre-registered reads inside the tool itself
before the run (lpx18a.py, lpx17b.py, lpxprint.py, r15_probe.py all do). So I can only
audit the design from the order's restatement, and the read as it stands is
retrospective-ready: it is not in the record.

1. Is the 7 ms threshold derived from the right spread? No, and it is the wrong shape of
   spread either way. The 3-rep set behind it on that face is lpx17a1/session.log:25
   (205.3 / 208.6 / 233.1 - a 27.8 ms span INSIDE one session), and lpxprinta1's phi4 FIX
   set spans 20.9 ms (session.log:71: 207.9/228.8/216.7). Against a 20.9-27.8 ms in-session
   scatter, a "pays it" band at 7 ms and a "dodges it" band at 20 ms put the whole live
   evidence (the 1.4-9.4 ms battery moves, the 9.9 ms llama31 move that went the wrong
   way) inside the dead band, so the design's modal answer is pre-baked as "incomplete
   model". Against the instrument that actually resolves this face - the r18 alternating
   pair, scatter 0.90 ms, sem 0.30 - 7 ms is 7.8 sd, which is fine but is a different
   instrument than the battery-shaped arms the test uses. Rule he should have applied,
   and did apply to others: a threshold is priced from the paired scatter of the design
   that will run, not from a cross-session wall range.
2. Does the design separate the hypotheses, given the engine might fuse the slice anyway?
   The fusion worry is closed by source and needs no card: mlx/compile.cpp:78-80 fuses
   only unary/binary/Select/Broadcast (the unary whitelist at :25-46 is elementwise
   maths), so neither Matmul nor Slice can enter a fused kernel; Matmul::eval_gpu
   (mlx/backend/rocm/matmul.cpp:1067-1088) allocates and computes its whole output with
   M/N/K from the input shapes; and mlx/transforms.cpp:80-132 evaluates a node's inputs
   before the node. A last-row demand therefore cannot dodge the projection. So if the
   four arms show a separation, it is not an engine-fusion artefact.
   But a ≥20 ms separation will still not prove "the product path dodges the work",
   because the arms as described move TWO things at once: the GEMM size and the 782.65 MB
   buffer (lpx17a1/session.log:13 prints 782,650,368 B for the full array vs 800,256 B
   for the last row). The demand hypothesis and the allocation-churn hypothesis predict
   the same wall move. To separate them, one arm must hold the full 978-row matmul and
   vary only the demand (eval `logits[:, -1, :]` instead of `logits`), and one arm must
   hold the demand and vary the GEMM. Name those two arms in the spec before the run or
   the test cannot answer the question it is for.
3. Does the "off + full array" arm walk into the failure that killed that face's REF arm
   twice? The two deaths are lpxprinta1 (session.log: `LPXPRINT-ARM phi4-mini REF rc=1`)
   and lpx17a1 (`L17A-ARM REF rc=1`, HBM full at the warmup). The bank also holds the
   exculpatory control: r18 ran 10 full-array REF reps plus 10 FIX reps in ONE process,
   all 20 reps landed, and the wheel's exit counters read `malloc_failures=0`
   (lpx18a_phi4-mini.log:2608, `active_cache_peak=14529000968`). lpx18a1/MANIFEST.md
   attributes the 17A/16A crashes to the identity_run warmup prefix with cache states
   accumulating, not to the full-array demand. Escape, evidenced: run the demand arms in
   the pure model-call shape (the r18 shape: model loaded once, `del logits` per rep, no
   8-warmup identity_run prefix), alternating REF/FIX pairs rather than sequential arms -
   which also answers the standing rule that arms sharing a process are not independent
   (the alternation is the mitigation r18 used). If it dies anyway, the fallback is the
   4-arms-one-process-per-arm shape at the cost of losing the paired scatter: then the
   thresholds in item 1 must be re-priced from the single-arm scatter (>= 30 ms), not 20.
4. Also name, in the spec, the units of "separation": medians of which pair of arms, over
   how many reps, with which in-session scatter printed per arm. n=5 medians of a
   battery-shaped region on this face have shown 20.9-27.8 ms spans.

FINDING B8: WEAK. The design is not in the record; the 7 ms band is priced off a spread
that is 3-4x larger than the bands it is meant to discriminate; the fusion worry is
answered by source but the allocation confound is not (no arm isolates demand from the
782 MB buffer); and the OOM risk is avoidable in a way the bank already demonstrates.
Estimated card cost if run in the r18 shape: 4 arms x n=5 ~ under 1 minute (the nearest
measured analogues: lpxprinta1 4 arms in 28 s, lpx18a1 1 process in 8 s).

---

## B9 - machine-time and idle claims

Sources: the runner's own START/DONE stamps in each session.log, and the commit clock.

| round | session | START -> DONE (UTC) | span | arm processes |
|---|---|---|---|---|
| 16 | lpxprinta1 | 03:31:20 -> 03:31:48 | 28 s | 4 (one rc=1) |
| 17a | lpx17a1 | 03:39:02 -> 03:39:13 | 11 s | 2 (one rc=1) |
| 17b | lpx17b1 | 03:39:27 -> 03:40:30 | 63 s | 9 |
| 18 | lpx18a1 | 03:51:19 -> 03:51:27 | 8 s | 1 (10 pairs / 20 reps) |
| | total | | 110 s | 16 |

- "16 runs, about 1 minute 50 seconds": CONFIRMED exactly (4+2+9+1 = 16; 28+11+63+8 =
  110 s). Definition matters and it is the honest one: these are the runner windows
  including python start, model load and the wheel's exit counters, and they include the
  time burned by the two arms that died. GPU-busy time inside those windows is not
  measurable from the bank; neither is another lane's overlap on the same card (the
  runners take `flock` on gpu.lock.1, lpx17b_run.sh, so a lock-respecting neighbour is
  excluded from my figure by construction and a non-respecting one is invisible from this
  branch).
- "no card time" for the cleanup waves: CONFIRMED. The six file commits land at 04:29:19,
  04:32:51, 04:33:01, 04:36:19, 04:39:50 and 04:40:39, and no session in evidence/p13-1218
  starts after 03:51:27 (the full timeline: the four sessions above are the only ones in
  the 03:26-04:43 window; the previous ones are lpxa1 01:21:44-01:22:50, r15a1
  01:13:42-01:13:51, xfacea1 01:04:49-01:05:16).
- any probe during the pause: NONE. A scan of every tracked log under evidence/p13-1218
  for a `ts=` stamp in the 04:25-04:49 band returns zero lines.
FINDING B9: HELD, both claims reproduce from the artifacts.

---

## B10 - phi4-mini at 62.3% -> 63.6% of the frozen anchor

Denominator named: harness/pins/llama-anchors-9070xt-1209.json:23-33, the Phi-4-mini row,
`prefill_tok_s 9609.1` at `prompt_n 978` (frozen anchor, provenance excluded from this
audit by standing order).

Arithmetic of the published pair (evidence/p13-1218/lpxa1/session.log:24, 28, 32):
- REF med 163.4 ms -> 978/0.1634 = 5985.3 tok/s = 62.29% of 9609.1. CONFIRMED (62.3%).
- FIX med 160.1 ms -> 978/0.1601 = 6108.7 tok/s = 63.57%. CONFIRMED (63.6%).
- 978 tokens on both sides, the anchor's own prompt_n - the units line up.

Can a single-session percentage be quoted against a frozen anchor here? No:
- The same unpatched configuration on this face reads 163.4 ms in lpxa1 (01:21:55) and
  204.667 ms in lpx18a1 (03:51:23-27). That is 62.3% versus 49.7% of the same anchor -
  12.6 percentage points of movement with nothing changed except the session. The
  operator's band is +/- 5%; this face's session-to-session wobble on the REF side alone
  is 2.5x the band.
- The gatekeeper's own 35% spread understates the instability, because it compares FIX
  readings (160.1 / 208.6 / 216.7) and leaves out the fourth proven FIX reading on the
  same face, r18's 117.0 ms. The four FIX values span 117.0-233.1 ms (a 1.99x range, and
  lpx17a1's own worst rep is 233.1 in session.log:25).
- The reading is also definition-dependent, and the definition is settled in the record:
  GATE-CHANGELOG.md:11 (the cloudy P0 order, 12-18) states the honest prefill wall = the
  measured wall minus the 1-token step, and restates the 7-face board on that basis
  (phi4 59.3% -> 64.3%). The 62.3% -> 63.6% pair is the RAW wall. Applying the settled
  recipe myself with the in-session decode medians of the same session
  (lpxa1/session.log:26, 30: 16.01 / 15.94 ms per step) gives 69.1% -> 70.6%. So the same
  session supports 62.3/63.6 and 69.1/70.6, and a different session's bank supports
  49.7/87.0 (r18: REF 204.7 ms, FIX 117.0 ms). Three pairs, one face.
- What the percentage would become if the proven pair is the true one: r18's FIX wall
  117.0 ms = 8359 tok/s = 87.0% of the anchor (raw wall), and its REF 204.7 = 49.7%. The
  verdict on the 80% reading milestone flips depending on which session is quoted. That
  is not a precision problem; it is a "the number does not yet exist" problem.
- One asymmetry worth keeping: the 62.3% REF-side reading IS safe in one respect - the
  option is default-off in the code (harness/f32_logits.py:116, the env read defaults to
  "0"), so a REF arm that never set the variable measures the shipped default path. What
  is unproven in lpxa1 is the FIX arm's state, hence the 63.6% figure, hence the delta.

FINDING B10: BROKEN as a quotable reading (not as arithmetic). The honest sentence to put
in front of the operator for this face is in the section below; the short form: the
62.3% -> 63.6% pair is one session of a face whose same-configuration readings span
49.7-69.1% of the anchor, so it cannot carry a pass/fail statement, and the delta inside
it is smaller than the pair's own rep scatter.

---

## B11 - the pattern, and the cheapest check for each error

Re-derived failure mode, from the artifacts rather than from the narrative: in every
instance the number was right and the WARRANT attached to it was wrong or inverted, and
in three instances the falsifying datum was already inside material the register treats
as settled (his own prior ruling at 03:37Z for B3; the decode medians printed in the same
session for B10; the 1.08 us/call line for B7). Second failure mode: caveats published
without re-deriving them - two of the three caveats on B6 are contradicted by the bank
(the drift is 82% of the gap, not larger; the install is one, not two).

Cheapest check that would have caught each, before sending:
- B1 (the inverted 88%): one line of arithmetic that prints both 90.55/102.62 and
  13.28/11.71 and labels which quantity each percentage is of. Cost: 0 card, seconds.
- B2 (the region premise): grep the engine for what may be fused -
  `mlx/compile.cpp` is_fusable, `matmul.cpp` out.nbytes(), `transforms.cpp` eval order.
  Four greps, 5 minutes, 0 card. The premise dies on the first one.
- B3 (pricing the unproven-flag pair): the check line he invented for it already -
  "name the log line that proves each arm's state" - applied to his own number. Cost:
  0 card, and the answer is already written in his 03:37Z ruling.
- B4 (green at the tip): two API calls, `GET /commits/{sha}/check-runs` and
  `GET /commits/{sha}/status`, plus `md5sum -c evidence/EVIDENCE-MANIFEST.md`. Under a
  minute, 0 card. All three say no.
- B5 (content-free): the same `md5sum -c`. It is the one repo-level consequence the
  AST/token proofs cannot see.
- B6 (the +1.46%): print the 95% CI and the per-round arm gaps from the same 45 numbers
  already in the bank, and re-derive the caveats before shipping them. 0 card.
- B7 (the signed row): `git show 8ee236e` - one command, and it was never run.
- B8 (the demand test): paste the pre-registered read into the tool before the run, as
  every earlier round did. 0 card.
- B10 (the percentage): line up the REF-side readings of the same configuration across
  the two sessions he already had (163.4 vs 204.7) before quoting one of them as a
  percentage. 0 card.

Current published set, re-derived: B1 arithmetic holds, its ratio sentence does not; the
B1 conclusion (the 90.55 ms row is the call's work) holds on better evidence than given;
B2's numbers hold and its exclusion premise does not; B3 as framed does not hold; B4
does not hold; B5 holds for the program text, not for the record layer; B6's number
holds, its warrant and two of its caveats do not; B7 holds as a record, weakly as a
figure; B9 fully holds; B10 does not hold as a quotable reading. Nine of the ten audited
claims contain at least one load-bearing assertion that the source contradicts or fails
to support - which is the same shape the round-1 card (cope-1219z.md) found, now with the
external check lines attached.

---

## What I would put in front of the operator instead

1. The prompt-processing work we are trying to remove is real. The language-model output
   projection costs about 1.202 TFLOP per 978-token prompt on this face - about 16% of
   everything the prompt step does (denominator: the step's own matmul FLOPs, 7.50 TFLOP
   from the model's measured shapes; 7.43 TFLOP by the 2 x params x tokens form). We
   measured that one call at 90.55 ms inside the model and 102.62 ms on its own, the same
   operation on the same card. The patched code path shrinks exactly that call.
2. In the one experiment where the switch state was printed on every measurement, running
   that path saved 87.71 ms out of 204.67 ms of prompt time on phi4-mini, in a single
   process, nine pairs, scatter 0.9 ms.
3. That 87.7 ms has not yet been shown in the graded measurement itself. The graded number
   we published for this face (163.4 -> 160.1 ms, 3.3 ms, 62.3% -> 63.6% of the frozen
   reference) came from a session that did not print the switch state, and its 3.3 ms gap
   is smaller than the run-to-run spread inside each side of that same pair (7.0 ms and
   10.1 ms). It is not a measurement of a gain yet.
4. So: we do not currently know whether this change helps, hurts, or does nothing on the
   graded leg for phi4-mini. What we do know is that this face's prompt time reads
   anywhere from 117 ms to 233 ms across sessions for configurations that should be the
   same, so no single-session percentage for it is quotable at the operator's 5% band -
   including the 62.3% we have already quoted. The face's standing against the reference
   is unresolved, and the honest board entry right now is "measuring", not "63.6%".
5. The decode-side cost we published (+1.46% on one face) should read as: on that face the
   patched, switched-on configuration runs 0.7% to 1.5% slower depending on how two slow
   outlier runs are treated, and the difference shrinks toward zero as the session warms
   (0.46, 0.25, 0.10 ms across the three rounds). It is one face and it is not resolved
   against zero; three other faces in an earlier session read the other way.
6. Housekeeping: the formatting cleanup is real and the repo's pinned format hooks pass at
   the tip with no files modified, but the repository has no CI record for those commits
   (a push to this branch triggers no workflow, and there is no open pull request), and 18
   digest entries in our own evidence manifest now fail because the reformatted files were
   never re-stamped. Neither of those is finished work.

## The single cheapest test that settles the weakest claim

Weakest claim: whether the product path pays that projection in the graded region - the
thing that decides whether the answer for phi4-mini is 3.3 ms or ~88 ms, and therefore
whether the 62.3% number means anything (B2/B3/B10).

Test: ONE process, phi4-mini, the graded region itself (`R.identity_run` -
harness/run.py:252-257, the same generator the battery times), REF/FIX as alternating
pairs with first-in-pair alternating, n=5 pairs, and each rep printing the flag value read
at call time plus the returned logits shape on its own line (the lpx18a.py pattern:
session.log:14-40, no debug env needed, so no print overhead in the timed region). Publish
the paired deltas with those per-rep proof lines. Gate: if the FIX reps do not print
shape (1,1,200064) the run yields nothing.
Cost: about 1 minute of card. The measured analogues in the bank: a whole lpxa1 phi4 face
(both legs, warmup + 3 reps) ran 7.4 s (lpxa1/session.log:20 -> :33, 01:21:52.773 ->
01:22:00.191); lpxprinta1's four arms ran 28 s end to end; the whole r18 session
(20 reps) ran 8 s. It needs no build, no new wheel, no new tool beyond a 20-line
re-shape of lpx18a.py.

---

## CHECK LINES

(i) The repo's own end-to-end format gate at the audited tip (3e025d4), run as
`pre-commit run --all-files` in a detached worktree: 5 hooks, all Passed, rc=0
(check-yaml, clang-format, black, isort, cmake-format). Files left modified: 0
(`git status --porcelain` empty). Tool versions actually executed: clang-format 21.1.8,
black 26.1.0 (compiled), isort hook env reports package metadata 0.1.dev1 against the
config pin rev 7.0.0, cmake-format per pin v0.6.13, pre-commit 4.7.0 on the host.
In-scope tracked paths: 2378 (219 .py, 524 .h/.cpp). The lane's own record gate at the
same tip: `md5sum -c evidence/EVIDENCE-MANIFEST.md` = 203 OK, 18 md5 mismatches, 4
entries whose file is absent; at dd24d59 (pre-wave) the same command = 221 OK, 0
mismatches, the same 4 absent.

(ii) CI objects the repository reports for the three cleanup commits (GitHub REST, read
2026-12-19): aaf0dbab148a10d9896e12466fe788257d8280ac,
7ada89c1bcc87022fcca1d9d4b33c317497ff6de, 3e025d4d318772968e9cb5e8e5fb70ce77206e51 -
`/commits/{sha}/check-runs` total_count 0 for all three; `/commits/{sha}/status`
state `pending`, total_count 0 for all three; `/actions/runs?head_sha=` 0 runs for all
three. Triggers read from .github/workflows/build_and_test.yml:3-9 (`workflow_dispatch`,
`pull_request`, `push` to `main` or `test/*`); open pull requests: 0.

(iii) Tree-level identifier scan at 3e025d4 (2378 tracked paths read blob-by-blob; the
pattern list is deliberately not written into this card):
- personal home-path family: 0 hits, 0 files
- box-hostname family: 0 hits, 0 files
- tailnet-range address family: 0 hits, 0 files
- personal-domain family (tree content): 0 hits, 0 files
- personal-email family (tree content): 0 hits, 0 files
Scanner control: the identical scan at e10c7f6 returns 110 hits in 42 files for the first
family, which is the state the scrub waves were ordered against - so the zeros above are
measurements, not a blind scanner. Commit messages of the 8 commits of rounds 16-18 and
the cleanup waves: 0 hits in all five families. The one org-handle line in
.github/CODEOWNERS is the exempt class given by standing order.

