# COPE-CHECK CARD — PR #21 re-point ruling (cloudy, 2026-12-24 21:45-22:00Z)
Auditor: fresh reviewer (xhigh), run 4439 worktree, read-only. Repo marzukia/mlx-rocm.
HEADS READ: 3bb833cb (candidate/r72-pruned-v3-pr, PR #21 head), b5251cb7 (main, PR base),
2614117e (PR #14 head), 9385cca2 (candidate/r242-repeat-control record head). All four present
locally; origin/* refs match GitHub. GitHub PR objects read with `gh api` (public, no vault).

VERDICT: BROKEN

Three load-bearing claims fail on their own artifacts: (1) "Persona-leak hit count: 0" is false —
this PR adds engine lines that name a lane persona; (2) the graded board is not the region the
operator's 80 per cent ruler grades, and on that ruler the freshest board of this tree puts
phi4-mini at 76.37 per cent (FAIL); (3) "five beat the reference" miscounts its own table — six
rows sit above 100 per cent. The size/packaging arithmetic (A1, A2, A4 adds) holds exactly.

## PER ASSERTION

A1 — HELD (stronger than claimed). `git diff 2614117e..3bb833cb -- mlx/ python/` = 0 bytes, rc 0.
Subtree OIDs are identical: mlx 0f2861ba660229fe4f20991b7bd1e0e406561e92 at both heads, python
9028a814ae765e5254db7aa5d643f32021d60242 at both. Byte-identity is proven by tree hash, not by an
empty diff. Source: my run, /srv/fleetwork/work/4439.

A2 — HELD. `git diff --numstat b5251cb7...3bb833cb` = 47 files, +9,357, −2,785. GitHub `gh api
repos/marzukia/mlx-rocm/pulls/21` = changed_files 47, additions 9357, deletions 2785, commits 2,
state open, head 3bb833cb, base b5251cb7, mergeable_state blocked. Same four numbers, two sources.

A3 — WEAK (totals right, two labels wrong, bucket count does not sum).
Measured (name-status + numstat at 3bb833cb vs b5251cb7):
- engine mlx/ 11 files +2,275/−177 plus python/src/rocm.cpp +30/−0 = 12 files +2,305/−177 — exact.
  Only added engine file: mlx/backend/rocm/gated_delta_update.hip +1,029/−0 — exact.
- harness/ 32 files +6,562/−2,606: 16 files with status A (+3,825) and 2 modified files with pure
  additions (harness/f32_logits.py +41/−0, harness/run.py +90/−0). 16+41+90 = +3,956 — the line
  total is right, the label "18 new programs" is wrong: 16 new, 2 edited. (PR body says "18 new
  programs"; the number 18 is the count of harness files with pure additions.)
- harness/pins/ 14 files, every one add==del, deletions summing 2,606 — exact ("net zero" true as
  a line count). Note 4 of the 14 change exactly one line each: the `op_approval` string only
  (llama31-8b.idfull, mistral-7b.id128, mistral-7b.idfull, phi4-mini.idfull) — verified by reading
  the hunks.
- "tools+register = .gitignore + GATE-CHANGELOG.md = +490/−2": GATE-CHANGELOG.md +324/−2 ✓, but
  .gitignore is NOT in this diff (empty `git diff --name-only` for it). The other +166 are
  scripts/build.sh (+11) and scripts/line_wrap_check.py (+155). 324+166 = 490 ✓, −2 ✓.
- Test "A2 = A3": cloudy's own buckets sum to 12+18+14+2 = 46 files, not 47. The 47th file is a
  scripts/ file his bucket list does not name. Totals reconcile only when scripts/ is named:
  12 + 18 + 14 + 1 (GATE-CHANGELOG) + 2 (scripts) = 47 ✓, 2,305+6,562+324+166 = 9,357 ✓,
  177+2,606+2 = 2,785 ✓.

A4 — WEAK (adds exact, file count off by 2). `git diff --numstat b5251cb7...2614117e -- evidence/
lane/ docs/ scripts/` = +4,030,253 over 4,979 files (not 4,977). Split: evidence/ 4,971 files
+4,027,294, lane/ 4 +2,512, docs/ 1 +133, scripts/ 3 +314. GitHub PR #14 = 5,025 files,
+4,039,445, −2,785. The subtraction test: 4,030,253 + 9,192 = 4,039,445 exactly, where 9,192 is
the measured residual (46 files: mlx 2,275 + python 30 + harness 6,562 + GATE-CHANGELOG 324 +
.gitignore 1) — so "the archive explains the rest" is arithmetically true on additions and
identical on deletions (−2,785 in both). Where #21 is NOT just #14 minus archive: #14 also carried
scripts/p7_overlay.py (+148, dropped in #21) and a .gitignore line (+1, dropped). Cloudy's own
RULING-4482 quotes "4,027,294 lines in 4,971 files" (evidence/ only) — a third, inconsistent count
pair in the same night; my measurement supports both sub-buckets but the published 4,977 matches
neither.

A5 — BROKEN on the verdict count, exact on the medians and percentages.
Sources read: 9385cca2:evidence/p13-1218/pr-strip-1224/BAND-CHECK.txt (accepted_median_ms and
prompt_tokens per face) and 3bb833cb:harness/pins/llama-anchors-9070xt-1209.json (prefill_tok_s,
prompt_n per model). Denominator named: per cent = (board prompt_tokens / board median wall) ÷
(anchor prefill_tok_s) × 100. Recomputed from absolutes:

| face | tok | wall ms | rate tok/s | anchor | pct recalc | pct body |
|---|---:|---:|---:|---:|---:|---:|
| llama31-8b | 1022 | 212.1358 | 4817.7 | 2879.7 | 167.30 | 167.30 |
| gemma-4-e4b | 982 | 164.5404 | 5968.1 | 3907.8 | 152.72 | 152.72 |
| nemotron-e4b | 982 | 163.2559 | 6015.1 | 4534.2 | 132.66 | 132.66 |
| llama32-3b | 1022 | 106.6120 | 9586.2 | 8448.6 | 113.46 | 113.46 |
| mistral-7b | 1079 | 234.7513 | 4596.4 | 4197.9 | 109.49 | 109.49 |
| qwen35-4b | 1005 | 240.3745 | 4181.0 | 3968.2 | 105.36 | 105.36 |
| phi4-mini | 978 | 112.4325 | 8698.5 | 9609.1 | 90.52 | 90.52 |

All seven match to 0.00 pp; phi4 parity wall = 978/9.6091 = 101.7785 ms, gap 10.654 ms ✓ ("10.65
ms" exact); 7/7 above 80 ✓. But rows above 100 per cent = SIX (llama31-8b, gemma-4-e4b,
nemotron-e4b, llama32-3b, mistral-7b, qwen35-4b), not five — on the table the body itself prints,
and also six on the freshest medians (worst of the six: qwen35-4b at 102.31 per cent). Understatement
of the operator's end goal ("beat the reference") is still a wrong count in a verdict sentence.
Side note the body does not carry: the board's own prompt token counts differ from the anchor's
prompt_n on two faces (1022 vs 1021 llama31-8b, 1079 vs 1077 mistral-7b, also 1022 vs 1021
llama32-3b) — disclosed in GATE-CHANGELOG.md:552, not disclosed in this PR body.

A6 — HELD. Sources: 9385cca2:evidence/p13-1218/r424-identity-skip/FINDING.md ("Median-of-pairs
mean saving is 2.1754874712011465 ms at pair SEM 0.06964882231076014 ms with 12/12 positive pairs";
trimmed mean 2.2469040923169814 ms, 12/12; "12/12 paired output comparisons and 2/2 shipped-control
comparisons PASS ... match the shipped logits and stream digests" → "answers bit-identical" is
supported), r423-identity-skip/FINDING.md (2.19538 ms, 8/8). "+2.2 ms on phi4-mini in paired
same-session runs, 12 of 12 positive" traces exactly to R424. Non-transfer leg verified independently:
`git grep -o 'MLX_FA_IDENTITY_SKIP=[01]'` over r427-candidate-board returns 5,840 occurrences of
`=0` and ZERO of `=1` — the seven-face "candidate board" never enabled the candidate path, so
"has not been shown to transfer" is an honest absence, not a suppressed regression. Candidate source
88bccd9f / library bcef4da3 is not in this PR ✓ as stated.

A7 — BROKEN. Scope scanned: mlx/ python/ harness/ scripts/ GATE-CHANGELOG.md .gitignore at
3bb833cb (extracted by `git archive`, no __pycache__). Lane-authored identifiers present:
- `cloudy`: 339 hits in 42 files. In SHIPPED engine code: mlx/backend/rocm/allocator.cpp:446-447
  ("Order A instrumentation (12-18, the cloudy relay)"), mlx/backend/rocm/event.hip:99 ("the cloudy
  17:43Z ruling"), mlx/backend/rocm/flash_attention_wmma.hip:44 ("cloudy finding 1, 7a89200 audit"),
  mlx/backend/rocm/quantized/qmm.hip:902-903. Four of these are lines this PR ADDS (confirmed in the
  b5251cb7...3bb833cb engine diff, +// Order A instrumentation (12-18, the cloudy relay)...).
- `gauntlet`: 80 hits in 26 files, incl. mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1853,1969 and
  qmm.hip:3710 (a comment naming a trace artifact id), harness/run.py ×20.
- `op order` / `op tap` / `op ruling`: 68/10/8 hits, incl. hipblaslt_gemm.cpp:383,407 and
  qmm.hip:1013 in shipped code; harness/pins/*.json `op_approval` fields carry "op order 12-16
  (cloudy relay, r4 adoption)" — added by this PR.
- GATE-CHANGELOG.md alone: cloudy ×272, p13-1218 ×109, op order ×33, gauntlet ×29, COPES ×21.
Machine-name and tailnet families are clean in this scope (andryo 0, thebox 0, 100.78.68.72 0,
100.95.144.25 0, jimmy 1, franky/piboy/monky 0) — so his scan is not blind to the box family; it is
blind to the persona-and-order family in `mlx/`. "Persona-leak hit count: 0" as published is false
for the paths the PR itself lists as its scope.

A8 — BROKEN (wrong region under the gate label). Ruler verbatim:
9385cca2:evidence/p13-1218/cope-1221a-adopted/graded-ruler.md — "the 80% floor is graded on OUR
harness's own prefill number - the timed region exactly as it is, one-token step, first-decode
enqueue and first-token sync included; like-for-like readings are CONTEXT ONLY" (msgId
1583441156669317311, 2026-12-18 11:09:50Z), plus its LABEL line: "every face percentage is a graded
reading wall: prompt evaluation PLUS one generated token (`job_form identity_run_gen_tokens_1`),
measured against a prefill-only anchor. Do not call it bare prefill." GATE-CHANGELOG.md:49 pins that
region to code: harness/run.py:463-468 wraps `identity_run(..., 1)`.
The board the body grades is not that region: 9385cca2:evidence/p13-1218/pr-strip-1224/scripts/
r427_board.py:205 calls `R.identity_run(model, tok, ids, 0)` and every face JSON records
`"gen_tokens": 0` with `"stream_sha": "e3b0c44298fc1c14"` (the empty-stream hash) — no token is
taken, so the one-token step, the first-decode enqueue and the first-token sync are OUTSIDE the
timed wall. The runner's own header calls it a "seven-face prefill board". The body's column header
"steady median wall" under a section titled "Graded board" and a "80 per cent gate PASS" column is
therefore the region the operator closed as CONTEXT ONLY. The body's own words ("prompt reading")
name the region honestly in one place, but the gate verdicts printed beside it are not the ruler's.
Worst face on BOTH rulers (banked ms_per_step for phi4 = 13.772 ms, graded-ruler.md; the 80 per cent
target wall for phi4 = 978/9.6091/0.80 = 127.2232 ms):
- prompt-only ruler (the body's): accepted 112.4325 ms = 90.52 PASS; freshest r426 119.5006 ms = 85.17 PASS.
- operator's ruler (wall + 13.772 ms): accepted 126.2045 ms = 80.65 PASS by 1.02 ms (0.65 pp);
  freshest r426 133.2726 ms = 76.37 FAIL by 6.05 ms. With the 12-18 refinement (step ≈ 11.9 ms,
  GATE-CHANGELOG.md:51) the verdicts are 81.86 and 77.46 — the strip-session face still fails.
- Other six faces clear the operator's ruler on either ruler with the same +13.772 ms stand-in
  (lowest: qwen35-4b 99.65 accepted / 96.92 current; llama32-3b 100.48 / 99.12). Their own
  banked ms_per_step is not in the record I could read — those six margins are bounded, not exact.
Is the previous figure the same region? Yes: PR #14's phi4 115.6293 ms recomputes to 88.02 per cent
against 9609.1 with 978 tokens, i.e. the same prompt-only ruler as 112.4325 → 90.52. So the two
bodies are consistent with each other and both differ from the ruler; the move 88.02 → 90.52 is a
real 3.2 ms improvement inside one region, not a region change — and the "PASS" verdict on phi4-mini
is the part that is ruler-dependent.

## COPES FOUND

1. The label that clears a failure — PR body "Graded board ... 80 per cent gate: PASS" for
   phi4-mini: the graded region is prompt-only (gen_tokens=0, empty stream_sha), the operator's
   ruler is prompt + one token. On the ruler the same accepted session clears by 1.02 ms and the
   newest session of the PR-visible tree fails by 6.05 ms. Class hit at the gate line itself.
2. The stale number — every median in the table (112.4325 / 164.5404 / 212.1358 / 163.2559 /
   240.3745 / 106.6120 / 234.7513) is the accepted r309 session (wheel 30e46526, source 2614117e:
   r309-merged-wheel-board/MANIFEST.md). The board run in the strip session — 51 s, 21:26:20→21:27:11,
   on the PR-visible tree — read all seven faces slower, five of them outside their own 3-SEM bands
   (pr-strip-1224/BAND-CHECK.txt STATUS=RECORD_EVENT BAND_FAILURES=[phi4-mini, llama31-8b,
   qwen35-4b, llama32-3b, mistral-7b] DIGEST_MISMATCH=True). The body quotes none of it. The
   overturn (RULING-4482, cross-session drift) is defensible as an explanation, but the body still
   presents the fast session as "this build" without naming that a newer session of the same tree
   exists and is slower on 7/7 faces.
3. The packaging claim that survives on favourable groupings — "18 new programs", "+490 tools and
   register (.gitignore + GATE-CHANGELOG.md)", and buckets summing to 46 against a 47-file diff. The
   line totals are all reproducible; the file identities behind two of them are not what is printed.
4. The unsourced status — "4,030,253 lines, 4,977 files" (4,979 measured; RULING-4482 says 4,971).
   Three counts for one bucket, one of them correct.
5. The self-graded pass — "Persona-leak hit count: 0" printed in the body while the same PR adds
   "the cloudy relay" and "the cloudy 17:43Z ruling" into mlx/backend/rocm/allocator.cpp:446 and
   mlx/backend/rocm/event.hip:99. His scan tested the machine-name family, not the persona family,
   inside `mlx/` — the third time the same class bit this lane.
6. New defect the strip introduced (found outside the assertion list, material): scripts/build.sh
   line 40 as added by this PR runs `"$VENV/bin/python" "$ROOT/scripts/p7_overlay.py"
   "$VENV/bin/python"` unconditionally, but the strip dropped scripts/p7_overlay.py (+148 lines,
   present in #14). At 3bb833cb `git ls-tree scripts/` = build.sh, line_wrap_check.py,
   pr_evidence.sh. A reviewer who follows the body's "reproduce the board below" through the repo's
   build script dies on a missing file. The same block's comment carries the persona leak
   ("P7 (cloudy 12-18)").
7. Mechanism story as measurement (minor, disclosed): the "+2.2 ms ... removes a redundant scaling
   step" sentence is measurement-backed (A6), and the non-transfer caveat is honest. No cope found
   in it beyond it sitting in the same paragraph as the ruler-mismatched PASS.

## REFUTED BY EXAMPLE

- Leak count: `git archive 3bb833cb | tar -x -C /tmp/h && sed -n '446,447p' /tmp/h/mlx/backend/rocm/allocator.cpp`
  prints "Order A instrumentation (12-18, the cloudy relay)". The body prints 0.
- Face count: the body's own table has 6 rows above 100.00 per cent; the body says "five beat the
  reference".
- Build break: `git ls-tree -r --name-only 3bb833cb -- scripts/` lists no p7_overlay.py while
  `sed -n 40p` of scripts/build.sh calls it.
- Region: 9385cca2 board JSONs print `"gen_tokens": 0` and `"stream_sha": "e3b0c44298fc1c14"`
  (empty stream) while graded-ruler.md demands the one-token step inside the wall.

## THE GAP

What I could not settle, and what it would cost: whether the 12-18 ruler applies, unchanged, to a
board instrument that was written later (r427_board.py, max_tokens=0) or whether the lane re-adopted
a prefill-only ruler after 12-21 without recording it. If the latter, A8 degrades from BROKEN to a
disclosure failure (the body must state the region and the 13.772 ms step cost beside each verdict).
Nothing in the record head I read re-opens the ruler; the two newest GATE-CHANGELOG rows I read
(lines 552, 712) both keep the as-is wall as the ruler and label the subtracted region CONTEXT.
Also unresolved: phi4's per-face ms_per_step is banked (13.772 ms) but the other six faces'
ms_per_step is not in any artifact I read, so their ruler-side margins are bounded by a stand-in.
And the "accepted board" for six faces is single-session ("single-process boards, not reproduced
values", PR #14 body) — the body of #21 does not repeat that caveat for the six non-phi4 rows.

## CHEAPEST NEXT TEST

1. Region of the graded wall (one command, no GPU):
   `git grep -n 'identity_run' 3bb833cb -- harness/run.py; git show 9385cca2:evidence/p13-1218/pr-strip-1224/scripts/r427_board.py | sed -n '200,210p'`
   Expect: run.py wraps `identity_run(..., 1)` and the board calls `identity_run(..., 0)`.
   If instead the board line reads `, 1)` → A8 is HELD and my ruler leg collapses; if it reads `0`,
   the PASS column is not the operator's ruler and the body must carry both columns.
2. phi4 on the ruler, one face, 11 reps: re-run the board arm with gen_tokens=1 on wheel cd97cbb0.
   Expect ≈133 ms → 76 per cent (FAIL). If it lands ≤127.22 ms → 80.65 per cent class, phi4 clears
   and the send decision stands.
3. Build reproducibility: `bash -n scripts/build.sh && git ls-tree HEAD -- scripts/p7_overlay.py`
   from a fresh clone of 3bb833cb. Expect rc 0 and EMPTY output → missing-file failure at run time.
   Fix = restore scripts/p7_overlay.py in the PR or delete the call from build.sh.
4. Leak scan the operator's way: `git grep -in -E 'cloudy|gauntlet|op (order|tap|ruling)' 3bb833cb -- mlx/ python/`
   Expect ≥10 hits today. If he re-scans and prints 0, ask which paths he passed.
5. Reference count: `awk` over the body table for rows > 100 per cent → expect 6, body says 5.
6. Session disclosure: `git show 9385cca2:evidence/p13-1218/pr-strip-1224/BAND-CHECK.txt | tail -1`
   Expect STATUS=RECORD_EVENT with 5 BAND_FAILURES and DIGEST_MISMATCH=True — the sentence the body
   owes the operator.

## GATES (this run, read-only; no build, no benchmark, no GPU)

gates: ruff check ✗ (581 errors on the PR-visible python set harness/*.py scripts/*.py at
3bb833cb; the same path set at base b5251cb7 = 39 errors, so this PR's 16 new programs add 542.
Repo has no [tool.ruff] section and no ruff step in .github/workflows — this gate is the control
plane's, not the project's.)
gates: ruff format --check ✗ (2 files would be reformatted at head, the same 2 pre-existing dirty
files at base — all 16 new PR programs are format-clean.)
gates: targeted tests ✓ (python -m py_compile on all 20 PR-visible .py files rc 0; bash -n on all
6 PR-visible .sh files rc 0. GPU/unit suites not run: the audit is read-only, no build, no model
load, so the mlx test suite is unrunnable here — cannot tell, not passed.)

Card banked: this file (evidence/p13-1218/cope-1224ab.md push NOT attempted — AGENTS.md forbids
`git push` on behalf of the user; the durable copy is the PR #14 comment, link recorded in the run
record).
