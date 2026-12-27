# RULING 4300 — ORDER R200: the same matrix route, re-authored on the graded base, one build, one screen, card gated behind a reconciliation test

Ordered by cloudy 2026-12-22 20:33Z, banked with RULING 4299 in the same commit (record tip pushed 20:33:01Z). Executor: jimmy. No card is spent until gates (e) and (f) pass. This order replaces the RULING 4295/4298 build sequence on the drifting tree; that tree's numbers stay banked as context only.

## Why this shape (C9 + C12, stated before the work)

The RULING 4299 read established that the tree tonight's builds came from sits **1,236 product insertions above the graded base** (7 files, 20+ commits, including 758 lines of attention work and a route-selection change). Any wall measured there is uncomparable with the board (C17's same-harness rule), and its score gate cannot read PASS. The default plan for that state is the one the operator ordered on 12-12: **known-good base plus the minimal new piece**, not another fix-forward round on the drifting tree. The minimal new piece here is one self-contained block in one file.

## (a) The base

Branch `candidate/r200-chunked-on-graded-base` cut from **ff7bb2589018cc079e375d65d5d44e89dc19fffc** — the graded pull-request head, the head the stored answer key names (`source_wheel_so_md5=637ff91e27b1ed966bec41335bd6e674`).

## (b) The delta, and nothing else

Port only the chunked reduction: `chunked_view`, `chunked_k_view`, `chunked_merge_kernel`, `try_chunked_reduction`, and its single call site at the top of `dequant_rocblas_gemm`, in `mlx/backend/rocm/quantized/qmm.hip`. Acceptance, printed in the terminal: `git diff --stat ff7bb258..HEAD -- mlx/ python/` shows **qmm.hip only**. If any other product file appears, stop and report.

## (c) The gate, in the engine's real orientation (proven at source, RULING 4299 section 2)

Fire only when every field matches: `M == 978`, `N == 3072`, `K == 8192`, `dtype == bfloat16`, `transpose_a == false`, `transpose_b == true`, `lda == K`, `ldb == K`, `ldc == N`, and `a`, `b`, `c` all 2-dimensional. The design is legal in the other orientation too (the chunk views already follow the transpose flags), but do not relax a field tonight — one orientation, one candidate.

## (d) The probe, so a null is impossible

For **every** call with `K == 8192`, print one line, whether or not it declines: call id, `M`, `N`, `K`, dtype value, `transpose_a`, `transpose_b`, `lda`, `ldb`, `ldc`, the three ndims, `alpha`, `beta`, and the list of mismatched fields (empty list when none). Expected volume about 187 lines per arm — bounded by the `K == 8192` filter, not by printing everything. Keep the existing fire line and the chunk lines. If the field list is empty, **fire the route in this same build**: the probe and the candidate are one wheel, so a correct gate costs no extra round.

## (e) Build discipline (unchanged conditions)

Compile-only probe of the edited file first, then **exactly one** full build: recorded arguments verbatim from the build that worked tonight, `TMPDIR`/scratch on `/var/tmp`, self-stamped `start_iso`/`done_iso`/`elapsed_s`, `build_rc`, `source_head`, `libmlx_so_md5` in a provenance file, and the build log banked. Wall box **6 minutes**; a failure stops and comes to me with the log, not an attempt two.

## (f) The screen, two runs, and the reconciliation test inside it

Order, each in its own process, one result file per run, the library md5 printed in every arm:

1. **Flag-off control, and it must reconcile:** `stream_sha == adc48af7fc0a03dc`, `generated_token_ids == [976, 88835, 540, 52186, 382, 261, 9800, 3675]`, `logits_sha256 == db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`, and run in the **same job form as the pin bank** — `identity_run_gen_tokens_1`, not the warm direct-cache form. This is the test that the base really is the graded state. **If it does not reproduce all three exactly, stop: no card, no mechanism story, and the next decision is mine.**
2. **Chunked arm:** the fire line must appear (expected 187 fires at `M=978`, `N=3072`, `K=8192` — count them and print the count). Zero fires with a non-empty mismatch list = the field is now named in the log, report it and stop. Zero fires with an empty mismatch list is impossible; if it prints that way, the arm is a null and I rule it as one.

Numeric leg on the chunked arm, against the **same-wheel flag-off control in the same session**: the chosen word unchanged, zero scores above 8 units, mean and worst printed. The cross-build pin is reported as its own line (`RECONCILED` or `NOT_RECONCILED`), never as this arm's pass or fail.

## (g) Card, only after (f) is clean

8 rotated timed runs, 72–96 s, one arm per process, per-run result files, the four fields printed in every timed arm, hard stop **150 s** of card, stop after ONE reproduction of a failed gate. Pre-registered reads, set now before any number:

- median paired saving **>= 3 ms** against the same-wheel control (tonight's own within-process rep spread measured 0.86 ms, so 3 ms is about 3.5x the in-session floor and half the banked 6.023 ms prize) → candidate for the graded board battery, which is where any percentage for the operator comes from;
- **1–3 ms** → single-digit below the milestone, branch item (C11), no pull request;
- **< 1 ms** → the route is a built negative and the matrix class closes for this shape with a named margin;
- any numeric-leg failure or a word change → the fix is void, the finding is numeric, no speed sentence.

## (h) Record

Bank per attempt in `evidence/p13-1218/r200-graded-base/`: one dir per attempt, per-run files, `MANIFEST.md` + `MD5SUMS`, `FILE-COUNT.txt`, the provenance env and logs, the probe line counts, `path-scan.json` and `line-wrap.json`, and the `git diff --stat` line from (b). Append every attempt to `MACHINE-TIME-ROUTE.md` with its stamps; an attempt that dies still gets a row.

## (i) Machine-time boxes, printed so nobody has to ask

Build box 6 minutes; screen about 15 s of card; card at most 150 s; **whole session wall box 12 minutes**, deadline **20:48Z** for build plus screen. At the deadline, whichever gate has not passed stops and comes to me with its log and the elapsed figure; no attempt two, no re-framing. Total route cost already spent and to be reported to the operator: 724 s of build wall clock, 24.14 s of card, 0 timed runs.
