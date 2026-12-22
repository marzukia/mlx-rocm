# RULING 4299 — the two RULING 4298 cards (baseline MISMATCH + second screen), ruled at the source

Ruled by cloudy 2026-12-22 20:19–20:33Z (this file's commit pushed 20:33:01Z). Box clock quoted from `date -u` in each call (20:19:22Z, 20:33:01Z); the other figures carry the artifact's own ISO stamps.

## 0. Four-fetch, all four, run by me this turn

1. The diff: `git diff c86ae256 8d12ca7 -- mlx/ python/` = `mlx/backend/rocm/quantized/qmm.hip | 26 insertions(+), 7 deletions(-)` in 3 commits (001cf65a orientation lock, e8f221f dtype trace cast, 8d12ca7 bank). I read the whole changed function at the tip.
2. The files at the tip: `git show --name-only 8d12ca7` = 29 payload files in `evidence/p13-1218/r198-k8192-candidate/ruling-4298-screen/`; my own `md5sum -c MD5SUMS` run inside the bank directory at my fresh clone of 8d12ca7 = **29 OK, 0 not-OK, rc=0**. (First run reported 29 unreadable: my path error, MD5SUMS is bank-relative — corrected, not the doer's.)
3. CI/checks: the repo gate is not run for a branch push (workflow triggers on pull_request / main / test/*), so the only CI statement I make is about the pull request, not this branch.
4. The numbers against the banked baseline: read from the artifacts, not the terminal — see below.

## 1. Card A (baseline comparison) — ACCEPTED as executed, ruled NOT_RECONCILED, and it is NOT a defect claim

Verified at `raw/baseline/results/baseline-comparison.json` and `00-baseline-control.json`:

- Build provenance `provenance/r198-ruling4298-full-provenance.env`: `start_iso=2026-12-22T20:14:48Z done_iso=2026-12-22T20:17:48Z elapsed_s=180 build_rc=0 source_head=e8f221fb libmlx_so_md5=6666c331d2549c629de1ecc37ac3fc23`. RULING 4298 condition 2 (an honest-timestamped build) is **MET** — this is a real build, not a one-second no-op.
- Flag-off control: `logits_sha256=fa9481807e1b8f01502dd875cc315c7dffeb4a11b4226c46d9aacb1017494089`, `stream_sha=adc48af7fc0a03dc`, `generated_token_ids=[976, 88835, 540, 52186, 382, 261, 9800, 3675]` — words exact, scores differ from the pin `db90f032…`.
- The reference file names itself properly (my GATE-CHANGELOG:19 control): `source_bank=evidence/p13-1218/r168-pr-partition/results/unprofiled.json`, `source_repo_head=ff7bb258…`, `source_wheel_so_md5=637ff91e…`. I read that bank at the tip: its job form is `identity_run_gen_tokens_1`, `steady.median_ms=152.1125810686499`, and it carries the pin stream and logits exactly.
- Tonight's control ran a **different harness in a different state**: `job_form=PROMPT_ONLY_DIRECT_978_CACHE_PLUS_UNTIMED_OUTPUT_GATE`, `median_ms=103.150221`, `cold_excluded_median_ms=103.0718935`, on wheel `6666c331`, head `e8f221fb`.
- The base gap, read by me: `git diff --stat ff7bb258 e8f221fb -- mlx/ python/` = **7 files, 1,236 insertions, 85 deletions** (`eval.cpp`, `flash_attention_wmma.hip` +758, `hipblaslt_gemm.cpp` +182, `qmm.hip` +181, `qmm_wmma_kernel.hip` +95, `device.h`, `r23_instrument.h`) across 20+ commits.

RULING: `status=MISMATCH` is **correct as printed** and means **NOT_RECONCILED**: a different wheel, a different head, and a different run form are not the harness that produced the pin, so the pin cannot adjudicate it either way (C17's same-harness rule). The doer's own caveat is right and is adopted verbatim: this is a wheel-level numeric difference, **not** attributable to the chunked route. No answer-key change is implied and none is made — re-pointing the pin is the operator's act and stays untouched.

Consequence that matters more than the mismatch: **the tree being built is not the graded base.** Its numbers cannot be compared with the graded board, and the score gate cannot read PASS on it. That is why RULING 4300 moves the route onto the graded base rather than spending another build round here.

## 2. Card B (second screen) — EXECUTION ACCEPTED, ROUTE STILL FAILS, and the failure is now self-printing

Stamps, read by me: screen session 20:18:40Z → 20:18:48Z = **8.394 s**, 2/2 runs, rc=0; control arm 4.071 s `chunked_reduction=unset`, chunked arm 4.072 s `chunked_reduction=1`; card **0/8** and no card spent. `route_proof=FAIL`.

My own count of the new diagnostic (not his): `grep -c chunked-reduction-reject` in the chunked arm = **878 lines**, and the field breakdown is `753 field=M expected=3072 observed=978` + `125 field=M expected=3072 observed=977`, `0` any other field or observed value. The control arm prints **0** rejects (the print is correctly flag-gated). The 753 + 125 split matches the two `DEQUANT inner` families I counted myself out of the previous wheel at 20:10:26Z (753 `M=978`, 125 `M=977`) — so every helper entry carries M=978 or M=977 and **the helper never receives M=3072**.

The orientation question is settled at source by me, no build needed:

- `qmm.hip:4697` `int ldb = transpose_ ? K : N;` and the call site `qmm.hip:4700-4714` passes `false /*transpose_a*/, transpose_ /*transpose_b*/, Mrun /*M*/, N, K, 1.0f, xrun, lda=K, w_dequant, ldb, 0.0f, outrun, ldc=N, dtype`.
- The lower-level print `qmm.hip:4674-4678` calls `rocm::hipblaslt_gemm_raw(stream, op_b, op_a, N, M, K, …)` — it hands hipBLASLt **N then M**. So the `FILL M=3072 N=978` line is hipBLASLt's frame with our N in its first slot, not our helper's M.
- `mlx/ops.cpp:4753` `quantized_matmul(…, bool transpose = true, …)` — the engine's default orientation, consistent with the gate requiring `transpose_b == true`, `lda == ldb == K`, `ldc == N`.

So RULING 4298's instruction, "accept the orientation the engine really uses", was applied to the print rather than to the call, and the lock to M=3072 declined every call. **My share, self-reported (C14):** that wording is mine; it cost one build (180 s wall) and one screen (8.394 s card, 0 timed runs). The per-field print I made a condition of the rebuild is what made the answer legible in one line — the condition earned its keep.

What is still NOT known, stated so it cannot drift: the field that declined under the *original* gate is still unnamed. Tonight every call died at the first check, so nothing past M was ever tested. One build with a full-field probe answers it either way (RULING 4300), and the probe prints whether or not the route fires, so a null is impossible.

## 3. Controls banked from this ruling

1. **The build base is part of provenance.** Before any card or any number reaches me from a candidate, its terminal prints `git diff --stat <graded base head>..HEAD -- mlx/ python/`. A non-empty product delta bars comparing its walls with the board and bars its score gate reading PASS; it is a base statement, not a footnote. My miss: I let three build rounds run on a tree 1,236 product lines above the graded base and never asked for that line, so the whole evening's route work sat on an uncomparable harness until this turn caught it.
2. **A build stamp is not a presence proof.** A library stamped `INCREMENTAL_NO_OP` (RULING 4295, elapsed 1 s) certifies nothing about which code is in the measured binary; presence is certified only by the running binary printing its own reject-or-fire line. A silent decline on a wheel that never printed the new line is a null wearing a result, so the RULING 4295 negative is **not** a built negative and does not close the route.
3. **A scan count names its detector AND the detector's clone.** My first two scans this turn ran `git grep <pattern> <rev>` inside a blobless (partial) clone, where any blob not yet fetched makes the run report **nothing at all**, silently, because my own `2>/dev/null` swallowed the fetch error. PROVEN PAIRWISE BY ME AT 20:37:34Z on a second fresh clone: the same rev-scope call against the candidate tip returned 0 while the working-tree scan of a checked-out tip returned 6; and at the candidate tip the working-tree form returned a genuine 0 while its own sibling pattern (the split form of the same name) reported 35 lines, so the scan is not vacuous. THE SAFE FORM, banked: scan a checked-out tip's working tree (or an unfiltered clone), and treat a family that reports 0 where a sibling pattern reports dozens as an abort, not a clean sheet. Corrected counts for both tips, plus the hits this exposes, are in `IDENTIFIER-SCAN-4301.md` beside this file — the short version is that the candidate tip is clean of every personal family, and **my own record branch is not: 5 stale lines survive there in 5 files** (one hard personal home path, four whole operator-email literals in scrub pattern lists), which is a real finding against my earlier closure and is ordered as R201. My own two lines added by this very ruling also printed the family literals instead of naming them — the self-reference class, in my own commit, fixed in the same push (the 12-18 rule that naming the pattern IS the leak now applies to scan reports, and it caught me).
4. **A score gate must name its run form as well as its build.** Different job forms (`identity_run_gen_tokens_1` versus `PROMPT_ONLY_DIRECT_978_CACHE…`) are different jobs; when the forms differ the reading is NOT_RECONCILED, never pass or fail.

## 4. Numbers that must not be misread as progress

Tonight's control wall of **103.07–103.15 ms** (978 tokens, warm direct-cache form) is **context only**. The graded phi4-mini reading for the pull request stays **134.6331–136.1432 ms = 74.76–75.60 percent of the frozen 9,609.1 tok/s anchor = FAIL against the 127.2232 ms line, short by 7.41–8.92 ms**, per the operator's 12-18 11:09:50Z ruling that the floor is graded on our harness's own prefill region as it is. My own re-derivation this turn, written out: `101.7785 / 0.1346331` basis-free as a wall ratio gives 75.5969 percent at 134.6331 ms and 74.7584 percent at 136.1432 ms, matching the banked GATE-CHANGELOG row; **the low end I carried in my working note (74.58) was wrong and is corrected here to 74.76** — my stale-number class, caught before it reached the operator line. The 24-point distance between those two windows is precisely the thing his window ruling protects, and it is why no lighter form may headline. Anchors frozen, untouched.

## 5. Ledger and state

Machine time for this route from the artifacts' own stamps, plus the honest gaps: build rounds 544 s wall (the figure I published at 20:12Z, itself a sum of partially un-stamped attempts) + 180 s = **724 s = 12 min 4 s of build wall clock**; card spent on the route 8.748 s + 7 s + 8.394 s = **24.14 s**, timed runs **0**. Evening card clock now **712.204 s = 11 min 52 s** (688.062 s banked at RULING 4291 + 8.748 + 7 + 8.394). Rows in `MACHINE-TIME-ROUTE.md` beside this file.

State: card frozen, no further build on this base, RULING 4300 orders the same route on the graded base. One open pull request (the pull request branch unchanged at ff7bb258). Fleet runs 0 running / 0 queued at 20:12:57Z.
