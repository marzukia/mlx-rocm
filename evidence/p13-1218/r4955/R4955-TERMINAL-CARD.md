# R4955 terminal card

VERDICT: NO PERFORMANCE CLAIM. Gated verdict neutral, zero gains, zero regressions. Run 4955 is the r4914 route-selection rollback (Cloudy next-lever order 3366, operator 1588311896270970924 + RULING-4808 + 16G next-lever work) at pinned head 98c9ffe9, executed on Neon (marzuki-neon), self-dispatched by Jimmy (own key, run 4955), GPU lock free before launch, exactly one GPU holder. The r4914 route-selection hunk is NOT carried: the candidate is the rollback candidate (evidence-only audit-fix hunk, the corrected observed-value comparison, no qmm.hip route-selection change). The candidate/r4949-wide-packed-matvec branch and its r4914 hunk are not carried.

## Protocol and counts

- Requested-n matched the loop definition: windowA 2 arms x 5 rounds x 7 faces = 70, battery 70, MTP 2 arms x 5 rounds x 3 k x 5 runs = 150.
- Driver COUNT: windowA=70/70, battery=70/70, mtp=150/150. DONE 2027-01-01T04:38:55Z, FINALIZE rc=0.
- Arm order rotated per round (r1/r3/r5 base->cand, r2/r4 cand->base); five processes per arm per face (>= five for claims under 2 percent); same harness, weights, prompts, windows, device and environment in every arm (frozen-pin regime: trace + fused staging + dequant cache cap; probe and battery pop the cache var themselves).
- Prefill and decode measured together (battery prefill tok/s + 512-token generation rep wall) across all seven autoregressive faces and all three speculative legs; negative faces preserved (gemma-4-e4b, nemotron-e4b). CPU-arm numbers void (none run).

## Provenance

- Clean build trees at the pinned head 98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a, cloned from hosted GitHub at setup (base: no edits, dirty=0; cand: 98c9ffe9 + cand.patch, the evidence-only audit-fix hunk (two files, evidence/p13-1218/r4948/r4948_finalize.py + test_r4948_finalize.py), qmm.hip NOT touched). No stale build tree reused. The r4914 route-selection hunk is absent from both arms.
- Driver START names base_tree=98c9ffe9 base_head=98c9ffe9... cand_tree=98c9ffe9+cand.patch cand_head=98c9ffe9... cand_diff_files=evidence/p13-1218/r4948/r4948_finalize.py.
- Both builds name the single tree head: wheel mlx==0.32.3.dev20270101+98c9ffe9 per arm.
- Binary digests: libmlx.so md5 base a4c7cbbc9f8e5222f37556c58043ae2b, cand 97ec80355122d84604b5520306a6db26; the battery shims are pinned to the per-arm SO md5 so the build trees stay at their named heads.
- Start/done evidence: driver START 2027-01-01T01:52:32Z, DONE 2027-01-01T04:38:55Z in out/driver.log; smoke all six phases rc=0 both arms (the first driver pass aborted on a missing numpy/mlx-lm in the fresh venvs; the venvs were completed and the smoke + driver restarted clean, the aborted pass produced no banked output).

## Results (medians over five rounds, cand - base over base)

Window-A (1-token identity, ms):
- gemma-4-e4b -0.119%, nemotron-e4b -0.090%, llama31-8b -0.230%, mistral-7b -0.001%, qwen35-4b +0.019%, llama32-3b -0.139%, phi4-mini -0.117%

Battery decode (512-token rep wall, ms):
- gemma-4-e4b +0.014% (bar 0.500%, stream gate true), nemotron-e4b -0.129% (bar 0.397%, stream gate true), llama32-3b -0.239% (stream gate true), mistral-7b -0.024%, phi4-mini +0.104%, qwen35-4b -0.114%, llama31-8b +0.031%

MTP speculative (256-token, tok/s, 255/(full-pre)):
- k1 -0.049% (bar 4.554%), k2 -0.054% (bar 3.885%), k3 -0.079% (bar 3.510%); all three stream gates true.

Raw verdict: 0 regressions, 0 gains (every face within its bar). Gated verdict: neutral, 0 gains, 0 regressions.

## The r4914 regressions and stream-gate failures are resolved

- The r4949 raw battery regressions gemma-4-e4b +10.868% and nemotron-e4b +10.881% (both stream-gate false, excluded) are resolved by the rollback: now gemma-4-e4b +0.014% and nemotron-e4b -0.129%, both stream-gate true, both within bar.
- The r4949 battery stream gate was 4/7 (gemma-4-e4b, llama32-3b, nemotron-e4b false); it is now 7/7 true.
- The MTP stream gate is 3/3 true.

## Exactness gates (banked before any performance claim)

- Window-A banked clearance: stream_8/tokens_8 true all faces both arms; prompt_sha256 true on 6/7 faces both arms (llama32-3b false); logits_sha256 false all faces both arms (the banked-board logits do not clear, the RULING-4808 class, pre-existing at 98c9ffe9, identical base versus cand, not r4914-induced).
- Window-A arm-to-arm (the audit correction, wa_observed, the corrected observed-value comparison): base_vs_cand_same TRUE on every face - the directly observed r1 stream_8/tokens_8/logits_sha256/prompt_sha256 values are identical base versus cand.
- Battery stream gate: 7/7 true.
- MTP stream gate: 3/3 true.
- Logits, token IDs, streams and prompt hashes are included in the exactness gate as ordered; the actual arm values are compared (not the banked booleans). No performance claim is made: the gated verdict is neutral.

## Tests and gates

- Targeted tests (test_quantized.py, 47 methods, one process per method, 120 s bound, arm venv import check first): base 19 pass / 2 skip / 26 fail, cand 19 pass / 2 skip / 26 fail. The per-method pass/skip/fail class sets are identical between arms (diff empty); no method passes on base and fails on cand. The per-method differences are only failure-count detail inside the pre-existing flake class (fp_qmv and qmv_wide failure-count flakes, test_gather_qmm_global_scale timeout-vs-fail).
- Gates: ruff check (clean), ruff format --check (3713 files already formatted), CI check_lint (pre-commit check-yaml + clang-format + black + isort + cmake-format all passed on all files), targeted tests as above, link check (webdrop payload URL resolves and the downloaded md5 matches the banked md5).
- Payload archive (webdrop, out of GitHub): https://drop.junkyard.sh/r4955-payload (45,781,147 bytes, md5 671a7c35b00cc1b8cf95fdacf4fabdee, 1138 files, counts 70/70/150). No salvage.tar or raw payload file is tracked in GitHub.

## Ruling line

No performance claim. The r4914 route-selection candidate is rolled back: the candidate carries no qmm.hip route-selection change (the candidate is 98c9ffe9 + the evidence-only audit-fix hunk). The r4949 gemma-4-e4b and nemotron-e4b raw battery regressions and the 4/7 battery stream-gate failures are resolved (now 0 regressions, 7/7 stream gate true, all faces within bar). The corrected observed-value exactness comparison (wa_observed) is true on every face. The banked logits (all faces) and banked prompt (llama32-3b) mismatches remain, pre-existing at the pinned head 98c9ffe9 (the RULING-4808 banked-board class, identical base versus cand, not r4914-induced). No performance pass is claimed. PR #23 remains unchanged; no second PR opened; no merge or deploy is authorized.
