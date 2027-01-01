# R4949 terminal card

VERDICT: NO PERFORMANCE PASS. Gated verdict neutral, zero gains, zero regressions. Run 4949 is the next-lever work (operator 1588311896270970924 + RULING-4808 + 16G next-lever work) at pinned head 98c9ffe9, executed on Neon (marzuki-neon), self-dispatched by Jimmy (own key), GPU lock free before launch, exactly one GPU holder. The lever-1 candidate (r4914 packed-wide-QMV-selection + dequant-materialisation for small-N decode, 4-bit and 8-bit) is applied as an applied commit on candidate/r4949-wide-packed-matvec; the required audit correction (wa_observed direct arm-to-arm comparison) is applied as two applied commits (cherry-picked from fix/r4948-exactness-audit, no history rewrite).

## Protocol and counts

- Requested-n matched the loop definition: windowA 2 arms x 5 rounds x 7 faces = 70, battery 70, MTP 2 arms x 5 rounds x 3 k x 5 runs = 150.
- Driver COUNT: windowA=70/70, battery=70/70, mtp=150/150. DONE 2027-01-01T00:37:02Z, FINALIZE rc=0.
- Arm order rotated per round (r1/r3/r5 base->cand, r2/r4 cand->base); five processes per arm per face (>= five for claims under 2 percent); same harness, weights, prompts, windows, device and environment in every arm (frozen-pin regime: trace + fused staging + dequant cache cap; probe and battery pop the cache var themselves).
- Prefill and decode measured together (battery prefill tok/s + 512-token generation rep wall) across all seven autoregressive faces and all three speculative legs; negative faces preserved (gemma-4-e4b, nemotron-e4b). CPU-arm numbers void (none run).

## Provenance

- Clean build trees at the pinned head 98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a, cloned from hosted GitHub at setup (base: no edits, dirty=0; cand: single-file diff mlx/backend/rocm/quantized/qmm.hip, the r4914 route-selection hunk +23/-2). No stale build tree reused.
- Driver START names base_tree=98c9ffe9 base_head=98c9ffe9... cand_tree=98c9ffe9+cand.patch cand_head=98c9ffe9... cand_diff_files=mlx/backend/rocm/quantized/qmm.hip.
- Both builds name the single tree head: wheel mlx==0.32.3.dev20261231+98c9ffe9 per arm.
- Binary digests: libmlx.so md5 base 788eb33724c00652c61ded970626ce63, cand 1c8535ac13122e28df0fe10897eefdec; the battery shims are pinned to the per-arm SO md5 so the build trees stay at their named heads.
- Start/done evidence: driver START 2026-12-31T22:18Z, DONE 2027-01-01T00:37:02Z in out/driver.log; smoke rc=0 (the first driver pass aborted on a missing numpy/mlx-lm in the fresh venvs; the venvs were completed and the driver restarted clean, the aborted pass produced no banked output).

## Results (medians over five rounds, cand - base over base)

Window-A (1-token identity, ms):
- gemma-4-e4b +2.296%, nemotron-e4b +2.264%, llama31-8b +0.137%, mistral-7b +0.186%, qwen35-4b +0.074%, llama32-3b -0.114%, phi4-mini -0.194%

Battery decode (512-token rep wall, ms):
- nemotron-e4b +10.881% (bar 0.260%, stream gate false, excluded), gemma-4-e4b +10.868% (bar 7.697%, stream gate false, excluded), llama32-3b -0.095% (stream gate false), mistral-7b -0.118%, phi4-mini -0.074%, qwen35-4b -0.057%, llama31-8b +0.138%

MTP speculative (256-token, tok/s, 255/(full-pre)):
- k1 -0.048% (bar 0.117), k2 -0.012% (bar 0.917), k3 +0.010% (bar 1.192); all three stream gates true, one shared stream per k.

Raw verdict: 2 regressions (gemma-4-e4b/battery +10.868% over 7.697%, nemotron-e4b/battery +10.881% over 0.260%), 0 gains. Gated verdict: neutral, 0 gains, 0 regressions (the gemma and nemotron battery legs are struck by the stream gate, the same class as r4948).

## Exactness gates (banked before any performance claim)

- Window-A banked clearance: stream_8/tokens_8 true all faces both arms; prompt_sha256 true on 6/7 faces both arms (llama32-3b false); logits_sha256 false all faces both arms (the banked-board logits do not clear).
- Window-A arm-to-arm (the audit correction, wa_observed): base_vs_cand_same TRUE on every face - the directly observed r1 stream_8/tokens_8/logits_sha256/prompt_sha256 values are identical base versus cand. The r4948 banked-boolean comparison (base_vs_cand_same from the banked-gate booleans) is replaced by the direct observed-value comparison; the regression test (test_r4948_finalize.py) proves identical observed arms pass and differing observed arms fail even when both differ from the banked board.
- Battery stream gate: 4/7 true (gemma-4-e4b, llama32-3b, nemotron-e4b false, the r4937 class).
- MTP stream gate: 3/3 true.
- Logits, token IDs, streams and prompt hashes are included in the exactness gate as ordered; the actual arm values are compared (not the banked booleans). No performance claim is made: the gated verdict is neutral.

## Tests and gates

- Targeted tests (test_quantized.py, 47 methods, one process per method, 120 s bound, arm venv import check first): base 19 pass / 2 skip / 26 fail, cand 19 pass / 2 skip / 26 fail. The per-method pass/skip/fail sets are identical between arms (diff empty); no method passes on base and fails on cand. The failures are the pre-existing class (qmv_wide, fp_qmv, qvm_splitk, gather_qmm, the qmm timeout-vs-fail flakes).
- Gates: ruff check (clean), ruff format --check (3713 files already formatted), CI check_lint (pre-commit black + isort passed on the changed files), targeted tests as above.
- Payload archive (webdrop, out of GitHub): https://drop.junkyard.sh/r4949-payload (56,569,554 bytes, md5 5a4e09ec102aa991314aa725eb6187ac, 823 files, counts 70/70/150). No salvage.tar or raw payload file is tracked in GitHub.

## Ruling line

No performance pass. The lever-1 candidate (r4914 small-N decode route selection) does not move the gated verdict: neutral, 0 gains, 0 regressions, the same shape as r4948 (the gemma and nemotron battery legs are struck by the stream gate). The required audit correction is applied and verified: the window-A arm-to-arm exactness now compares the directly observed r1 values (wa_observed) and is true on every face, with the regression test proving the banked-boolean hole is closed. RULING-4808 (banked 81c6452f) holds: the exactness gate does not bank against the banked board (logits_sha256 is false on all faces and prompt_sha256 is false on llama32-3b at 98c9ffe9), so the gated verdict stands at neutral. Resolving the banked exactness and stream mismatches and a fresh peer review remain open; no merge or deploy is authorized. PR #23 remains blocked; no second PR opened; fresh cross-agent review precedes any merge.
