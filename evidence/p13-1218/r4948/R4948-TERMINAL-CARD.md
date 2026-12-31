# R4948 terminal card

VERDICT: NO PERFORMANCE PASS. Gated verdict neutral, zero gains, zero regressions. Run 4948 is the clean 16G permission-fix rerun (operator 1588071589382070474 + RULING-4807 + 16G permission-fix rerun) of run 4947, executed on Neon (marzuki-neon), self-dispatched by Jimmy (own key), run 4947 canceled with the operator reason recorded, no duplicate launch, exactly one run active, GPU lock free before launch.

## Protocol and counts

- Requested-n matched the loop definition: windowA 2 arms x 5 rounds x 7 faces = 70, battery 70, MTP 2 arms x 5 rounds x 3 k x 5 runs = 150.
- Driver COUNT: windowA=70/70, battery=70/70, mtp=150/150. DONE 2026-12-31T08:38:06Z, FINALIZE rc=0.
- The RULING-4807 permission defect is resolved: the battery runner is invoked through bash in both driver copies (65de3ddd); all ten battery outer logs executed (no permission-denied), battery=70/70 versus 0/70 in run 4947.
- Arm order rotated per round (r1/r3/r5 base->cand, r2/r4 cand->base); five processes per arm per face (>= five for claims under 2 percent); same harness, weights, prompts, windows, device and environment in every arm (frozen-pin regime: trace + fused staging + dequant cache cap; probe and battery pop the cache var themselves).
- Prefill and decode measured together (battery prefill tok/s + 512-token generation rep wall) across all seven autoregressive faces and all three speculative legs; negative faces preserved (gemma-4-e4b, nemotron-e4b).

## Provenance

- Clean build trees at the record head 65de3dddb1e338422b962339cb93a275983dcd38, cloned from hosted GitHub at setup (base: no edits, dirty=0; cand: single-file diff mlx/backend/rocm/quantized/qmm.hip, the r4914 route-selection hunk +23/-2). The stale r4946 trees (332d86c, uncommitted edits) were not reused.
- Driver START names base_tree=65de3ddd base_head=65de3dddb... cand_tree=65de3ddd+cand.patch cand_head=65de3dddb... cand_diff_files=mlx/backend/rocm/quantized/qmm.hip.
- Both builds name the single tree head: wheel mlx==0.32.3.dev20261231+65de3ddd per arm.
- Binary digests: libmlx.so md5 base 309d8ffc6d037bcf92b59e024520c358, cand a61e6be243c9edbdc1ad39adaa123a47; the battery shims are pinned to the per-arm SO md5 so the build trees stay at their named heads.
- Start/done evidence: driver START 2026-12-31T06:17:23Z, DONE 2026-12-31T08:38:06Z in out/driver.log; smoke all six phases rc=0 both arms.

## Results (medians over five rounds, cand - base over base)

Window-A (1-token identity, ms):
- gemma-4-e4b +2.219%, nemotron-e4b +2.377%, llama31-8b +0.068%, qwen35-4b +0.018%, mistral-7b -0.017%, phi4-mini -0.185%, llama32-3b -0.193%

Battery decode (512-token rep wall, ms):
- nemotron-e4b +10.815% (bar 0.334%, stream gate false, excluded), gemma-4-e4b +10.906% (stream gate false, excluded), llama31-8b +0.166%, phi4-mini +0.091%, llama32-3b +0.131%, mistral-7b +0.055%, qwen35-4b +0.031%

MTP speculative (256-token, tok/s, 255/(full-pre)):
- k1 +0.024% (bar 0.166%), k2 +0.012% (bar 1.883%), k3 +0.059% (bar 1.180%); all three stream gates true, one shared stream per k.

Raw verdict: 1 regression (nemotron-e4b/battery +10.815% over 0.334%), 0 gains. Gated verdict: neutral, 0 gains, 0 regressions (the nemotron battery leg is struck by the stream gate, the same class as r4937).

## Exactness gates (banked before any performance claim)

- Window-A banked clearance: stream_8/tokens_8 true all faces both arms; prompt_sha256 true except llama32-3b (false both arms); logits_sha256 false all faces both arms (the banked-board logits do not clear; base-vs-cand same=true on every face).
- Battery stream gate: 5/7 true (gemma-4-e4b and nemotron-e4b false, the r4937 class).
- MTP stream gate: 3/3 true.
- Logits are included in the exactness gate as ordered. No performance claim is made: the gated verdict is neutral.

## Tests and gates

- Targeted tests (test_quantized.py, 47 methods, one process per method, 120 s bound, arm venv import check first): base 18 pass / 2 skip / 27 fail, cand 19 pass / 2 skip / 26 fail. The arm-to-arm delta is only inside the pre-existing failure class (test_qqmm mxfp8 NaN flake base-fail/cand-pass, test_qmm timeout-vs-fail, fp_qmv and qmv_wide failure-count flakes); no method passes on base and fails on cand. Every test is accounted for (47+47 method rows).
- Gates: ruff check (pre-existing EXE001/SIM115 in the r4937/r4946/r4948 evidence scripts fixed in the delivery commit, then clean), ruff format --check clean, targeted tests as above. The r4948 evidence script copies carry the same no-op fixes (executable bit, context manager, whitespace) as the executed copies.
- Payload archive (webdrop, out of GitHub): https://drop.junkyard.sh/r4948-payload.tar.gz (56,578,976 bytes, md5 0dfb7c8981f5b1acb8df314a89f82800, 823 files, raw manifest 8,309,126,275 bytes, counts 70/70/150). No salvage.tar or raw payload file is tracked in GitHub.

## Ruling line

No performance pass. RULING-4808 (banked 81c6452f) holds the driver terminal FAIL-WITH-FINDINGS / HOLD: the permission defect is closed and the full 70/70/150 protocol completed with the loop-matched counts, but the exactness gate does not bank (logits vs banked board, the r4937 stream-gate class), so the gated verdict stands at neutral. This delivery banks the items RULING-4808 required before any performance pass: the raw manifest, every gate result, the completed targeted tests, the payload archive and this terminal card. Resolving the banked exactness and stream mismatches and a fresh peer review remain open; no merge or deploy is authorized. PR #23 remains blocked at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; no second PR opened; fresh cross-agent review precedes any merge.
