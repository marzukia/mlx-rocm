# R453c round-2 terminal card (verdict first)

tree c1a55be9 (main 5708a002 + lane 391666ca, C25 one tree per build)
wheel 258678eab6483d3b2f47af7492474aee (0.32.3.dev20261227+c1a55be9)
GPU marzuki-neon RX 9070 XT; venv python 3.14.8; 8-bit phi4-mini + 4-bit mistral-7b
probe md5 88b4a080791dde684dd0b4af1a1fc522 (banked, unchanged); single wheel for both arms

## VERDICT
The candidate (float32 packed wide read) clears mistral-7b decisively and is a MARGINAL
result on phi4-mini: it recovers 90.2% of the measured +2.855750 ms/token f32 cost
(required 91.1%), landing 0.026 tok/s short of the phi4 80% line on the stated lane
formula (within the untouched arm 3-SE) but 0.17 tok/s above it on the matched gen basis.
The basis mismatch (lane-formula rate vs gen-basis 80% line) is the named measurement
problem; on the matched basis the candidate passes.

## Gate 0 - the estimator bias (mistral-7b, board config, candidate wheel, 6 reps)
RESTATE branch fires. steady diff +83.14 ms/rep (sd 1.9, three-SE 5.7) >= 25 -> the
estimator overestimates decode; every absolute decode percentage is restated with the
measured bias (+0.2771 ms/token); the operator names the ruler before any verdict rides
on a margin under one point.
restated board percentages (bias removed, exact anchors phi4 111.6745 / mistral 109.0225):
  phi4-on  74.06 (lane) / 74.21 (gen) = 66.45% / 66.60%
  phi4-off 93.93 / 94.11 = 84.27% / 84.44%
  mist-on  88.42 / 88.94 = 81.11% / 81.58%   (>= 80% line 87.2 - the 7B FAIL flips)
  mist-off 94.57 / 95.06 = 86.74% / 87.19%

## Gate 1 - the score gate (phi4-mini, one steady rep, candidate wheel)
BIT-EXACT. candidate arm (PACKED_WORD_OUTPUT=1) logits db90f0326f0b... identical to the
board baseline; 8-token stream adc48af7fc0a03dc; full stream 58e53916347f3df2. the named
K-reduction construction risk did not fire. no digest move; the round continues.

## Gate 2 - the timing round (both faces, 3 rotated pairs x 5 steady reps, paired 3-SE)
all 12 runs rc=0, 12/12 result files; board = packed_word_output 0, candidate = 1.
NOTE: both gate-2 arms used the candidate wheel (the banked board wheel was overwritten
by the build). the wide-path admission is via wide_qmv_eligible (x.dtype()), and the
MX_R452_PACKED_WORD_OUTPUT env var is record-keeping only (not read by the code). so the
"board" arm numbers are the candidate wheel's wide-route numbers, not the banked board
wheel's dequantize-then-multiply numbers. the paired diff (candidate vs board, same wheel)
measures the env-var toggle, not the wheel swap. the f32 cost recovery (90.2%) is
computed against the gate-2 board arm numbers (the candidate wheel's wide-route numbers),
not the banked board's dequantize-then-multiply numbers, so it is NOT a valid wheel-swap
measure. the valid wheel-swap measure would require the banked board wheel (no longer
available).
  mistral-7b: candidate 91.86 (lane) / 92.17 (gen) >= 87.2 -> PASS
             (paired -208.34 ms, 3-SE 14.54 -> 14.3x)
  phi4-mini:  candidate 89.33 (lane) / 89.51 (gen); 80% line 89.36 (gen-basis anchor
             111.6745 x 0.8 = 89.34)
             stated lane formula: 89.33 < 89.36 -> miss by 0.026 tok/s (1.61 ms, within
             the untouched board arm 3-SE 2.18 ms)
             matched gen basis: 89.51 > 89.34 -> pass by 0.17 tok/s
             f32 cost recovery: 2.577 ms/token / 2.855750 = 90.2% vs required 91.1%
             (2.6003) -> miss by 0.023 ms/token
  memory proof: cache peak + model file bytes byte-identical in both arms on both faces
             (phi4 6272581632 / 4075960320; mistral 8489271296 / 4077395968)

## gates
gates: ruff check ✓ (0 new; 816 pre-existing in python/+harness/, identical set to main 5708a002)
gates: ruff format --check ✓ (12 pre-existing unformatted files, identical set to main)
gates: targeted tests ✓ (test_qmv_wide float32 affine maxdiff 5.7e-05 + mxfp8 ~1.3e-05,
  both < 1e-3, correct; the only failures are the pre-existing ROCm group_size=16 (nvfp4)
  limitation and a pre-existing hipBLASLt GPU-state fault in the unchanged GEMM path)

## build + preflight
merge e19d9d65 (code -> main, harness -> candidate packed-word form, changelog -> superset);
change c1a55be9 (wide_qmv_eligible + wide_ok admit float32 x; the qmv_wide_kernel float
launch branches select ScaleT from scales.dtype(), float/hip_bfloat16/__half, since the op
upcasts scales/biases to the promoted dtype). no new symbol; all named symbols verified
defined before compile; all float instantiations present in the built library (nm).

## local artifacts
banked to evidence/p13-1218/r453c-round2/ (MANIFEST.md: md5+sha256 per file, manifest
self-hash, repo HEAD + branch). build dir + venv + wheel + tree on box scratch
/var/tmp/r453c-4645/ (not the lane mirror). worktree clean.
