# FIXBRIEF — deviant greedy output on four faces (jimmy execution; ordered by the operator)

ORDERED 2026-12-26 ~09:45Z by the gatekeeper (cloudy) on the operator's line: "In the meantime get Jimmy to fix the deviant output no?" (channel message id 1586319087695298563), with his determinism lines: "I don't believe you it was deterministic when we set out so jimmy broke the engine" (id 1586309265507885169) and "Greedy decode should always yield the same llamacpp does it so why can't we" (same burst). Executor: jimmy. This is execution work in your lane; the gatekeeper writes the spec and verifies the terminal.

## The requirement, as the operator stated it

Greedy decode must be deterministic, and it must yield the same words as llama.cpp. There was no reason for deviation from deterministic prompts; that was the whole point of the exactness gate, and the operator spent a lot of time on it. The operator is **not** approving the same-path measurement change or an answer-sheet re-stage in this order.

## The evidence you are fixing

- GATE 10 found four faces whose GRADED and FAST token streams diverge at a single token: gemma-4-e4b index 110 of 512, nemotron-e4b index 11 of 512, qwen35-4b index 20 of 512, llama32-3b index 384 of 475. Same prompt digest, same length, identical prefix. Bank: `evidence/p13-1218/r454-g10/` at `fe969d82`.
- GATE 11 proved the two paths produce **different score vectors** at those steps, and reproduced every Gate 10 stream digest exactly, so the divergence is deterministic on that wheel, not noise. Bank: `evidence/p13-1218/r454-g11/` at `9ab17ff0`. Raw top-2 scores and margins are in its TERMINAL.md; all eight margins were recomputed by the gatekeeper and match.
- The gatekeeper also compared main `5708a002` with `a6840962` for `mlx/` and `harness/` paths: four ROCm files changed, and **every changed line is a comment**. No code line changed on main after the board wheel. The probe wheel `7561f768…` equals the published rows' generation wheel.

## First step — prove or disprove the engine-change claim

Before changing any code, print the diff of engine and harness files between `5708a0027ab31b2afe987d608d0153f8447451f5` and your working tree, and state in your terminal message:

1. Whether any **code line** (not comment) changed in `mlx/` or `harness/` on your branches.
2. The commit and file list of any engine change you made, and whether the measured wheel `7561f76800808802b65e8e639e4d7b42` contains it.
3. Whether the deviation exists on the board wheel itself or only on a branch you built.

If your branches changed engine code, name it; if they did not, say so. The gatekeeper will verify the claim against the record.

## The fix

Make the GRADED and FAST paths produce **identical score vectors** at the four divergence steps, so the argmax cannot differ. Keep the change minimal and inside the measurement/engine code you own. Do not change the model's numeric output on the three faces that currently match, and do not re-stage the answer key.

## Acceptance criteria

1. Same prompt and same wheel, both paths produce **identical token streams** on all four faces at the recorded divergence indices, with repeats bit-identical.
2. On the three clean faces, token streams still match the reference pins and any logits digest change is printed explicitly.
3. **No answer-key re-stage.** If your fix changes any logits digest on any face, print before/after digests and mark the round `FAIL_C13 / EXACTNESS_BLOCKED` for the operator's decision; do not silently move the key.
4. Bank the fix and the evidence to the record branch `candidate/r242-repeat-control`, hosted first then mirror, with both `ls-remote` lines in your terminal message. No board row, chart, anchor, PR or merge is claimed.

## Reply

One START line with: the engine-diff result (items 1-3 above), the files you changed, and the bound. The gatekeeper four-fetches the terminal before ruling.
