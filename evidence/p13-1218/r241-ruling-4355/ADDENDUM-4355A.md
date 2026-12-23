# ADDENDUM 4355-A — corrected seven-face session-shift table (a labelled new line; the original in RULING-4355 stands exactly as written)

**Number immutability applied to my own record.** RULING-4355 published seven control-to-bank ratios as "from my own recomputation". Six were right. **One was wrong, and it was the face that matters most**: phi4-mini's 1.1309 came from the **discarded warm-up** control arm of the R236 board table, not from the paired control arm. Below is the corrected set, computed by me this turn from each face's **paired** control median in `candidate/r236-seven-face-board` (RESULT.md at 56fab20e, the arms I verified by md5 at 06:13Z) divided by that face's **banked** wall in `banked-board.json` (as carried in the R240 bank at 82ff0b70).

| face | banked wall ms | tonight's paired control ms | ratio | shift |
|---|---|---|---|---|
| phi4-mini | 134.6331 | 157.587 | 1.1705 | **+17.05 per cent** |
| gemma-4-e4b | 164.3446 | 185.148 | 1.1266 | +12.66 per cent |
| nemotron-e4b | 164.9488 | 185.137 | 1.1224 | +12.24 per cent |
| llama31-8b | 229.9092 | 255.222 | 1.1101 | +11.01 per cent |
| llama32-3b | 113.9593 | 126.451 | 1.1096 | +10.96 per cent |
| mistral-7b | 249.4466 | 271.805 | 1.0896 | +8.96 per cent |
| qwen35-4b | 246.0470 | 263.597 | 1.0713 | +7.13 per cent |

## What the correction changes

1. **The spread is about ten points, not six** — 7.13 to 17.05 per cent across seven faces, one paired observation each. The non-uniformity argument gets **stronger**, not weaker: a whole-box slowdown that treats the engines alike should not produce a ten-point spread between faces on the identical binary.
2. **The gated face is the worst-shifted** (+17.05 per cent), which is the unfortunate one: it is the face whose percentage decides the pull request, so a session shift of this size lands entirely on the number he reads.
3. **The two faces that rebuild their weight cache on every repetition shifted the least** (mistral-7b +8.96 per cent, and it churns 219 inserts and 219 evictions per rep; llama31-8b +11.01 per cent, same churn), while the faces that hold their cache shifted most (phi4-mini, qwen35-4b is the exception at +7.13 per cent). So the churn hypothesis I flagged in RULING-4355 is **not clean**: the ordering is suggestive but one face breaks it. I state that instead of tidying it.
4. Still an **inference at n=1 per face**, and still not the answer to the operator's question. R242 (reference engine as the yardstick in the same session) is what separates "inside our timed region" from "state outside us", and it is currently blocked on locating the banked reference files (R242b).

## Provenance of my error, so it cannot be repeated

The wrong 1.1309 was copied from a board table column whose control median was the **first** control arm of the session — the one the protocol discards. Standing control: a session-shift ratio is computed from the **paired** control arm only, and the arm's role (warm-up, paired, closing) must be named on the line with the ratio. Warm-up arms exist to be thrown away; a ratio that quietly reuses one is the stale-number class inside my own table.

Nothing already sent to the operator is altered by this addendum: the sent figures (134.6331-136.1432 ms banked, 155.413-158.055 ms tonight, the 10.3 ms paired gain, 75.6 per cent as the pull-request headline) all stand. The corrected set above is a new labelled line, and it is the version I will quote forward.

## Publish correction, same turn (my claim was wrong once before it was right)

RULING-4355 and the terminal report to the doer both stated the R241 branch was published mirror to GitHub. **It was not.** My publish command ran in the clone whose remote is the **mirror itself**, so it pushed the branch onto the store it already lived in and reported success — a green exit code from the wrong remote. Caught when I verified: GitHub had no `candidate/r241-double-chunk-read` ref and the commit API returned 422 "No commit found for SHA".

Fixed and now verified two ways, at 07:51:09Z: `git ls-remote` on GitHub lists `candidate/r241-double-chunk-read` at 1e5e358bec4d892a245443dd9cb30934e8b84d2c, and the commit API confirms that sha. No pull request was opened for it — the one-pull-request rule keeps that slot at #14, and GitHub's push hint to open one was ignored deliberately.

**Control banked, mine:** a publish claim is closed only by a read on the **far** store in the same turn — remote-listing plus commit lookup — never by the push command's exit code, and never from a clone whose remote is the source store. This is the same class as the bank-claim rule (a claim is a file list): a push is a state on someone else's server.
