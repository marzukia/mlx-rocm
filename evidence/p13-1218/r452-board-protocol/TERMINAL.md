# R452 board-protocol terminal

STATUS: R452A_COMPLETE; R452B_COMPLETE; DTYPE_READ_COMPLETE; R450_CANDIDATE_REJECTED_AS_BUILT; NO_PERCENTAGE.

## Ordered work

- R452a completed 12 board-protocol arms in 435 s with rc=0, within the 600 s hard stop. One wheel, board prompt SHA, board generation lengths, five steady repetitions per process, and `PROVEN` dependency provenance were verified on every arm.
- R452b compared all 18 OFF-arm sequences per face with the pinned identity streams. Both faces matched 18 of 18 sequences and 576 of 576 token positions; first mismatch was none. The output-gate eight-token sequences also matched 3 of 3 per face.
- The candidate harness dtype read is zero card and finds float32 operand and output dtypes. `DTYPE-READ.md` names the harness and backend lines and explains why the f16 banner is not this candidate's output dtype. The R450 candidate remains rejected as built pending Cloudy's gate-question review.
- Cloudy's Mistral requirement correction is recorded in `REQUIREMENT-CORRECTIONS.md`; the former 2.7 tok/s provenance and the corrected frozen-pin basis are both named.

## Results

- Phi4 mean paired ON-minus-OFF delta: `+2.8557498683874716 ms/token`; OFF three-SEM threshold `0.024069434473604406 ms/token`; sign agreement and OFF 80-line read pass.
- Mistral mean paired ON-minus-OFF delta: `+0.735664338915876 ms/token`; OFF three-SEM threshold `0.02209479606909403 ms/token`; sign agreement and OFF 80-line read pass.
- The original analyzer's flattened-digest failure is preserved in `R452A-ANALYSIS-ORIGINAL.json`. The corrected mechanical comparison is in `R452A-ANALYSIS.json`; no new branch was added.

## Scope and evidence

- Raw arms and stream-gate references are under `arms/`; scripts are under `scripts/`. `RAW-FILE-LIST.json` records raw sources and scrubbed hashes.
- `MANIFEST.md`, `FILE-COUNT.txt`, and `MD5SUMS` are maintained for this bank. The directory is `r452-board-protocol`, not an ignored `build/` path.
- No PR, merge, answer-key change, frozen-gate change, candidate authorization, or vLLM touch was made. Open PRs remain zero.
