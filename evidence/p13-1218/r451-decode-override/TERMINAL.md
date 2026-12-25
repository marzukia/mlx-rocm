# R451 decode-override terminal

STATUS: R451A_COMPLETE; R451B_COMPLETE; R450_CANDIDATE_PARKED; DRY_NEGATIVE_CLOSED; NO_PERCENTAGE.

## Ordered work

- R451b was completed as a zero-card engine-path read before any R451a wall arm. `R451B.md`, `ENGINE-PRICING.json`, and `ENGINE-SOURCE-QUOTES.txt` name the packed engine projection at M=1 and price the banked rows with their provenance.
- R451a completed 12 same-wheel override arms in 110 s after the preserved 8 s instrument-stopped attempt. Total R451a round time was 118 s, within the 600 s hard stop. All 12 result files are present; every process has five steady repetitions and `PROVEN` dependency provenance.
- The R450 candidate is parked. The output-gate question is held for the operator. Nothing is rejected or authorized by this terminal, and no engine build, PR, merge, answer-key change, frozen-gate change, or vLLM touch was made.

## Results

- Phi4 mean paired ON-minus-OFF delta: `+2.756120772251199 ms/step`; OFF between-process SEM `0.01287905398194788 ms/step`; three-SEM threshold `0.03863716194584364 ms/step`; three of three pair signs agree.
- Mistral mean paired ON-minus-OFF delta: `+0.7444429136211834 ms/step`; OFF between-process SEM `0.0414597427379174 ms/step`; three-SEM threshold `0.1243792282137522 ms/step`; three of three pair signs agree.
- Output-gate streams matched in all pairs on both faces; score hashes did not match in any pair. `R451A.md` carries the mean decode rates and the diagnostic interpretation without a percentage claim.

## Bank repair and closed negative

- The R450 evidence subdirectory `build/` was renamed to `buildlog/` at the source because `.gitignore`'s `build/` rule excluded the files from the commit. `MD5SUMS`, `RAW-FILE-LIST.json`, the manifest, and the analyzer were updated. The working-tree R450 manifest verifies 31 OK and 0 FAILED.
- Cloudy accepted the DRY rc=134 root read as a built negative for the graph-capture lever in the decode region. No further capture card was run. The negative bank remains at `r450-decode-matrix-read/dry-abort/`.

## Evidence

- R451a raw attempts: `attempt1/` and `attempt2/`. R451a analysis: `R451A-ANALYSIS.json`. R451b pricing: `R451B.md` and `ENGINE-PRICING.json`.
- `RAW-FILE-LIST.json` records raw sources, raw MD5s, scrubbed MD5s, and the content-scrub regime. `MANIFEST.md`, `FILE-COUNT.txt`, and `MD5SUMS` are maintained for this bank.
