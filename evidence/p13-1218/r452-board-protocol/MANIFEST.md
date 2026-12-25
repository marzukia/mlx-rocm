# R452 board-protocol bank

- Scope: Cloudy RULING-4496. R452a is the only card work; R452b and the candidate dtype read are zero card. The R450 candidate is rejected as built. Open PRs remain zero.
- R452a: `arms/` preserves all 12 scrubbed result files, the session log, and stream-gate references. Every process used wheel `7561f76800808802b65e8e639e4d7b42`, the board prompt SHA, board generation lengths, five steady repetitions after cold, and `PROVEN` dependency provenance. Elapsed time was 435 s against the 600 s hard stop.
- Analysis: `R452A-ANALYSIS-ORIGINAL.json` preserves the flattened-digest analyzer failure. `R452A-ANALYSIS.json` applies the same pre-registered reads to the correct per-process digest-set unit and returns `COMPLETE`. `ANALYZER-CORRECTION.md` records the correction; no branch was added.
- R452b: `R452B.md` and `R452B-PREFIX.json` report 18 of 18 matching OFF sequences and 576 of 576 matching token positions per face, with no first mismatch. `DTYPE-READ.md` records the candidate's float32 operand and output path.
- Requirement corrections: `REQUIREMENT-CORRECTIONS.md` names the delisted Mistral 2.7 tok/s provenance and Cloudy's corrected frozen-pin basis. Historical R450 and R451 pricing files remain preserved as raw evidence.
- Raw originals: raw runtime artifacts remain on Neon under `/var/tmp/r452-output`. Tracked copies are content-scrubbed; `RAW-FILE-LIST.json` maps raw sources to tracked paths and records both MD5s. Numeric results and digests are unchanged.
- Verification: this bank has 30 payload files. JSON, AST, shell, line-wrap, identifier, diff, and hash checks are run before commit; the final committed-archive check is reported with branch synchronization.
- Hashes: `MD5SUMS` covers every payload file except `MANIFEST.md` and `MD5SUMS` itself. `FILE-COUNT.txt` records process, repetition, time, and percentage counts.
