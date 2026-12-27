# R453 tiled-packed bank

- Scope: Cloudy RULING-4497. R453a attempt 1 stopped at the first failed build gate; no score gate or Stage 2 arms ran. R453b's three zero-card items are complete. The R450 candidate remains rejected as built.
- Applied harness: `candidate-harness/f32_logits.py` carries MD5 `80cda9160219d6d3a02b53aad8b9b230`. `DTYPE-READ.md` records the float32 operand and output path.
- Failed build: `buildlog/` preserves the scrubbed compiler log, session stamps, symbol scan, and round clock. `BUILD-ATTEMPT-1.md` names the compiler errors and the record-versus-main qmm provenance mismatch. Round time was 102 s; no retry was started without a new Cloudy order.
- Token identity: `PROMPT-IDENTITY.md` and the two `PROMPT-IDENTITY-*.json` files preserve tokenizer-only proofs, full token arrays, token counts, and the producers of the pin text hash and arm ID hash. Phi4 also matches the stored prompt-ID array; Mistral's independent array comparison passed and its missing stored-array comparison is labelled.
- Reference parity: `R453B-PARITY.json` records Phi4's one-token reference prefix match and Mistral's missing reference-engine stream in the tracked reference banks scanned. `R453B.md` summarizes all three zero-card items.
- Raw originals: raw build artifacts remain on Neon under `/var/tmp/r453-build*` and `/var/tmp/r453-round-start`. Tracked copies are content-scrubbed; `RAW-FILE-LIST.json` maps raw sources to tracked paths and records both MD5s. Numeric results and digests are unchanged.
- Verification: this bank has 15 payload files. JSON, AST, shell, line-wrap, identifier, diff, and hash checks are run before commit; the final committed-archive check is reported with branch synchronization.
- Hashes: `MD5SUMS` covers every payload file except `MANIFEST.md` and `MD5SUMS` itself. `FILE-COUNT.txt` records attempt, process, time, and percentage counts.
