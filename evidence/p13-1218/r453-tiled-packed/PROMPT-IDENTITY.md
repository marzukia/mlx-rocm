# R453b token-level prompt identity

STATUS: ZERO_CARD_COMPLETE.

- Phi4: the tokenizer-only proof produced 978 IDs, matching the pin metadata and arm record. The computed text hash matches the pin's `d28eebde…`; the computed ID hash matches the arm's `959d99f8…`. The independent encoder produced an identical token array, and the array also matches the stored `r149-attention/phi4-prompt.json` IDs exactly.
- Mistral: the tokenizer-only proof produced 1,079 IDs, matching the pin metadata and arm record. The computed text hash matches the pin's `d28eebde…`; the computed ID hash matches the arm's `69095c63…`. The independent encoder produced an identical token array. No separate stored Mistral prompt-ID array was present, so the direct stored-array comparison is `NOT_AVAILABLE`; the independent array comparison and both digest/count checks passed.
- Digest producers: the pin files' `prompt_sha` is produced by `harness/run.py:353` as SHA-256 of the prompt text bytes. The arm records' `prompt_sha256` is produced by `r452_decode_probe.py:245-246` as SHA-256 of the space-joined token IDs. Matching token counts and matching independently computed arrays, rather than equality of those differently produced digest fields, establish the token-level identity.
- Full token arrays and the producer map are preserved in `PROMPT-IDENTITY-PHI4.json` and `PROMPT-IDENTITY-MISTRAL.json`; the tokenizer-only driver is `scripts/r453_token_proof.py`.
