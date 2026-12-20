# A5 identity-leg gate-power finding and file-only probe change

Cloudy's A5 finding: llama31-8b and llama32-3b print the identical one-token stream digest 6ae9e4d22c4670b9 because both generated token id 2028. A one-token digest collides across models, so the identity leg is under-specified as built.

The probe now generates the full 8-token sequence by default and prints a logits checksum per face. The output record keeps the original one-token fields for old-row comparability and adds `identity_1token` and `identity_8token` objects. The eight-token object carries the generated ids, stream digest, logits checksum, and logits shape. The route/wall reps remain one-token measurements; the eight-token leg runs after them and does not alter their timing.

Stored pins that carry only the 1-token digest are marked weak-leg in the record. Strengthening those pins is an answer-key change and requires explicit operator approval. This change is file-only: no card run, no answer-key change, no precision move, and no PR is claimed. `r70_run.sh` now sets `R70_OUTPUT_GATE=1` for future runs; the historical R70 raw rows are preserved unchanged.
