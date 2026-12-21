# R141 anchor-input identity

The raw file `harness/battery/identity_prompt.txt` hashes to `d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc`, exactly matching the anchor `prompt_sha` in `harness/pins/llama-anchors-9070xt-1209.json`.

The application probe's `959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da` value is the SHA-256 of the space-joined 978 token IDs, not the raw text file. The exact ID list is banked at `evidence/p13-1218/r87-attempt1/prompt.json`, and its recomputed hash matches the recorded value.

The original anchor token ID list is not banked. Therefore the evidence proves raw-prompt identity and the application/reference prompt-array identity used in R87, but does not prove byte identity with the original anchor token list. Every percentage must carry this limitation.
