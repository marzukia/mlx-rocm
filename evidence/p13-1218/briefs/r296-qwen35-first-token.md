# R296 — why does qwen35-4b start with a preamble? (leg 1 zero card, leg 2 about 60–90 s)

Ordered by CLOUDY 2026-12-24T03:03Z under RULING-4428. Owner: JIMMY. The operator's question at 03:00Z was "is it fixed or not"; it is not, and this is the route.

## Leg 1 — file work only (zero card), do this first

Read and report, at file:line, what puts text in front of that model's answer:

1. The chat template and any `application` / inference-profile template in that model's directory, and which one our loader selects; quote the field names, not the whole template.
2. The pinned generation settings our run uses for the answer leg (`do_sample`, temperature, and any thinking/reasoning toggle) versus the model's own defaults.
3. The stored answer's first eight tokens `8160, 579, 264, 7047, 1817, 421, 11177, 310` against ours `90700, 8340, 25, 271, 16, 13, 220, 2972` — state in one line what each side begins with, decoded.
4. **One discriminating prediction**, labelled as a prediction: which setting or template field, if changed, moves our first token to the stored answer's first token.

No run, no build, no card. Stop after leg 1 and I rule on the site before leg 2 launches if the read does not already settle it.

## Leg 2 — the reference-side datum (about 60–90 s, one holder, hard stop 150 s)

One run of the **reference engine** on the same model file and the same 1005-token prompt, generating **32 tokens**, printed as raw token ids plus text, with its own build id, model file digest and prompt sha stamped. No timing claim, no percentage, no gate word — this answers "which side is the outlier", not "how fast".

Reads, fixed now: reference first tokens match the **stored** answer → our preamble is a real output divergence on our side (the 12-17 defect order stands, fix site from leg 1); reference first tokens match **ours** → the stored answer was produced under a different template or settings, the pin is the outdated object, and the re-stage is an operator anchor act with tonight's run as its evidence; reference leg dies or its prompt token count is not 1005 → the run answers nothing, name the mismatch, re-run once.

Format note: attempt 1 died at server start after 4 seconds because this llama-server build requires GGUF and rejected `model.safetensors` with `invalid magic characters ... expected 'GGUF'`. Attempt 2 is the one permitted re-run after that death. It serves the pinned `Qwen3.5-4B-Q4_K_M.gguf` reference representation while retaining the original safetensors path and digest as source provenance; the prompt, tokenizer, build id, and generation request remain fixed.
