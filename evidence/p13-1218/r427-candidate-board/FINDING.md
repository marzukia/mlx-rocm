# R427 candidate seven-face board

- Terminal: MOVED. The accepted-board comparison uses each face's median plus or minus three SEMs of its ten steady walls. `llama31-8b`, `qwen35-4b`, and `mistral-7b` are outside their bands; the other four faces are inside. No face was averaged away.
- Candidate: head 88bccd9fb5fd575242236bd992eeb91e15114faf, library MD5 bcef4da3ccaaac8b82aa09d71307c2d0. Attempt 3 ran all seven faces with rc=0 and preserved the accepted-board raw JSONs for reproduction.
- Phi4 invariance PASS: logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 and stream adc48af7fc0a03dc. Every face JSON carries prompt_tokens and a 64-hex prompt_sha256.
- Outside-band deltas: llama31-8b +5.349794402718544 ms, qwen35-4b +2.271503093652427 ms, mistral-7b +3.3807455329224467 ms. Inside-band deltas: phi4-mini +4.499175003729761 ms, gemma-4-e4b +0.38484169635921717 ms, nemotron-e4b +1.6951760044321418 ms, llama32-3b +1.0903461370617151 ms.
- Attempt 1 stopped at the instrument gate before any face ran. Attempt 2 completed all faces but returned rc=1 because the phi4 output gate raised NumPy NameError. Attempt 3 fixed the import and completed the full board. All attempts and tool copies are preserved.
- Cloudy re-pricing is required before any board claim or PR head move. See BAND-CHECK.json for every accepted median, SEM, band, current median, delta, prompt digest, and wheel digest.
