# Exact PR base/head whole-output pair

## Verdict
Both arms returned `valid=true`, `whole_output_bank_match=true`, and `tail_oracle_match=true`. The whole-output control passes as a diagnostic only. GATE0b remains a diagnostic label; no gate or merge clearance is claimed.

## Provenance
- Base: `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`; wheel `0.32.3.dev20261228+a684096`; libmlx.so MD5 `a5a89db24d59ef02dd496f92cd635b3d`.
- Head: `39a50e7d70a6e6586a6f3645ed914e8bd9369250`; wheel `0.32.3.dev20261228+39a50e7`; libmlx.so MD5 `b86f30ec5071bd42b29398f738d87a84`.
- Probe: original MD5 `6b076599824208d24712b9a169a28b5e`; whole-output key MD5 `cd6931d64f13a1136b0acf7607d081f6`.
- Protocol: phi4-mini, 512 generated tokens, six repetitions, five steady pairs, output gate disabled. The banked key and 64-token tail oracle are in `whole-output-key.json`.
- Ruling: RULING-4649 at `01c1166e00b0076668e13d83bd611c6f03ad067e`; Gatekeeper fleet message `1586917982360043560`.

## Results
- Base: `valid=true`, full-stream bank match `true`, tail oracle match `true`, tail-end garbage `false`; median decode wall `5583.501679 ms`.
- Head: `valid=true`, full-stream bank match `true`, tail oracle match `true`, tail-end garbage `false`; median decode wall `10307.611351 ms`.
- All six full token arrays in each arm are identical, and the base and head arrays are equal.
- Paired head-minus-base decode delta: median `+4724.852787 ms`, mean `+4647.196881 ms`, sample SD `197.378500 ms`, three-SE `264.811046 ms`, `n=5`; the absolute delta exceeds the named bar.
- A rollback arm was not required because the PR-head arm passed. The base arm is retained as the known-good base.

## Scope
Frozen logits exactness and the other gates remain blocked. No gate, anchor, answer-key, board row, merge, deploy, or vLLM change is made.
