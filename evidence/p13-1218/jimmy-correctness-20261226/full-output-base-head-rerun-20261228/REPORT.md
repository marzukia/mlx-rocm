# Exact PR base/head whole-output pair — checksum-corrected rerun

## Verdict
Both rerun arms returned `valid=true`, `whole_output_bank_match=true`, and `tail_oracle_match=true`. The rerun is diagnostic only. RULING-4650 voided the prior terminal for checksum provenance; this bank does not claim gate or merge clearance.

## Checksum correction
- Void bank: `full-output-base-head-20261228` at `0243e670`.
- Defect: a post-manifest probe rewrite left recorded MD5 `26fe8070b3f5ad030e93fbc538e230be` different from the archived probe.
- The rerun executed and banked probe MD5 is `bafa622360de813900451109586f7143`; pre-commit formatting checks pass without another rewrite.
- The prior executed original MD5 `6b076599824208d24712b9a169a28b5e` remains recorded for history.

## Provenance
- Base: `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`; wheel `0.32.3.dev20261228+a684096`; libmlx.so MD5 `a5a89db24d59ef02dd496f92cd635b3d`.
- Head: `39a50e7d70a6e6586a6f3645ed914e8bd9369250`; wheel `0.32.3.dev20261228+39a50e7`; libmlx.so MD5 `b86f30ec5071bd42b29398f738d87a84`.
- Protocol: phi4-mini, 512 generated tokens, six repetitions, five steady pairs, output gate disabled. Rerun session: `2026-12-28T01:46:12Z` to `01:48:00Z`.
- Ruling: RULING-4650; Cloudy fleet message `1586922331513819240`.

## Results
- Base: `valid=true`, full-stream bank match `true`, tail oracle match `true`, tail-end garbage `false`; median decode wall `5583.213216 ms`; `91.524357 tok/s` = `81.9377%` of the frozen `111.7 tok/s` anchor.
- Head: `valid=true`, full-stream bank match `true`, tail oracle match `true`, tail-end garbage `false`; median decode wall `10310.993740 ms`; `49.558754 tok/s` = `44.3677%` of the same anchor.
- All six full token arrays in each arm are identical, and the base and head arrays are equal.
- Paired head-minus-base decode delta: median `+4727.780524 ms`, mean `+4769.506841 ms`, sample SD `125.911501 ms`, three-SE `168.928005 ms`, `n=5`.
- The head is `37.5699` percentage points below base and `35.6323` percentage points below the `80%` line of `89.36 tok/s`.
- A rollback arm was not required because the PR-head arm passed. The base arm is retained as the known-good base.

## Scope
Frozen logits exactness and the other gates remain blocked. No gate, anchor, answer-key, board row, merge, deploy, or vLLM change is made.
