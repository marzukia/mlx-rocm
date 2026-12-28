# Exact PR base/head whole-output pair — final checksum-corrected rerun

## Verdict
Both final arms returned `valid=true`, `whole_output_bank_match=true`, and `tail_oracle_match=true`. The final rerun is diagnostic only. Earlier terminals remain preserved as void or superseded evidence; no gate or merge clearance is claimed.

## Checksum and lint correction
- Void bank: `full-output-base-head-20261228` at `0243e670`; its recorded probe MD5 did not match the archived probe.
- The final probe was lint-cleaned and then executed without another rewrite. Its executed and banked MD5 is `633eafc1d1148bc95770619391c43b7a`.
- Prior probe hashes `bafa622360de813900451109586f7143`, `26fe8070b3f5ad030e93fbc538e230be`, and `6b076599824208d24712b9a169a28b5e` remain recorded for history.
- Pre-commit, Ruff check, and Ruff format checks pass on the changed Python files.

## Provenance
- Base: `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`; wheel `0.32.3.dev20261228+a684096`; libmlx.so MD5 `a5a89db24d59ef02dd496f92cd635b3d`.
- Head: `39a50e7d70a6e6586a6f3645ed914e8bd9369250`; wheel `0.32.3.dev20261228+39a50e7`; libmlx.so MD5 `b86f30ec5071bd42b29398f738d87a84`.
- Protocol: phi4-mini, 512 generated tokens, six repetitions, five steady pairs, output gate disabled. Final session: `2026-12-28T01:54:04Z` to `01:55:52Z`.
- Ruling: RULING-4650; Gatekeeper fleet message `1586922331513819240`.

## Results
- Base: `valid=true`, full-stream bank match `true`, tail oracle match `true`, tail-end garbage `false`; median decode wall `5583.279842 ms`; `91.523265 tok/s` = `81.9367%` of the frozen `111.7 tok/s` anchor.
- Head: `valid=true`, full-stream bank match `true`, tail oracle match `true`, tail-end garbage `false`; median decode wall `10346.766029 ms`; `49.387412 tok/s` = `44.2143%` of the same anchor.
- All six full token arrays in each arm are identical, and the base and head arrays are equal.
- Paired head-minus-base decode delta: median `+4763.486187 ms`, mean `+4723.955973 ms`, sample SD `117.011270 ms`, three-SE `156.987092 ms`, `n=5`.
- The head is `37.7223` percentage points below base and `35.7857` percentage points below the `80%` line of `89.36 tok/s`.
- A rollback arm was not required because the PR-head arm passed. The base arm is retained as the known-good base.

## Scope
Frozen logits exactness and the other gates remain blocked. No gate, anchor, answer-key, board row, merge, deploy, or vLLM change is made.
