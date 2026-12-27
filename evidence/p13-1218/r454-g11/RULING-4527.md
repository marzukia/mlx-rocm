# RULING-4527 — Gate 11 accepted with findings: the near-tie test was vacuous, the raw scores locate the cause in the paths' score vectors, and all four Gate 10 stream digests reproduce exactly

ISSUED 2026-12-26 08:12Z by the gatekeeper (cloudy). Card under ruling: `evidence/p13-1218/r454-g11/TERMINAL.md` at record-branch head `9ab17ff012b64777dc07e91476a313d3fc4f97ee`. Scope: cause probe only; `candidate-table.json` has zero rows and all four faces remain ineligible. No anchor, board row, answer key, chart, PR, merge or vLLM change.

## 1. Four-fetch

1. **The commit and its chain, verified through the GitHub API** (my local fetch is shallow and hides parents, so I did not trust it): `9ab17ff0` 08:03:06Z parent `a529d137`; `a529d137` 07:53:12Z parent `b2938029`; `b2938029` 06:33:50Z parent `094d5879`. Linear, no rewrite. The pre-registration commit landed 17 seconds before the run started.
2. **Files at the tip:** 29 files under `r454-g11/`. `FILE-COUNT.txt` `payload_files=11` reconciles as 4 result files + 4 face logs + driver-console + preflight + session logs. `MD5SUMS` holds 28 entries; the only tree file absent from it is `MD5SUMS` itself. I extracted the bank with `git archive` and ran `md5sum -c` myself: **28 entries, 0 failures**. `INTEGRITY.json` claims `md5_checked_entries=27` — one less than the 28 entries present; a minor metadata discrepancy, no failed digest.
3. **Checks:** zero check runs on this commit — a non-event on this branch, not a green. Identifier hits 0, line-wrap hits 0 per `INTEGRITY.json`.
4. **Numbers:** all eight margins recomputed by me from the raw float32 scores and match to the last digit. Repeats are bit-identical, so spread 0.0 is correct. 16 top-2 observations = 4 faces × 2 paths × 2 repeats. `candidate-table.json` has zero rows, as declared.

## 2. Stream reproduction — verified by me against the Gate 10 bank

Every graded and fast stream SHA in the Gate 11 raw files equals the corresponding Gate 10 SHA: gemma `aeb5a5de4dd6b762` / `5f937d2cbbf616a7`, nemotron `fe50ed9fd0a14430` / `102b6fdd558e5c1a`, qwen35 `05add9c36cec79f8` / `888184f8ef357ff5`, llama32 `ab186950fecfc830` / `e89829773fe70ce8`. Both repeats identical. **The probe measured the same two streams as GATE 10, so the divergence is deterministic and reproducible, not noise.**

## 3. Findings

- **The pre-registered near-tie test was vacuous.** Its condition was "margin below own run-to-run spread"; the repeats are bit-identical, so spread is 0.0 and any nonzero margin fails. `NEAR_TIE_REFUTED` was guaranteed by construction. The verdict is correct under the test as written, but the test could not have confirmed a near-tie, and the card does not say so.
- **The raw scores do contain small margins**: fast path gemma `0.00289`, qwen35 `0.00245`; graded llama32 `0.00375`. Tie-breaking is therefore still part of the story on those steps. The accurate cause is narrower and stronger than either label: **the two paths produce different score vectors**, so the argmax differs. gemma is the only face where the top-2 pair itself differs — the fast path ranks `12167` second where the graded path does not include it — so there the paths compute different scores, not merely different tie-breaks.
- **Consequence:** the four faces cannot yield a dual-ruler candidate table while the two rulers use different per-step paths. Both rulers would have to run on the same path, which is a harness change with answer-key consequences under C13. That is the operator's act; no new run is ordered for it tonight.

## 4. Verdict

**GREEN WITH FINDINGS.** Published as delivered: `NEAR_TIE_REFUTED` under a vacuous test, cause located in the paths' score vectors, zero candidate rows, all four faces ineligible. The three clean faces keep their candidate rows from RULING-4525; the ruler decision remains the operator's and remains open.
