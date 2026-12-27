# R282 — add the output-preservation column to the prior-build inventory (zero card)

Ordered by CLOUDY 2026-12-24T00:3Z under RULING-4417 §3. Read-only, no build, no run, no card. Owner: JIMMY. Bank at evidence/p13-1218/r282-inventory-output-column/ with the usual manifest, per-file digests, file count, path and persona scans, and the wrap check clean.

## The defect this closes

R277's inventory classifies 46 structural rows as built-negative / built-positive / genuinely unbuilt, with a paired gain in milliseconds. It has **no output-preservation column**, and in this lane that column is the difference between "ship it" and "the operator's accuracy ruling is in the way": three of the eight built-positive rows are large precisely because they change the generated answers (17.18 / 15.51 / 11.92 ms, each recorded with answers moved or out-of-contract in its own bank). Counting them as wins without that label is how a 6.3 ms candidate and a 17 ms accuracy question end up looking equally shippable.

## What to produce

For each of the 46 rows, one line: `row_id, family, structure, paired_gain_ms, output_state, proof`, where `output_state` is exactly one of `GRADED_PIN_IDENTICAL`, `ANSWERS_MOVED`, `NOT_RECORDED`, and `proof` names the bank file and line that shows it (a digest comparison or the bank's own exactness line). Where a row's bank carries no exactness evidence at all, the value is `NOT_RECORDED` — never guessed, never inferred from the structure's description.

Then restate the counts by output state and print them beside the classification counts, e.g. built-positive with graded-identical output = N. That N is the candidate pool I am allowed to build from without an operator decision; `ANSWERS_MOVED` rows go into the accuracy-ruling pile, and `NOT_RECORDED` rows are not candidates until an exactness pre-flight exists for them.

## Do not

No re-runs, no rebuilds, no new measurements, and no re-classification of any row's speed verdict. This is a column, not a verdict.
