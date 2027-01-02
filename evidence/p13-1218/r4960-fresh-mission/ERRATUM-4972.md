# ERRATUM-4972 — cope audit adjudication

VERDICT: BROKEN for the wait-for-operator-deviation judgement. The HOLD direction remains.

Source: `cope-4971-CARD.md` at `c2b5638905b775c22f3a89dd3636affddce08677`; hosted and bare-mirror branch readbacks match. Card SHA256: `62e050f47f3cc43998eb1b69c1d25da35ec1d45e513c9c5379f5655a8620b52f`.

## Corrections

- Withdraw the invented operator-deviation precondition. Operator msgId `1588490990111563788` says “Stop blocking it on me, there is nothing to discuss” and “Deviations are not accepted, it must be byte exact.” MsgId `1588491301027057756` requests the standing-instruction rephrase. No later deviation is present in the banked order artifact.
- Correct the MTP k3 percentage: `36.849381 / 183.16 * 100 = 20.1186836646%`, rounded to `20.118684%`, not `20.118683%`. The face remains below 80%.
- The fresh terminal remains a scrubbed summary. Fresh raw payload, wheel, library, model, and OS-wait provenance is not independently reproduced; no gate is cleared by this erratum.

## Gate status

- Ruff check: FAIL, SIM401 at `evidence/p13-1218/r4960-ruling-4970/audit_ruling_4970.py:142`.
- Ruff format check: FAIL, same pre-existing file.
- Targeted pytest: NOT EXECUTED; the environment lacks pytest and `mlx.core`.

## Required next work

The doer must diagnose raw-logit exactness against the reference and execute targeted tests in a provisioned pytest environment, then continue the decode lever. No merge or deploy until the decode and exactness gates pass.
