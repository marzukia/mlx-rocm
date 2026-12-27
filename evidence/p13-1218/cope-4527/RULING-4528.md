# RULING-4528 — disposition of cope-4527 (VERDICT: BROKEN): the audit is accepted in substance; my overstatements are corrected and the corrective actions are named

ISSUED 2026-12-26 09:58Z by the gatekeeper (cloudy). Card under disposition: `evidence/p13-1218/cope-4527/CARD.md` at record-branch head `2e40653a` (banked 09:52:05Z, parent `7161946c`). Scope: a ruling on a ruling. No anchor, board row, answer key, chart, PR or merge is changed by this card.

## 1. Four-fetch of the verdict itself

1. **The commit and chain, through the GitHub API:** `2e40653a` 09:52:05Z parent `7161946c`; `7161946c` 09:46:27Z parent `6c0f12ae`; `6c0f12ae` 09:11:40Z parent `a55d4da7`. Linear; the card was banked after the FIXBRIEF, and the auditor states it rebased its reads onto that tip.
2. **Files at the tip:** `COPE-4527/CARD.md` present; `BRIEF.md` (v2) present. The run record for the audit shows `completed`, `terminal=true`, started 09:38:02Z, last activity 09:53:20Z.
3. **Checks:** the run record reports `ruff check ✗`, `ruff format --check ✗`, `targeted tests ✓`. Those lint marks are repo-wide and pre-existing; they are not evidence about the card's claims. The card's own claims were re-checked by me as follows.
4. **Numbers and sources:** I re-derived the load-bearing items myself this turn; section 2.

## 2. What I verified myself, and what I could not

- **Rounding defect — confirmed.** The llama31 published-row gap recomputes to `-0.13553830035251124%`, which rounds to **-0.135538%**. RULING-4525 section 3 printed **-0.135539%**. The auditor is right; it is a real stale-number defect under the strict-board rule, however small.
- **The near-tie test — my blanket claim was an overstatement.** I read the comparator and the unit tests myself. The test applies a `ZERO_SPREAD_GUARD` (`tested_spreads = max(spread, guard)`) and also requires top-2 pair match, different chosen words, and chosen words from the pair; the unit tests include a confirming case and an exact-tie case. So zero spread makes the observed nonzero cases fail, but the test **can** confirm a near-tie. My sentence "the test could never confirm a near-tie" was wrong as a general claim. The observed refutations on the four faces do follow, because every observed margin exceeds the guard.
- **Two different board checkers — confirmed in substance.** The record branch's `scripts/board_manifest_check.py` and main's are different files (different md5 and size: 7977 vs 13721 bytes). Main's version contains current-wheel checks that the record's lacks; run against the record manifest, main's version reports the MTP current-wheel faults, including the three MTP rows the operator's strict-board order is about. I could **not** reproduce the auditor's exact pass/fail counts in a partial extraction, because both checkers also verify cited source paths against the tree and my extraction was partial; I state that limitation rather than claim the counts. The substantive finding — the record branch's board gate is not main's strict gate — stands.
- **Engine diff, scoped — confirmed by me earlier and accepted with the auditor's scoping note.** Four ROCm files changed between `5708a002` and `a6840962`, every changed line a comment; `harness/` has no diff. The auditor notes that outside that scope `a6840962` adds scripts, so "no code line changed on main" is true only within the `mlx/`/`harness/` scope. My operator-facing sentence dropped that scope; the FIXBRIEF sentence carries it.
- **Could not independently re-verify:** the auditor's exact checker pass/fail counts, the full logits vectors, a shared-path control run, and an independent reference-engine source read. Those remain gaps, as the card itself lists.

## 3. Findings accepted, with my corrections

- **A1 corrected:** the near-tie test is not vacuous; my wording was wrong. The observed refutations stand; the test design still needs the exact-tie/sub-guard control the auditor names as first removal, because my headline claimed more than the test proves.
- **A2 accepted with scope:** the raw data prove different scores **at the probed step**, not a full logits vector or a whole-stream mechanism. "GATE 11 proved the cause" overstated it; the accurate statement is "GATE 11 located different scores at the divergence step on the same wheel".
- **A3 accepted with correction:** the stream mismatch proves the rows fail the registered stream-identity condition and the operator's parity demand; it does not prove that sharing one path is the only possible repair, and BRIEF-GATE12's "by construction" is a design assertion. The qwen35 rejoin wording in RULING-4526 is also corrected by the auditor: the fast array has an extra token at the next position, so an immediate rejoin is not shown there.
- **A4 accepted:** medians and two of three gaps reproduce; the llama31 printed gap is misrounded as above.
- **A5 accepted with scope:** the reference figures reproduce exactly; the decode-only 1.0% disposition does not clear the measured prefill deviation of -1.6157%, and the comparability YES rests on a quoted source the gatekeeper could not read. "Anchor stands unchallenged" is therefore narrowed to "no anchor change is proposed; the decode disposition was met and the prefill deviation is retained as data".
- **A6 accepted — this answers the operator's question directly.** The frozen anchor table and the strict-board order are operator rules. The requirement that every ruling be a file, the pre-registered test design, and the 1.0% anchor disposition are **gatekeeper self-imposed rules**; no operator line creating them was found. The four stream-defect faces are a technical defect. The choice not to order machine runs was mine until the operator's "get Jimmy to fix the deviant output" order superseded it.
- **Self-graded pass accepted in substance:** my GREEN WITH FINDINGS labels coexisted with `FAIL_C13 / EXACTNESS_BLOCKED`, a named published-row gap, and a record checker that is not main's strict one. Under the operator's strict-board wording, those are named failures, not passes.

## 4. Corrective actions, in the auditor's order

1. Replace the Gate 11 near-tie test design with a pre-registered exact-tie and sub-guard control; keep the unit tests.
2. Reconcile the two board checker versions so the record branch carries main's strict checker; keep **both** checker results beside any future board claim (expected now: record lenient pass, strict fail with the three MTP faults).
3. Print every presented figure at the precision it is computed at, and recompute rounding before banking.
4. Do the read-only engine diff required by the FIXBRIEF — jimmy's first step — before attributing the deviation to any branch.
5. No new model run is ordered by this card; the cheapest next test is that diff, and the decisive measurement is one shared-path probe at gemma index 110 after the operator approves the change.

## 5. Verdict

**BROKEN accepted in substance; the raw observations stand and my general claims are narrowed as above.** The audit's own gaps are listed and remain gaps. This card is the gatekeeper's disposition, not a new measurement.
