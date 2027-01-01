# R4955 reconciliation cope-check — run 4959

VERDICT: HELD

The corrected card and its delivery satisfy the reconciliation order across origin, box, and the bare mirror. This is a reconciliation verdict only: the targeted-test gate is NOT EXECUTED, and no performance pass, merge, deploy, or PR clearance is claimed.

## PER ASSERTION

1. FOLLOWS: YES. Read `7ba75d7745355086238871f4f4b00eadba8a7bd5:cope-4957-CARD.md`; it retains `VERDICT: BROKEN` and adds `CURRENT READ`. `python3 scripts/line_wrap_check.py cope-4957-CARD.md` returned 0 at that head. A deliberate hard-wrapped stdin bad case returned 1. The card says targeted tests did not execute because pytest is missing and claims no targeted-test pass; this audit's `timeout 120 python -m pytest -q python/tests/test_quantized.py` returned 1 with `/usr/bin/python: No module named pytest`.
2. FOLLOWS: YES. Fresh `git ls-remote` reads for origin, box, and `/srv/fleetwork/mlx-rocm.git` each returned candidate/r242-repeat-control `9729a99e8541b8e3f069bead205628e77714b429`, cope/4957-r4955-terminal `7ba75d7745355086238871f4f4b00eadba8a7bd5`, and cope/4958-r4955-reconciliation `4383b0a79c5ff22307f3be96f94e6271066a9b11`. The GitHub PR API returned `open_count=1`, only PR #23, head `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`. Vault plan 1390 also reads `succeeded`, `exit_code=0`, approved by andy, with fast-forward ref updates and matching output.
3. FOLLOWS: YES. Read `/srv/fleetwork/work/4956/.fleetwork/live.json` (`updated_at=2027-01-01T08:10:03Z`, Jimmy session path, null verdict/parse error), the live process list (run-4956 wrapper PID 2688979 and watcher PID 2688992), and `.fleetwork/base_commit` = `def837d62b47c7724a214c6cce86abdec73148cd`. Fleet memory 3373 was fetched as corroboration, not as the sole source; the local run record and processes independently establish active state.
4. FOLLOWS: YES. Downloaded `https://drop.junkyard.sh/r4955-payload`: 45,781,147 bytes, MD5 `671a7c35b00cc1b8cf95fdacf4fabdee`, 1,138 archive entries. Independent result-path counts are windowA=70/70 (`2 arms x 5 rounds x 7 faces`), battery raw=70/70 (`2 x 5 x 7`, summary copies excluded), and MTP=150/150 (`2 x 5 x 3 k x 5 runs`); driver COUNT and FINALIZE rc=0 agree. `out/analysis.json` has neutral=true and empty gains/regressions in both verdict objects, and the terminal card at `9729a99e8541b8e3f069bead205628e77714b429` says NO PERFORMANCE CLAIM. Recomputed battery deltas use `(candidate median-base median)/base median x 100`: gemma-4-e4b `(8461.4428258501-8460.23852005601)/8460.23852005601 x 100 = +0.014234892%`; nemotron-e4b `(8451.589251868427-8462.508408818394)/8462.508408818394 x 100 = -0.129029791%`. Their bar denominators are the same base decode medians; recomputed bars are 0.499586760% and 0.397295537%, respectively, and both streams match. Battery stream is true 7/7 faces. Banked logits are false 14/14 arm-face entries (all 7 faces in both arms); banked prompt is false 2/14 entries, only llama32-3b in both arms (1/7 faces), with the other 12 true. All 17 window-A, battery, and MTP leg deltas were recomputed against their corresponding base medians and are within their base-spread bars.
## COPES FOUND

- Stale number / remote-ref mismatch: resolved by fresh reads; origin, box, and the bare mirror all return the three asserted heads, and plan 1390's exit-0 output agrees.
- Unsourced status: resolved for run 4956 by Jimmy's live record, base-commit file, and live processes; fleet memory 3373 is only corroboration.
- Failed targeted-test gate: not hidden. The card and this audit both report NOT EXECUTED with the missing-pytest result; no targeted-test pass is inferred.

## REFUTED BY EXAMPLE

- `evidence/p13-1218/decode-floor/RULING-4808-run-4948-driver-terminal-adjudication.md` refutes treating completed counts or a neutral raw verdict as a performance pass while banked exactness controls fail; the R4955 payload retains those false banked results.
- Known-good `98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a` to code head `def837d62b47c7724a214c6cce86abdec73148cd` changes only `evidence/p13-1218/r4948/r4948_finalize.py` and `evidence/p13-1218/r4948/test_r4948_finalize.py`. Both frozen pin blob IDs are unchanged at 98c9ffe9, def837d62, and 7ba75d77. The payload driver names base 98c9ffe9 and an evidence-only candidate diff, so the rollback comparison is present rather than skipped.

## THE GAP

Targeted tests remain NOT EXECUTED because the available `/usr/bin/python` has no pytest (`rc=1`). This is a disclosed gate gap, not a pass; no CI wait or self-graded test result is substituted. PR #23 remains the only open PR at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`; no merge, deploy, database edit, history rewrite, anchor change, or vLLM change was made by this audit.

## CHEAPEST NEXT TEST

In an available environment that already provides pytest, run `timeout 120 python -m pytest -q python/tests/test_quantized.py`. Expected: rc=0 with a nonzero collected-test count executes and clears the gate; any test failure or other nonzero rc remains a failure; `No module named pytest` remains NOT EXECUTED. No environment change was made in this audit.

## GATES AND DRY CONTROLS

gates: ruff check ✓ rc=0 (`ruff check harness scripts`; All checks passed!)
gates: ruff format --check ✓ rc=0 (`ruff format --check harness scripts`; 117 files already formatted)
gates: targeted tests ✗ NOT EXECUTED rc=1 (`timeout 120 python -m pytest -q python/tests/test_quantized.py`; /usr/bin/python: No module named pytest)

- DRY ref-map bad case: injecting box candidate `98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a` into an otherwise reconciled map was detected.
- DRY archive bad case: removing `out/cand-r2-bat/raw/nemotron-e4b.json` produced windowA=70, battery=69, MTP=150 and was detected.
- Deliberate line-wrap bad case: hard-wrapped stdin returned rc=1; the corrected card returned rc=0.
