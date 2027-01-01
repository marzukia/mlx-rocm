VERDICT: HELD

All four assertions re-derived from sources read in this run. This audits the reconciliation record; it is not a byte-exact product pass or a performance pass. The packed arm, stream-bank flag, and targeted tests remain not exact and FAIL as banked.

## PER ASSERTION

1. FOLLOWS: YES. Sources: `1cc49a35719eb58ee64b55fff6f2693e5efea172:cope-4961-CARD.md`, `scripts/line_wrap_check.py`, and `3797c799eb8ddc1ec848892bc9263322ecd08d37:evidence/p13-1218/r4960/`. The shared detector exited 0. The original `VERDICT: BROKEN` and CURRENT READ errata are present. Each arm has 47 method rows: 19 PASS + 2 SKIP + 26 FAIL = 47/arm; both exit-code files contain 26. Status classes differ in 0/47 rows; complete rows differ in 2/47 rows, `test_fp_qmv` and `test_qmv_wide`. `performance_pass=false`; no performance pass is claimed.
2. FOLLOWS: YES. Sources: fresh `git ls-remote --heads` against origin, box, and `/srv/fleetwork/mlx-rocm.git`, plus the GitHub open-PR API. All 12/12 named branch-ref reads match: `candidate/r242-repeat-control` is `3797c799eb8ddc1ec848892bc9263322ecd08d37`; `candidate/r4960-llama32-correction` and `candidate/packed-unpacked-logits-prep` are `9840e1000a7ae93946573daac06cf3e2ccde7461`; `cope/4962-r4960-reconciliation` is `1cc49a35719eb58ee64b55fff6f2693e5efea172`. The API returned one open PR, #23, head `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`; `refs/pull/23/head` agrees.
3. FOLLOWS: YES. Sources: local and box raw archive, ten JSON payloads and `MANIFEST.json` at `3797c799…`, the frozen `banked-board.json` anchor, `r115_probe.py` at `9840e100…`, the run-4956 payload, the outer driver log, and `GET /api/fleet/runs/4960`. Archive MD5 is `255fecdf0699e971014680d6d0740695`. The banked prompt `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b` has 1021 tokens in 10/10 payloads. The separate run-4956 payload has `c5958a81121631936b5e517e747e4cc6ee2e52e4d2ebdd288031ea7a936ba9e4`, 1022 tokens, and head `def837d62…`; it is not a measurement of this archive's packed difference. Unpacked logits `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` match the anchor in 5/5 processes; packed logits `18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035` match in 0/5. `stream_bank_match=false` and no `banked_stream_sha` key occur in 10/10 payloads; the probe has `"llama32-3b": {}` and uses `FACES[face].get("banked_stream_sha")`. The available stamps give 11991 s (`13:01:12Z - 09:41:21Z`), not the unsupported 12274 s. The fleet API returns `ticket_not_visible_to_credential` for run 4960.
4. FOLLOWS: YES. Sources: `/var/tmp/r4956/r4960-launch-manifest.json` read from box, `git show --stat` for `014db58d` and `9840e100`, and the launch/correction diff name lists. The manifest names llama.cpp `f10ff3b` and wheel/libmlx.so MD5 `8f1f22252fe18a7e2eb4ee9416dc5497`. Its zero-code-diff note names launch head `014db58db0a5f6a09f41905e1b43116f18d16023`; that diff adds three evidence-only files. The launch-to-correction diff adds exactly four `.r4960` harness files.

## COPES FOUND

No load-bearing assertion is contradicted. The erratum still explicitly retains these evidence deviations: stale/unsupported `12274 s` versus recomputed `11991 s`; footnote doing the void's job because `stream_bank_match=false` in 10/10 payloads and packed anchor matches in 0/5; mechanism story separated from measurement because the 1022-token prompt belongs to run 4956; overbroad identical-results wording avoided by reporting 47/47 status-class equality but 2/47 complete-row differences; and the zero-code-diff note scoped to `014db58d`, not `9840e100`.

## REFUTED BY EXAMPLE

The frozen `evidence/p13-1218/r242-repeat-control/banked-board.json` anchor at `faces.llama32-3b` supplies the same prompt, token count, and unpacked logits hash reproduced in 5/5 unpacked processes. This refutes any claim that unpacked byte equality is impossible. The launch manifest separately names llama.cpp `f10ff3b` as the reference implementation; no frozen performance pin is substituted for the exactness anchor.

## THE GAP

No primary run-4960 cancellation row at `13:01:12Z` was visible to this credential, and the actual cause of the packed-logits difference remains unmeasured. Fresh local targeted tests cannot collect because the system Python lacks pytest; the banked targeted result remains FAIL at exit 26 per arm. No fresh targeted-test or performance pass is claimed.

## CHEAPEST NEXT TEST

Run the existing packed and unpacked custom runners with the frozen prompt and a supplied banked stream hash. Require both runner exits to be 0 and every byte-exact field, including `stream_bank_match`, to pass; any nonzero exit or false field keeps the hold. The expected current failure is packed exit 26 and `stream_bank_match=false`.

## GATES

gates: ruff check ✓ exit 0; All checks passed!
gates: ruff format --check ✓ exit 0; 3717 files already formatted.
gates: targeted tests ✗ packed and unpacked local invocations each exited 1 before collection (`No module named pytest`), 47 frozen node IDs/arm; banked custom runners remain exit 26 per arm with 19 PASS + 2 SKIP + 26 FAIL = 47/arm.

## SCOPE

Read-only evidence audit. No compile, build, model load, benchmark, vLLM change, PR, merge, deploy, database edit, history rewrite, or push to main was performed. Box was not pushed. The verdict card is banked on a fresh cope branch off `1cc49a35719eb58ee64b55fff6f2693e5efea172`; hosted and bare-mirror push readbacks are required before exit.
