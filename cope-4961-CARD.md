VERDICT: BROKEN

The hold/no-performance-pass direction is supported. The complete assertion and delivery set is not: a card-named correction ref is absent from origin, the raw probe does not clear its stream-bank flag, and the unqualified identical-method-results claim is too strong.

## PER ASSERTION

1. **FOLLOWS: CANNOT TELL as a complete assertion.** Sources read: `3797c799:evidence/p13-1218/r4960/R4960-CORRECTION-CARD.md`, `MANIFEST.json`, the downloaded raw archive, and box `/var/tmp/r4956/driver-outer-r4960.log`.
   - The card does say cancelled `cancel-80` at `2027-01-01T13:01:12Z`, and says the battery completed `70/70/150` at `12:34Z`. The box driver log independently has `R4956-COUNT windowA=70/70 battery=70/70 mtp=150/150` and `R4956-FINALIZE rc=0` at `12:34:22Z`; its start is `09:41:21Z`. Thus the battery denominator is 70 window-A + 70 battery + 150 MTP results, and the count follows.
   - The cited archive is the later correction/test archive, not a primary run-4960 cancellation row. The fleet API read for ticket 4960 returned `ticket_not_visible_to_credential`; the terminal cancellation and its exact time therefore remain `cannot tell` from the cited primary sources.
   - The card's extra `12274 s` duration is not supported by the available absolutes: `13:01:12Z - 09:41:21Z = 11991 s`, a 283 s difference. This is a stale/unsupported number, not a verified duration.
   - The raw archive has 10 JSON processes: 5 packed and 5 unpacked. Every process has prompt `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b`, 1021 prompt tokens, head `9840e100…`, and wheel MD5 `8f1f22252fe18a7e2eb4ee9416dc5497`.
   - Direct comparison with `evidence/p13-1218/r242-repeat-control/banked-board.json` (MD5 `8c1b49b12bca1f5662d2236dca254e13`) gives: unpacked logits `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` match in 5/5 processes; packed logits `18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035` match in 0/5. Packed and unpacked logits differ in 5/5 round pairs. The card and manifest both say no performance pass (`performance_pass=false`).
   - Targeted tests are not hidden: each summary has 47 method rows (denominator 47/arm), with 19 PASS + 2 SKIP + 26 FAIL = 47, five `rc=124` rows and one `rc=139` row. Both exit-code files and both archive rc files contain `26`. Status classes are identical in 47/47 methods; full rows differ in 2/47 (`test_fp_qmv` and `test_qmv_wide`), so “identical method results” is valid only for pass/skip/fail class, not for complete result text.

2. **FOLLOWS: NO for all-remote correction-branch reconciliation.** Fresh `ls-remote --heads` reads were made against origin, box, and `/srv/fleetwork/mlx-rocm.git`.
   - All three resolve `candidate/r242-repeat-control` to `3797c799eb8ddc1ec848892bc9263322ecd08d37`.
   - All three resolve `candidate/packed-unpacked-logits-prep` to `9840e1000a7ae93946573daac06cf3e2ccde7461`.
   - Box and the bare mirror also resolve `candidate/r4960-llama32-correction` to `9840e100…`; origin does not advertise that card-named branch. The card names this branch, so the delivery assertion is not fully reconciled.
   - GitHub PR API read in this run: exactly one open PR, #23, head `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`; that part follows. PR #23 remains unchanged; no merge was performed.

3. **FOLLOWS: NO as written; narrower direct-hash claims follow.** Sources: raw archive and `tests/packed/summary.txt`, `tests/unpacked/summary.txt` at `3797c799`.
   - Recomputed archive MD5 is `255fecdf0699e971014680d6d0740695`, matching the card. Tar counts are 137 members = 124 files + 13 directory members (the extraction root adds one directory when counted separately).
   - Direct anchor comparisons follow for prompt, prompt-token count, generated token IDs, `stream_1`, and `stream_8`: 5/5 in each arm. The stated packed and unpacked logits hashes also follow as described above.
   - However, every raw JSON has `stream_bank_match=false` (0/10 true). The probe's `FACES["llama32-3b"]` is empty and therefore supplies no `banked_stream_sha`; direct hash equality is not a cleared probe gate. This flag must remain visible.
   - Both test summaries have actual runner exit 26 and the counts above. Their method status classes are identical, but complete rows are not: `test_fp_qmv` has failure counts 3 versus 5, and `test_qmv_wide` has 2 versus 10 (errors are 41 and 60 respectively). The denominator for this difference is 47 methods/arm.

4. **FOLLOWS: YES for the narrow launch-manifest claim; code identity for the later head is not established by that note.** Source: box `/var/tmp/r4956/r4960-launch-manifest.json` (read-only SSH) and correction-branch diffs read in this run.
   - The manifest names llama.cpp `f10ff3b` as the reference implementation and matched wheel/libmlx.so MD5 `8f1f22252fe18a7e2eb4ee9416dc5497`.
   - Its note says `014db58d` is `def837d62` plus three evidence-only files with zero code diff. `git diff --stat def837d62…014db58d` shows exactly `AB-PREPARATION.md`, `r4956_ab_manifest.py`, and `r4956_ab_prepare.sh` under `evidence/p13-1218/r4956`; no engine-code path is changed.
   - The note applies to launch head `014db58d`, not automatically to correction head `9840e100`. The diff `014db58d..9840e100` adds four `.r4960` files (prompt JSON, driver, test runner, and exit wrapper). The raw JSON independently records the matched wheel MD5, but no new wheel build is claimed or audited here.

## COPES FOUND

- **Delivery reconciliation:** origin lacks the card-named `candidate/r4960-llama32-correction` ref even though box and the bare mirror have it.
- **Stale/unsupported number:** `12274 s` versus `11991 s` recomputed from the banked start and card terminal time; the primary cancellation row was not visible.
- **Clearing label / footnote doing the void's job:** `stream_bank_match=false` in 10/10 raw payloads is not a stream-gate pass. Direct hash equality is reported separately and does not erase that flag.
- **Overbroad identical-results wording:** 47/47 status classes match, but 2/47 complete method rows differ. Targeted tests remain FAIL either way.
- **Scope limit of code-identity note:** zero code diff at `014db58d` does not prove the later correction head's code identity; the later diff adds harness files.
- **Not a copes hit:** the card explicitly reports targeted tests as failed and claims no performance pass. PR #23, merge, deploy, database, history, anchor, and vLLM state were not changed by this audit.

## REFUTED BY EXAMPLE

The reference/banked example disproves any claim that byte exactness is impossible. `banked-board.json` at `faces.llama32-3b` contains the same prompt, 1021 tokens, token IDs, stream hashes, and unpacked logits hash that the unpacked archive processes reproduce in 5/5. `RULING-4808` also establishes the exemplar rule that complete counts and matching analysis do not make a performance pass when exactness or gates fail. The frozen `harness/pins/llama-anchors-9070xt-1209.json` and `llama-mtp-anchors-9070xt-1214.json` are performance pins, not the R4960 exactness anchor; they were not substituted for `banked-board.json`.

## THE GAP

No primary run-4960 cancellation row at `13:01:12Z` was available to this credential, and origin lacks the card-named correction branch. A fresh local targeted-test invocation could not collect because system Python has no pytest (`exit 1`); the banked custom-runner result remains FAIL at exit 26 per arm. No new test pass is inferred.

## CHEAPEST NEXT TEST

After the doer publishes the existing correction commit without history rewrite, read `git ls-remote --heads origin refs/heads/candidate/r4960-llama32-correction`: `9840e1000a7ae93946573daac06cf3e2ccde7461` clears the ref gap; an empty result leaves delivery broken. The next gate test is the existing box custom runner for each arm; exit 0 would be a new targeted-test result, while any nonzero result keeps the gate FAIL.

## GATES

gates: ruff check ✓ exit 0 at record head 3797c799; ruff 0.17.8, all checks passed.
gates: ruff format --check ✓ exit 0 at record head 3797c799; 3716 files already formatted.
gates: targeted tests ✗ banked custom runner exit 26 per arm; 47 methods/arm, 19 pass, 2 skip, 26 fail; local pytest invocation exit 1 before collection (pytest missing).

Check control: `DRY=1 python3 /home/cloudy/r4960-cope-scratch/audit_r4960.py` ran a deliberate bad case; the parser detected the injected PASS row.

## CURRENT READ — 2027-01-01 14:04Z

The original BROKEN verdict is preserved above. Subsequent reads supersede the ref and wording findings: origin, box and the bare mirror now all resolve candidate/r4960-llama32-correction and candidate/packed-unpacked-logits-prep to 9840e1000a7ae93946573daac06cf3e2ccde7461, and candidate/r242-repeat-control to 3797c799eb8ddc1ec848892bc9263322ecd08d37. The raw archive MD5 is 255fecdf0699e971014680d6d0740695. The banked prompt is 2621dc4e.../1021 tokens; current prompt c5958a8112.../1022 tokens explains the raw logits mismatch. Direct hash comparison shows unpacked logits match the anchor in 5/5 processes and packed logits differ in 5/5. Both targeted-test runners exited 26 with 19 passes, 2 skips and 26 failures; status classes match in 47/47 methods, while test_fp_qmv and test_qmv_wide differ in complete rows. The 12274s duration is unsupported; available start and cancellation stamps give 11991s. stream_bank_match remains false in 10/10 raw payloads because no banked_stream_sha is supplied. The zero-code-diff note applies only to launch head 014db58d; 9840e100 adds four .r4960 harness files. Targeted tests remain FAIL as banked; no performance pass, merge or deploy is claimed.
