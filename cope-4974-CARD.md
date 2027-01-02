# Cope-check 4974 — RULING-4974 judgement audit

VERDICT: BROKEN — HOLD remains, but RULING-4974 is not supported as written. Its WEAK label is too weak for two load-bearing source contradictions.

## SOURCES AND SCOPE

Read this run: record `7b56e82155d599b54105bb33b3b4ceaf0299ee05`, `evidence/p13-1218/r4960-erratum4973-review/RULING-4974.md`, parent `c7528351` evidence, raw archive `/home/cloudy/jimmy-erratum4973-review/raw.tar.gz` (MD5 `2a7851919550af01ee4887e754d1b0ed`; SHA256 `4dd8030c220531fdddcda87308802ba997448e0ff65c026b2d8d68b019385de5`), both frozen pins, `scripts/r309_board_finalize.py`, hosted GitHub, `/srv/fleetwork/mlx-rocm.git`, and the attached/current fleet ledger. `GET /fleet/messages` returned an empty list this turn; the two operator msgIds in the brief are the standard, not evidence of a new measurement.

No compile, build, model load, benchmark, or GPU job was run. Raw decode, MTP, and pytest results below are banked raw evidence, not fresh passes. The named product-code, merge, deploy, anchor, gate, answer-key, database, remote-history, and vLLM exclusions were not audited as changes.

## PER ASSERTION

1. **FOLLOWS: YES for the record/path/label; the label itself is rejected here.** `git show --stat 7b56e821` shows the one-file addition, and the file at that record says `VERDICT: WEAK — HOLD remains`. The file's internal reviewed record is `c75283518b9c9bc13a86a4540f88e6123b6a58de`, as it should be for a review of the parent evidence.

2. **FOLLOWS: NO as written.** Direct 4-byte-element comparison of raw `arms/packed-r{1..5}/logits.bin` with `arms/unpacked-r{1..5}/logits.bin` gives, for denominator **5 pairs**, `5/5` pairs with `128256/128256` exact elements and zero unequal elements. Each payload is 513024 bytes = 128256 elements and has SHA256 `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`. The raw `reference/llamacpp-model-f32.bin` has the asserted SHA256 `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`. For **each of the five arm payloads**, the denominator is 128256 elements: exact = **2**, unequal = **128254**, not “differs at 2.” The correct wording is “only 2/128256 exact; 128254/128256 differ.” Controls: arm versus itself = 128256/128256 exact; flipping one word at known-equal index 61339 gives 1/128256 exact and 128255/128256 unequal, with unequal hashes. Thus the external-reference failure follows, but the quoted difference count does not.

3. **FOLLOWS: NO for the unqualified banked-record claim; YES only for the raw archive.** Fresh MD5 reads of raw artifacts give candidate wheel `e14f0ba5be98de041fff43702445239b` and candidate libmlx/core `903a30c12435f2aa9b9bfa124580191a` (rollback core `9478a8a882c2eff0f26eb57a1643d05f`). The terminal and `artifact-manifest.json` use the corrected labels. The raw `erratum4973/validation/...validation.json` has `expected.candidate_wheel_md5=903a30c12435f2aa9b9bfa124580191a`; raw `erratum4973/ab/summary.json` has `expected_wheel_md5=903a30c12435f2aa9b9bfa124580191a`, and its driver prints the same label. However, the banked `evidence/p13-1218/r4960-erratum4973/validation.json` at the reviewed record has `expected.candidate_wheel_md5=e14f0ba5be98de041fff43702445239b`, has no `ab.expected_wheel_md5`, and instead has `ab.expected_libmlx_md5=903a30c12435f2aa9b9bfa124580191a`. Therefore “validation ... still contains 903a” is true of the raw source but false of the banked validation file; the fingerprint correction is incomplete only with that scope made explicit.

4. **FOLLOWS: YES for the banked raw measurements; no fresh execution is claimed.** Frozen AR anchor: Llama-3.2-3B `decode_tok_s=190.5` in `harness/pins/llama-anchors-9070xt-1209.json`. Each raw decode JSON has 10 reps, 9 non-cold steady samples, and `decode_tokens=511`; the denominator for each rate is 511 decode tokens and the percentage denominator is 190.5 tok/s. Packed median `114.61175308552302/190.5*100 = 60.16364991366038%` (reported rounding `60.163650%`); unpacked `114.68696644253359/190.5*100 = 60.20313199083128%` (`60.203132%`). Both are below 80% (threshold 152.4 tok/s). For MTP, each leg has raw denominator **5 processes** (6 legs = 30 processes), and the percentage denominator is the matching frozen MTP anchor: packed k1 `43.49144584633024/169.01*100=25.733060674711698%`; packed k2 `39.86006168625724/175.81*100=22.672238033250235%`; packed k3 `36.80012628170414/183.16*100=20.091792029757666%`; unpacked k1 `43.429400277328874/169.01*100=25.69634949253232%`; unpacked k2 `39.84802488772265/175.81*100=22.665391552086145%`; unpacked k3 `36.81188199336665/183.16*100=20.09821030430588%`. All six are below 80%. A supplemental whole-archive sweep found 15 MTP groups / 105 raw processes, all below 80%; the maximum was packed-candidate k1, `43.5505798853462/169.01*100=25.768049160017895%` with a 5-process denominator. Raw pytest `summary.json` and `exit-codes.jsonl` have denominator **47 rows**: 19 PASS + 2 SKIP + 18 FAIL + 5 TIMEOUT + 1 COLLECTION_ERROR + 2 ERROR = 47. Failures use the non-pass/non-skip denominator: 18+5+1+2 = **26**. `runner_rc=26`, raw runner exit `26`, independent OS wait `26`, and `independent_os_status=true` agree.

5. **FOLLOWS: YES for current readbacks; CANNOT TELL for historical continuity.** Fresh `git ls-remote origin refs/heads/candidate/r242-repeat-control` and `git --git-dir=/srv/fleetwork/mlx-rocm.git rev-parse refs/heads/candidate/r242-repeat-control` both returned `7b56e82155d599b54105bb33b3b4ceaf0299ee05`. The GitHub open-PR API returned exactly one row: PR `#23`, head `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`, state open, merged false. Current refs do not prove the historical word “remains.”

6. **FOLLOWS: YES.** A fresh full `git archive 7b56e821...` extraction completed rc=0; from its `evidence/p13-1218/r4960-erratum4973/` directory, `md5sum -c MD5SUMS` returned rc=0 with **5/5 listed files OK** (denominator: the five lines in `MD5SUMS`). `git diff --check 7b56e821^ 7b56e821` returned rc=0. Applying the nine established identifier patterns in `scripts/r309_board_finalize.py:76-87` to the one-commit diff `7b56e821^..7b56e821` gives **0 hits across 9 patterns** (denominator: one diff, nine patterns), independently supporting the manifest's banked `identifier_hit_count=0`.

## COPES FOUND

- **Wrong denominator / inverted equality:** assertion 2 and RULING-4974 call the reference comparison “differs at 2/128256,” while direct comparison gives 2 exact and 128254 unequal out of 128256 elements.
- **Stale number / provenance scope:** assertion 3 presents the raw stale `903a...` validation fields as though they were the banked validation state; the banked validation file already has wheel `e14f...` and no A/B `expected_wheel_md5` field.
- **Self-graded pass control:** internal `all_gates=true` fields are banked capture/decode/MTP flags, not fresh operator-gate passes. The fresh local targeted test did not execute because pytest is absent; no pass is inferred from the missing dependency.
- **Regression follow-up / footnote:** external-reference, decode, pytest, and the invalid current dequantized control remain explicit stops in the raw terminal; they are not cleared by packed/unpacked equality.
- **Hardware excuse:** no hardware cause is used to clear a failure. The raw HBM failure remains invalid with exit 2 rather than becoming an excuse.
- **Mechanism as measurement:** the current diagnosis says raw bytes establish the mismatch and claims no numerical mechanism; no new causal mechanism is accepted here.
- **Clearing label:** “packed toggle” equality is only an arm-versus-arm result; the external reference gate remains false.
- **Invented gate:** the byte-exact bar is quoted from operator msgId `1588490990111563788`; the 80% comparisons use the brief's threshold and frozen pins. No new gate is invented.
- **Unsourced status:** current hosted/bare refs and open-PR state were freshly read; no historical fast-forward or all-remote delivery claim is inferred from them.
- **Skipped rollback:** not hit. Candidate `c3b59f3e...` versus rollback `def837d...` changes only `harness/f32_logits.py` (5 insertions, 10 deletions). Raw rollback decode, denominator 511 decode tokens and 9 steady samples, gives `148.7516092303476/190.5*100=78.08483424165229%`, still below 80%. Prior packed k3 also recomputes from 5 raw processes to `36.84938060148159/183.16*100=20.118683446976192%`, rounded `20.118683%`, not `20.118684%`.

## REFUTED BY EXAMPLE

The operator's required byte-exact reference exemplar refutes any claim that the candidate is externally exact: the actual full-f32 payload `51f7b002...` has only 2 exact elements and 128254 unequal elements out of 128256 against arm payload `11488eff...`. The known-good rollback exemplar `def837d...` also does not clear the decode bar: 78.08483424165229% of the 190.5 tok/s anchor is below 80%. The frozen pins support HOLD; they do not support a clearing-label or necessity claim.

## THE GAP

- No fresh model, benchmark, GPU, or provisioned pytest run was permitted or performed. The raw measurements and pytest statuses are banked evidence, not newly executed gates.
- Fresh local ruff check and format fail on the pre-existing `evidence/p13-1218/r4960-ruling-4970/audit_ruling_4970.py`; targeted tests stop at `No module named pytest`. No failed or unexecuted gate is converted to a pass.
- Current ref/API readbacks cannot prove the historical fast-forward, the continuous “remains” wording, or delivery on remotes not named in the assertion.
- The raw archive was available locally and its MD5/SHA256 matched the banked raw-archive metadata; no independent download from the archive URL was performed this run.
- The fleet inbox was empty this turn; out-of-band operator messages are not excluded.

## CHEAPEST NEXT TEST

Run the existing frozen-prompt reference runner once, capturing packed, unpacked, and full-f32 raw logits with denominator **128256 elements per payload** and **five independent captures per arm** if the capture protocol is repeated. If packed and unpacked each hash to `11488eff...` and the full-f32 payload also hashes to that value with `128256/128256` exact elements, the external exactness gate can change; if it remains `51f7b002...` or any other hash, HOLD remains. This test does not substitute for the required provisioned pytest run or the decode gate.

## GATES / ENVIRONMENT

gates: ruff check ✗ rc=1 — `/home/cloudy/.local/bin/ruff` 0.17.8; Python 3.13.12; SIM401 at `evidence/p13-1218/r4960-ruling-4970/audit_ruling_4970.py:142:40`; 1 error.
gates: ruff format --check ✗ rc=1 — ruff 0.17.8; final-branch rerun: 1 file would be reformatted, 3736 already formatted (3737 checked); same pre-existing Python file.
gates: targeted tests ✗ rc=1 — `/usr/bin/python3` 3.13.12; `No module named pytest`; 0 tests executed for `tests/test_qwen3_generation.py`.
model_origin: toggle

## DELIVERY

Fresh branch `cope/4974-r4974-judgement-audit`, card `cope-4974-CARD.md`, based directly on `7b56e82155d599b54105bb33b3b4ceaf0299ee05`. Hosted GitHub and `/srv/fleetwork/mlx-rocm.git` readbacks and the run-record card link are required at exit. No merge or deploy.
