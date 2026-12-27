# R40n projection-carrier inventory

STATUS: NO_CARD_FILE_ONLY; TIP=91a6f8360bc6140d1e559cadf4a445ab9ed4fc27; NO_BUILD_GPU_RUN_PR_MERGE; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.

## Scan method and counts

Method: `git grep -l -F <literal> HEAD -- .` at the record tip. Counts are unique files, not occurrences.

- Tracked-tree counts: 84.45=17, 33.24=18, 19.45=16.
- Evidence-tree counts excluding `GATE-CHANGELOG.md`: 84.45=16, 33.24=18, 19.45=16.
- Reconciliation: the extra tracked-tree 84.45 carrier is `GATE-CHANGELOG.md`; excluding it reproduces Cloudy's 16-file count. The R40L rows quote 84.45 and derived values.

## Carriers

- `84.45`: `GATE-CHANGELOG.md`, `evidence/p11-1218/raw/k8b_server.log`, `evidence/p13-1218/r146-reference/analysis.json`, `evidence/p13-1218/r146-reference/attempt3/analysis.json`, `evidence/p13-1218/r146-reference/attempt3/terminal.md`, `evidence/p13-1218/r146-reference/protocol.md`, `evidence/p13-1218/r146-reference/scripts/r146_analyze.py`, `evidence/p13-1218/r146-reference/terminal.md`, `evidence/p13-1218/r152-reference/scripts/r152_analyze.py`, `evidence/p13-1218/r153-attention/order.md`, `evidence/p13-1218/r40l-reference-excess/analysis.json`, `evidence/p13-1218/r40l-reference-excess/inventory.html`, `evidence/p13-1218/r40l-reference-excess/inventory.md`, `evidence/p13-1218/r51-reference-profile/attempt2/profile-rep0/run.log`, `evidence/p4-1218/p4.out`, `evidence/p8-1218/form-b-patched.out`, `evidence/qa2-1218/s0_server.log`.
- `33.24`: `evidence/p13-1218/r146-reference/analysis.json`, `evidence/p13-1218/r146-reference/attempt2/raw/anchor-form/run.log`, `evidence/p13-1218/r146-reference/attempt3/analysis.json`, `evidence/p13-1218/r146-reference/attempt3/terminal.md`, `evidence/p13-1218/r146-reference/protocol.md`, `evidence/p13-1218/r146-reference/scripts/r146_analyze.py`, `evidence/p13-1218/r146-reference/terminal.md`, `evidence/p13-1218/r150-attention/logs/candidate.log`, `evidence/p13-1218/r152-reference/scripts/r152_analyze.py`, `evidence/p13-1218/r29a1/T244.log`, `evidence/p13-1218/r29a1/session.log`, `evidence/p13-1218/r40l-reference-excess/analysis.json`, `evidence/p13-1218/r40l-reference-excess/inventory.html`, `evidence/p13-1218/r40l-reference-excess/inventory.md`, `evidence/p13-1218/r51-reference-profile/attempt2/profile-rep0/run.log`, `evidence/p13-1218/r89-attempt1/logs/alternative-unprofiled.log`, `evidence/p13-1218/r89-attempt1/raw/alternative-unprofiled/phi4-mini-unprofiled.json`, `evidence/p13-1218/r89-attempt1/results/alternative-unprofiled.json`.
- `19.45`: `evidence/p11-1218/raw/k8a1_server.log`, `evidence/p13-1218/r146-reference/analysis.json`, `evidence/p13-1218/r146-reference/attempt3/analysis.json`, `evidence/p13-1218/r146-reference/attempt3/terminal.md`, `evidence/p13-1218/r146-reference/protocol.md`, `evidence/p13-1218/r146-reference/scripts/r146_analyze.py`, `evidence/p13-1218/r146-reference/terminal.md`, `evidence/p13-1218/r152-reference/raw/anchor-form/run.log`, `evidence/p13-1218/r152-reference/scripts/r152_analyze.py`, `evidence/p13-1218/r33a1/analysis.json`, `evidence/p13-1218/r40l-reference-excess/analysis.json`, `evidence/p13-1218/r40l-reference-excess/inventory.html`, `evidence/p13-1218/r40l-reference-excess/inventory.md`, `evidence/p13-1218/r51-reference-profile/attempt2/plain-rep1/run.log`, `evidence/p13-1218/r85-kernel-adjudication/kernel-adjudication.json`, `evidence/p8-1218/form-b-unpatched.out`.

## PROJECTION_DERIVED figures

- `22.355215999999984`: PROJECTION_DERIVED from `84.45 - 62.09478400000002`. Primary carriers: `evidence/p13-1218/r146-reference/scripts/r146_analyze.py`, `evidence/p13-1218/r146-reference/analysis.json`, `evidence/p13-1218/r40l-reference-excess/analysis.json`, `GATE-CHANGELOG.md`.
- `23.795149000000002`: PROJECTION_DERIVED from `33.24 - 9.444851000000002`. Primary carriers: `evidence/p13-1218/r146-reference/scripts/r146_analyze.py`, `evidence/p13-1218/r146-reference/analysis.json`, `evidence/p13-1218/r40l-reference-excess/analysis.json`, `evidence/p13-1218/r40l-reference-excess/inventory.md`, `GATE-CHANGELOG.md`.
- `4.397365499999999`: PROJECTION_DERIVED from `19.45 - 15.0526345`. Primary carriers: `evidence/p13-1218/r146-reference/scripts/r146_analyze.py`, `evidence/p13-1218/r146-reference/analysis.json`, `evidence/p13-1218/r40l-reference-excess/analysis.json`, `GATE-CHANGELOG.md`.
- `3.5193779128966664`: PROJECTION_DERIVED from `33.24 / 9.444851000000002`. Primary carriers: `evidence/p13-1218/r146-reference/scripts/r146_analyze.py`, `evidence/p13-1218/r146-reference/analysis.json`, `evidence/p13-1218/r40l-reference-excess/analysis.json`.
- `1.2921326163868524`: PROJECTION_DERIVED from `19.45 / 15.0526345`. Primary carriers: `evidence/p13-1218/r146-reference/scripts/r146_analyze.py`, `evidence/p13-1218/r146-reference/analysis.json`, `evidence/p13-1218/r40l-reference-excess/analysis.json`.
- `22.36`: PROJECTION_DERIVED as the rounded form of `22.355215999999984`; carriers are the R146 analysis, R40l report, and `GATE-CHANGELOG.md`.

## Contamination question

- Answer: YES, projection-derived values are present. The `R40L REFERENCE-EXCESS READ` and `R40L RULED + AMENDMENTS` rows in `GATE-CHANGELOG.md` rest on the constants.
- The live R40l ranking in `evidence/p13-1218/r40l-reference-excess/analysis.json`, `inventory.md`, and `inventory.html` also rests on them.
- This inventory names the derived values and primary carrier files; it does not claim that the constants are absent.

No build, card, GPU run, PR, or merge is authorized by this inventory.
