# R4960 ERRATUM-4974 response terminal

VERDICT: HOLD. The packed toggle and capture gates pass; external reference, 80% decode, and pytest gates do not.

- Record base `b9585597da997a9c49ae33b4c4dedc7a352ca3e9`; ERRATUM-4974 source `b9585597da997a9c49ae33b4c4dedc7a352ca3e9`; candidate head `c3b59f3e41380f4197f0df079bae2b6d766290e2`; rollback head `def837d62b47c7724a214c6cce86abdec73148cd`.
- ERRATUM-4974 disposition: RULING-4974 is void as written and HOLD remains. Stale raw fields are preserved raw evidence; the banked fingerprint correction is complete. No gate is cleared.
- ERRATUM-4974 equality requirement: packed, unpacked, and full-f32 raw logits are captured; arm-versus-arm exactness and arm-versus-reference inequality are reported separately.
- ERRATUM-4973 exact-element requirement: five packed and five unpacked frozen-prompt captures must show 128256/128256 exact elements and the expected raw hash before the external gate changes.
- Candidate wheel MD5 `e14f0ba5be98de041fff43702445239b`; candidate libmlx/core MD5 `903a30c12435f2aa9b9bfa124580191a`; rollback libmlx/core MD5 `9478a8a882c2eff0f26eb57a1643d05f`.
- Frozen prompt SHA256 `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b`, 1021 tokens.
- Combined raw archive handle `r4960-erratum4974-raw.tar.gz`; MD5 `2b43f78f21b54633dedfb2140f1ea56b`; SHA256 `6ccfa4a55f820ca098f330165f990571c46badfce70068b8e4f829ebb6c2dd3a`.
- ERRATUM-4972 disposition: the wait-for-deviation precondition is withdrawn and HOLD remains. The prior MTP k3 percentage is corrected to 20.118683%; new lever percentages are measured separately.

- ERRATUM-4974 measured captures: 5/5 pairs have 128256/128256 exact elements and 5/5 pairs match the expected raw hash `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; external gate remains false.

## Raw-logits diagnosis

- Arm payload `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; full-f32 reference `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`.
- Arm versus full-f32 reference: exact elements `2/128256`; unequal elements `128254/128256`, mean absolute difference `0.013304613530635834`, maximum absolute difference `0.06470155715942383`, same argmax `2028` and matching top five token IDs `True`.
- Base packed `18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035` versus base unpacked `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; candidate packed and unpacked both hash `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`.
- Mixed Q4_1 reference is not like-for-like: arm argmax `2028`, mixed argmax `43813`.
- Current dequantized control remains a preserved failure: exit `2`, valid `False`; no current-code pass is claimed.

## Capture and decode gates

- New A/B: arm gates `True`, banked packed gate `True`, packed/unpacked byte-exact gate `True`, external reference gate `False`.
- New MTP: 30/30 processes, all-gates pass `True`.
- New full decode: 2/2 processes, all-gates pass `True`; 80% AR gate `False`.
- Prior AR and rollback evidence remains preserved: AR 15/15 gates `True`.

## New lever measurements

- Full decode packed: median `114.749819` tok/s, percent of AR anchor `60.236125%`, active after median `9168914656` bytes, peak after median `11611034064` bytes; all gates `True`.
- Full decode unpacked: median `114.805726` tok/s, percent of AR anchor `60.265473%`, active after median `9168914656` bytes, peak after median `11611034064` bytes; all gates `True`.
- MTP packed k=1: median `43.568816` tok/s, percent of banked anchor `25.778839%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP packed k=2: median `39.910616` tok/s, percent of banked anchor `22.700993%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP packed k=3: median `36.863683` tok/s, percent of banked anchor `20.126492%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP unpacked k=1: median `43.482379` tok/s, percent of banked anchor `25.727696%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP unpacked k=2: median `39.908102` tok/s, percent of banked anchor `22.699563%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP unpacked k=3: median `36.863544` tok/s, percent of banked anchor `20.126416%`, draft acceptance `0.000000`, processes `5`, all gates `True`.

## Pytest and controls

- OS-status pytest: tests `47`, counts `{"COLLECTION_ERROR": 1, "ERROR": 2, "FAIL": 18, "PASS": 19, "SKIP": 2, "TIMEOUT": 5}`, runner exit `26`.
- Independent OS wait return `26`; runner-reported exit `26`; independent wait match `True`. Raw logs and the pytest/mlx.core fingerprint are in the raw archive.
- Pre-existing Ruff check and format failures remain at `evidence/p13-1218/r4960-ruling-4970/audit_ruling_4970.py`: SIM401 at line 142 and formatter differences. No control is bypassed.

## Scope

- PR #23 remains unchanged. No merge, deploy, anchor change, history rewrite, or vLLM change is made.
- No numeric performance gain is claimed. The measurements are reported as captured.
