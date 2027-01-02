# R4960 ERRATUM-4973 response terminal

VERDICT: HOLD. The packed toggle and capture gates pass; external reference, 80% decode, and pytest gates do not.

- Record base `92527eb7fcf8a72b262df2eb0adf0254c35aa610`; ERRATUM-4973 source `92527eb7fcf8a72b262df2eb0adf0254c35aa610`; candidate head `c3b59f3e41380f4197f0df079bae2b6d766290e2`; rollback head `def837d62b47c7724a214c6cce86abdec73148cd`.
- ERRATUM-4973 disposition: RULING-4973 is void as written and HOLD remains. Wheel and libmlx labels remain corrected; no gate is cleared by the label correction.
- ERRATUM-4973 exact-element requirement: five packed and five unpacked frozen-prompt captures must show 128256/128256 exact elements and the expected raw hash before the external gate changes.
- Candidate wheel MD5 `e14f0ba5be98de041fff43702445239b`; candidate libmlx/core MD5 `903a30c12435f2aa9b9bfa124580191a`; rollback libmlx/core MD5 `9478a8a882c2eff0f26eb57a1643d05f`.
- Frozen prompt SHA256 `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b`, 1021 tokens.
- Combined raw archive handle `r4960-erratum4973-raw.tar.gz`; MD5 `2a7851919550af01ee4887e754d1b0ed`; SHA256 `4dd8030c220531fdddcda87308802ba997448e0ff65c026b2d8d68b019385de5`.
- ERRATUM-4972 disposition: the wait-for-deviation precondition is withdrawn and HOLD remains. The prior MTP k3 percentage is corrected to 20.118683%; new lever percentages are measured separately.

- ERRATUM-4973 measured captures: 5/5 pairs have 128256/128256 exact elements and 5/5 pairs match the expected raw hash `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; external gate remains false.

## Raw-logits diagnosis

- Arm payload `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; full-f32 reference `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`.
- Arm versus full-f32 reference: exact elements `2/128256`, mean absolute difference `0.013304613530635834`, maximum absolute difference `0.06470155715942383`, same argmax `2028` and matching top five token IDs `True`.
- Base packed `18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035` versus base unpacked `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; candidate packed and unpacked both hash `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`.
- Mixed Q4_1 reference is not like-for-like: arm argmax `2028`, mixed argmax `43813`.
- Current dequantized control remains a preserved failure: exit `2`, valid `False`; no current-code pass is claimed.

## Capture and decode gates

- New A/B: arm gates `True`, banked packed gate `True`, packed/unpacked byte-exact gate `True`, external reference gate `False`.
- New MTP: 30/30 processes, all-gates pass `True`.
- New full decode: 2/2 processes, all-gates pass `True`; 80% AR gate `False`.
- Prior AR and rollback evidence remains preserved: AR 15/15 gates `True`.

## New lever measurements

- Full decode packed: median `114.611753` tok/s, percent of AR anchor `60.163650%`, active after median `9168914656` bytes, peak after median `11608936912` bytes; all gates `True`.
- Full decode unpacked: median `114.686966` tok/s, percent of AR anchor `60.203132%`, active after median `9168914656` bytes, peak after median `11617325520` bytes; all gates `True`.
- MTP packed k=1: median `43.491446` tok/s, percent of banked anchor `25.733061%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP packed k=2: median `39.860062` tok/s, percent of banked anchor `22.672238%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP packed k=3: median `36.800126` tok/s, percent of banked anchor `20.091792%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP unpacked k=1: median `43.429400` tok/s, percent of banked anchor `25.696349%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP unpacked k=2: median `39.848025` tok/s, percent of banked anchor `22.665392%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- MTP unpacked k=3: median `36.811882` tok/s, percent of banked anchor `20.098210%`, draft acceptance `0.000000`, processes `5`, all gates `True`.

## Pytest and controls

- OS-status pytest: tests `47`, counts `{"COLLECTION_ERROR": 1, "ERROR": 2, "FAIL": 18, "PASS": 19, "SKIP": 2, "TIMEOUT": 5}`, runner exit `26`.
- Independent OS wait return `26`; runner-reported exit `26`; independent wait match `True`. Raw logs and the pytest/mlx.core fingerprint are in the raw archive.
- Pre-existing Ruff check and format failures remain at `evidence/p13-1218/r4960-ruling-4970/audit_ruling_4970.py`: SIM401 at line 142 and formatter differences. No control is bypassed.

## Scope

- PR #23 remains unchanged. No merge, deploy, anchor change, history rewrite, or vLLM change is made.
- No numeric performance gain is claimed. The measurements are reported as captured.
