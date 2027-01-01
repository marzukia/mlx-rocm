# R4960 fresh decode and rollback terminal

VERDICT: HOLD. Capture gates pass. External reference exactness fails.

- Candidate branch `candidate/r4960-known-good-minimal`, head `c3b59f3e41380f4197f0df079bae2b6d766290e2`.
- Rollback head `def837d62b47c7724a214c6cce86abdec73148cd`.
- Candidate wheel MD5 `903a30c12435f2aa9b9bfa124580191a`; rollback wheel MD5 `9478a8a882c2eff0f26eb57a1643d05f`.
- Frozen prompt SHA256 `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b`, 1021 tokens.

## Capture gates

- Fresh A/B verdict `HOLD`; packed banked gate `True`; packed/unpacked byte-exact gate `True`; external reference gate `False`.
- AR captures: 15/15 processes, all-gates pass `True`.
- MTP captures: 45/45 processes, all-gates pass `True`.
- Full decode captures: 3/3 processes, all-gates pass `True`; one process per arm with ten reps and nine steady reps.
- Corrected reference: raw exit `0`, prompt bytes exact `True`, token IDs exact `True`, prompt tokens `1021`, logits SHA256 `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`.
- External reference gate: `False`. Arm payload SHA256 `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; reference payload SHA256 `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`.
- Preserved failed reference attempt `command_substitution`: prompt tokens `1020`, logits SHA256 `a87715055d26f990faa1197a6cda830d181f60912713884dc738f869e1e791b1`.
- Preserved failed reference attempt `file_option`: prompt tokens `1021`, logits SHA256 `fd2261e16cccf469d56077dc7c2bb585f792a53d58f60835de542511099a5db1`.

## Measurements

- AR packed-candidate: median of process medians `112.89` ms; processes `5`; all gates `True`.
- AR rollback-base: median of process medians `111.93` ms; processes `5`; all gates `True`.
- AR unpacked-candidate: median of process medians `113.21` ms; processes `5`; all gates `True`.
- Full decode packed-candidate: median `114.63` tok/s, active after median `9168914656` bytes, peak after median `11587731880` bytes, weight file `1807496278` bytes; all gates `True`.
- Full decode rollback-base: median `148.75` tok/s, active after median `7642155232` bytes, peak after median `10060972456` bytes, weight file `1807496278` bytes; all gates `True`.
- Full decode unpacked-candidate: median `114.83` tok/s, active after median `9168914656` bytes, peak after median `11611034064` bytes, weight file `1807496278` bytes; all gates `True`.
- MTP packed-candidate k=1: median `43.55` tok/s, draft acceptance `0.00`, processes `5`, all gates `True`.
- MTP packed-candidate k=2: median `39.93` tok/s, draft acceptance `0.00`, processes `5`, all gates `True`.
- MTP packed-candidate k=3: median `36.85` tok/s, draft acceptance `0.00`, processes `5`, all gates `True`.
- MTP rollback-base k=1: median `43.52` tok/s, draft acceptance `0.00`, processes `5`, all gates `True`.
- MTP rollback-base k=2: median `39.90` tok/s, draft acceptance `0.00`, processes `5`, all gates `True`.
- MTP rollback-base k=3: median `36.84` tok/s, draft acceptance `0.00`, processes `5`, all gates `True`.
- MTP unpacked-candidate k=1: median `43.52` tok/s, draft acceptance `0.00`, processes `5`, all gates `True`.
- MTP unpacked-candidate k=2: median `39.90` tok/s, draft acceptance `0.00`, processes `5`, all gates `True`.
- MTP unpacked-candidate k=3: median `36.80` tok/s, draft acceptance `0.00`, processes `5`, all gates `True`.

## OS-status pytest

- Tests `47`; counts `{"COLLECTION_ERROR": 1, "ERROR": 2, "FAIL": 18, "PASS": 19, "SKIP": 2, "TIMEOUT": 5}`; runner exit `26`.
- Independent OS wait return `26`; runner-reported exit `26`; independent wait match `True`.
- Pytest fingerprint: code head `c3b59f3e41380f4197f0df079bae2b6d766290e2`, wheel MD5 `903a30c12435f2aa9b9bfa124580191a`, pytest `9.2.0`.

## Scope

- PR #23 remains unchanged. No merge, deploy, anchor change, history rewrite, or vLLM change is made.
- No numeric performance gain is claimed. The measurements are reported as captured.
