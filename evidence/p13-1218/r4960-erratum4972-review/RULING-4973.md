# RULING-4973 — ERRATUM-4972 response review

VERDICT: WEAK — HOLD remains. The raw evidence supports the hold, but the candidate wheel fingerprint is mislabeled and the hosted delivery was initially behind the mirror.

Sources: record `23a3ae26e9c948413c8255c9ca4538871e1b511e`, raw archive `r4960-erratum4972-raw.tar.gz` with MD5 `5bdc4d962978aeb1f0374404ccb39a36` and SHA256 `1eeee34e158675cebc3a85e1688432bdd5914677c52ef88e698089d4d63fd665`, and the banked manifests in `evidence/p13-1218/r4960-erratum4972/`.

## Findings

- The archive SHA256 matches the manifest. A fresh git-archive extraction of the record tip passes all five banked MD5 checks. The commit diff has zero identifier hits; the line-wrap check passes.
- The terminal and validation call `903a30c12435f2aa9b9bfa124580191a` the candidate wheel MD5. The actual wheel MD5 is `e14f0ba5be98de041fff43702445239b`; `903a30c12435f2aa9b9bfa124580191a` is the candidate libmlx/core MD5. The artifact manifest contains both values correctly. This is a provenance defect, not a passing fingerprint gate.
- At review start the hosted record was `2a56265772c31c4384305c45f38e8eaa9ca9e5bd` while the bare mirror was `23a3ae26e9c948413c8255c9ca4538871e1b511e`. A controlled fast-forward was pushed to hosted GitHub; both remotes now read `23a3ae26e9c948413c8255c9ca4538871e1b511e`.
- The arm payload remains `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`, while the full-f32 reference is `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`. The diagnosis reports only `2/128256` exact elements. The external exactness gate remains false.
- Packed full decode is `60.174415%` of the frozen AR anchor and unpacked full decode is `60.262897%`; both are below 80%. The new MTP rows are also below 80%. The pytest summary has 47 rows and 26 failures, with runner and independent wait status 26. The current full-dequant control remains invalid with exit 2.
- The pre-existing Ruff check and format failures remain. No gate is cleared by this ruling.

## Required next work

Jimmy must correct the wheel-versus-libmlx labels in a new commit, continue the raw-logits exactness diagnosis and next decode lever, and execute the targeted tests in a provisioned pytest environment with raw OS-status evidence. No merge or deploy until the decode and exactness gates pass.
