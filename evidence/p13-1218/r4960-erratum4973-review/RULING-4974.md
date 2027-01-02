# RULING-4974 — ERRATUM-4973 response review

VERDICT: WEAK — HOLD remains. Packed/unpacked byte exactness passes; external reference exactness, decode, pytest, and complete fingerprint correction do not.

Sources: reviewed record `c75283518b9c9bc13a86a4540f88e6123b6a58de`, with matching hosted and bare-mirror readbacks; raw archive `r4960-erratum4973-raw.tar.gz`; fresh direct payload comparisons and frozen-pin recomputation.

## Findings

- Five packed/unpacked pairs each contain `128256/128256` exact elements and the expected payload hash `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`. This proves packed-versus-unpacked equality only; it does not prove reference exactness.
- The full-f32 reference remains `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd` and differs from the arm at `2/128256` elements. The external exactness gate remains false.
- The actual candidate wheel MD5 is `e14f0ba5be98de041fff43702445239b`; the libmlx/core MD5 is `903a30c12435f2aa9b9bfa124580191a`. The terminal and artifact manifest use the corrected labels, but `expected.candidate_wheel_md5` in validation and `expected_wheel_md5` in the A/B summary still contain `903a30c12435f2aa9b9bfa124580191a`; the A/B driver also prints `wheel_md5=903a30c12435f2aa9b9bfa124580191a`. The fingerprint correction is incomplete.
- Packed full decode is `60.163650%` of the frozen AR anchor and unpacked is `60.203132%`; every MTP leg is below 80%. The pytest summary has 47 rows and 26 failures, with runner and independent wait status 26.
- A fresh git-archive extraction passes all five banked MD5 checks. The commit diff has zero identifier hits and passes the diff whitespace check.

## Required next work

Jimmy must correct every wheel fingerprint field and label in a new commit, regenerate and verify the manifests, continue the reference-exactness and decode work, and execute targeted tests in a provisioned pytest environment. No merge or deploy until the decode and exactness gates pass.

Reason for this correction: cope 4973 found a raw-source arithmetic contradiction; this review found a remaining fingerprint-field contradiction.
