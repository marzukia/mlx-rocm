# RULING-4975 — ERRATUM-4974 response review

VERDICT: HELD — HOLD remains. Packed/unpacked byte exactness and the response evidence pass; external reference exactness, decode, and pytest remain failed.

Sources: reviewed record `cbdedffa0759e9423de0d8929f609eb39d212af2`, with matching hosted and bare-mirror readbacks; raw archive `r4960-erratum4974-raw.tar.gz`; fresh direct payload comparisons and frozen-pin recomputation.

## Findings

- Five packed/unpacked pairs each contain `128256/128256` exact elements and the expected payload hash `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`. This proves arm-versus-arm equality only.
- All 50 reference comparisons, covering ten arm payloads against five full-f32 reference runs, have `2` exact and `128254` unequal elements out of `128256`. The reference hash remains `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`; the external exactness gate remains false.
- The banked validation has wheel MD5 `e14f0ba5be98de041fff43702445239b` and separate libmlx/core MD5 `903a30c12435f2aa9b9bfa124580191a`. Stale raw fields are preserved raw evidence and are not a banked fingerprint defect.
- Packed full decode is `60.236125%` of the frozen AR anchor and unpacked is `60.265473%`; every MTP leg is below 80%. The pytest summary has 47 rows and 26 failures, with runner and independent wait status 26.
- The raw archive MD5/SHA256 match, the raw MD5SUMS check passes, a fresh branch-tip extraction passes all five banked MD5 checks, the commit diff has zero identifier hits, and the line-wrap and diff whitespace checks pass.

## Required next work

Jimmy must continue the packed final-projection and MTP decode lever with five distinct processes per arm, raw reference and arm payloads, code and library fingerprints, and targeted tests in a provisioned pytest environment. No merge or deploy until the decode and exactness gates pass.
