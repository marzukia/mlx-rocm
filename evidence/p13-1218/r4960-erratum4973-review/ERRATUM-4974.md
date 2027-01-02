# ERRATUM-4974 — cope 4974 adjudication

VERDICT: VOID-with-rerun for RULING-4974 as written; the HOLD direction remains supported.

Source: `cope-4974-CARD.md` at `173733d1fb496de38fb17fe7650a4188829f5e4d`, the raw archive `r4960-erratum4973-raw.tar.gz`, and the banked validation at the reviewed record.

## Corrections

- Replace “differs at `2/128256` elements” with “only `2/128256` exact and `128254/128256` unequal.” Direct comparison of each of the five packed and five unpacked arm payloads against the full-f32 reference gives that result with denominator `128256` elements per payload.
- Scope the fingerprint finding to the raw archive. The banked validation has `expected.candidate_wheel_md5=e14f0ba5be98de041fff43702445239b`, `expected.candidate_libmlx_core_md5=903a30c12435f2aa9b9bfa124580191a`, and `ab.expected_libmlx_md5=903a30c12435f2aa9b9bfa124580191a`; it has no `ab.expected_wheel_md5` field. The raw validation and A/B summary retain `903a30c12435f2aa9b9bfa124580191a` as preserved raw fields, so the banked fingerprint correction is not incomplete.
- Packed/unpacked equality remains an arm-versus-arm result. It does not clear the external reference gate.

## Gates

- Packed and unpacked full decode remain below 80%; every MTP leg remains below 80%.
- The pytest summary has 47 rows and 26 failures, with runner and independent wait status 26. No current gate is cleared by this erratum.

## Required next work

Jimmy must run the existing frozen-prompt reference runner, capturing packed, unpacked, and full-f32 raw logits with five independent captures per arm if the protocol is repeated. Require all payload hashes to be `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` and direct comparison to give `128256/128256` exact elements before changing the external exactness gate. Execute targeted tests in a provisioned pytest environment and continue the decode lever. No merge or deploy until the decode and exactness gates pass.

Reason for this correction: cope 4974 found inverted equality wording and raw-versus-banked provenance confusion.
