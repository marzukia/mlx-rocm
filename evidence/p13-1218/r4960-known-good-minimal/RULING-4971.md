# RULING-4971 — known-good minimal rebuild audit

VERDICT: WEAK — HOLD remains. Packed byte exactness against the banked unpacked payload passes; the external reference and targeted pytest gates fail.

Full card: https://github.com/marzukia/mlx-rocm/blob/21d7c868d416289e5e4e87c065656db668a48d78/evidence/p13-1218/r4960-known-good-minimal/R4960-KNOWN-GOOD-MINIMAL-CARD.md.

## Evidence and findings
Code branch `c3b59f3e` is on the bare mirror; record `21d7c868` is on hosted GitHub and the bare mirror. The diff from `def837d62` changes only `harness/f32_logits.py`; full precision and answer-key files are unchanged.
The raw archive MD5 is `a452936b5a42f6822b4d4fe88ab1f69b` and SHA256 is `8d8c4b7979f3e565baf219848a753be03119b078f38e3634b5896744e5b77255`. Inventory: 140 files, with 139 listed payloads plus the unlisted self-list. All listed hashes match.
Five distinct processes per arm have raw exit code 0 and payload hash `11488eff…`; packed equals unpacked in 5/5 rounds. Mixed `ec73931c…` and full-f32 `51f7b002…` each match 0/5 per arm, but the new archive contains no reference binaries. Cross-archive mapping is required for that comparison.
The OS-status pytest run has 47 rows: 18 PASS, 2 SKIP, 18 FAIL, 5 TIMEOUT, 1 COLLECTION_ERROR and 3 ERROR. Failure count is 27; independent wait status and runner exit both report 27. `session.log` has 49 lines including fingerprint and summary JSON; the test denominator remains 47 rows. Fresh local tests cannot collect because pytest and `mlx.core` are absent.
Wheel, libmlx and independent model binaries are absent, so their hashes remain metadata. The build log supports the rebuild but does not independently hash the wheel bytes.
The prior decode terminal remains below 80% with packed decode above 80% on 2/7 faces and unpacked on 0/7. Main refs, ancestry and the prior 3272 tree identifier line hits remain open.

## Required next test
Supply like-for-like reference binaries and independent wheel/libmlx artifacts, then run a fresh decode and rollback measurement with distinct captures. No merge, deploy, history rewrite, anchor, gate, answer-key, database or vLLM change is authorized. No replacement cope run is started before operator deviation.
