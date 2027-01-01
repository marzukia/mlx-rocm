# RULING-4966 — R4960 final terminal audit

VERDICT: WEAK — HOLD remains. Byte exactness is not met.

This ruling supersedes the earlier NO TERMINAL EVIDENCE assessment at `5cfb8ea1`; it does not erase any prior finding. Full audit card: https://github.com/marzukia/mlx-rocm/blob/70afab189572aa33ebfdc7809e40f0874c7b8f61/cope-4966-CARD.md.

## Evidence and findings
Record `87d42f5f` and code `458bc6fc` are separate lineages. The raw archive MD5 is `cdb6605a439166349883a0886bf673a5`; the archive has 321 files, while the raw list has 320 payload entries plus its self-list. Tracked copies include path scrubbing and JSON annotations.
The post-fix A/B summary has five processes per arm and both arms at `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` with gates true. The external reference `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd` matches neither arm. The raw exact validation lacks `reference_role`; the tracked copy adds the diagnostic-role annotation.
The route controls are pre-fix `694dea53` with wheel `8f1f2225...`, not final `458bc6fc` with wheel `d0d21322...`. NO_WIDE stream, bank, one-token, and eight-token gates fail in 5/5 processes. The preflight-missing variant has preflight rc=2.
The selected pytest run has 47 entries: 18 PASS, 2 SKIP, 20 FAIL, 5 TIMEOUT, 1 COLLECTION_ERROR, and 1 ERROR. Failure count is 27. Alternate runs have different distributions, and the selected session lacks a session-level code-head/wheel binding and raw exit-code file.
Hosted main is `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`; bare-mirror and box main are `b5251cb7736bb3e554ecbe60f8df6ca7377ef0d1`. The pre-existing 3272 tree identifier line hits remain open; the new zero applies only to the manifest’s tracked copies.
The prior decode terminal remains below 80%. No new performance pass, merge, or deploy is authorized.

## Required next test
Run the existing reference runner once with the frozen 1021-token prompt and a like-for-like earlier-layer payload, using five processes per arm. A reference SHA of `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` would change only the reference gate; pytest and decode holds remain. Any other SHA leaves the named mismatch and HOLD intact. Bind the selected pytest session to its code head and wheel and supply its raw exit-code evidence.

## Delivery
This ruling is banked on `candidate/r242-repeat-control`; hosted and bare-mirror readbacks are required. No merge, deploy, history rewrite, anchor, gate, answer-key, database, or vLLM change is made.
