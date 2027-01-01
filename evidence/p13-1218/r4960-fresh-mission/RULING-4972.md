# RULING-4972 — fresh mission terminal audit

VERDICT: WEAK — HOLD remains. Capture gates pass; external reference exactness and targeted pytest fail. Full-board 80% decode is not achieved.

Evidence: `evidence/p13-1218/r4960-fresh-mission/R4960-FRESH-TERMINAL.md` (scrubbed copy of the fresh terminal body). Candidate `c3b59f3e41380f4197f0df079bae2b6d766290e2` is on the bare mirror; rollback `def837d62b47c7724a214c6cce86abdec73148cd`; record base `8030ef088a634a79c509a0c035c9c12fec193832` is on hosted GitHub and the bare mirror.

## Findings
- Fresh full decode for llama32-3b: packed candidate 114.631485 tok/s = 60.174008% of the 190.5 tok/s anchor; rollback base 148.751609 = 78.084834%; unpacked candidate 114.830844 = 60.278658%. All are below 80%.
- Fresh MTP for qwen35-4b: packed candidate k1 43.550580 = 25.768049%, k2 39.928313 = 22.711059%, k3 36.849381 = 20.118683% of their frozen anchors. All are below 80%.
- The corrected reference binary hashes to `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`, while both arm payloads hash to `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; the external reference gate is false. Failed reference attempts are preserved separately.
- OS-status pytest has 47 rows with 26 failures; independent wait status and runner exit both report 26. Fresh local tests cannot collect because pytest and `mlx.core` are absent.
- The fresh terminal covers llama32-3b AR and qwen35-4b MTP, not all seven AR faces. Wheel, libmlx and independent model binaries are not supplied for fresh hashing. The prior board remains packed 2/7 above 80% and unpacked 0/7.

## Required next test
Supply like-for-like reference binaries and independent wheel/libmlx artifacts, then run a fresh decode and rollback measurement with distinct captures across all required faces. No merge, deploy, history rewrite, anchor, gate, answer-key, database or vLLM change is authorized. No replacement cope run is started before operator deviation.
