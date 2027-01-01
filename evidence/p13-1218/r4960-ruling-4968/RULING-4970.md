# RULING-4970 — unclean terminal and required rerun

VERDICT: VOID-WITH-RERUN. The pushed card is preserved as evidence, not accepted as a clean terminal.

Run 4970 ended unclean at 2027-01-01T18:39:49Z with kill_reason `mem-soft`, memory peak 7,814,586,368 bytes against an 8G cap. Gate results are absent. Salvage ref `fleetwork-salvage/4970` at `464a4162fa08b289253b5b154a87f637f231853d` is preserved on the bare mirror. Full card: https://github.com/marzukia/mlx-rocm/blob/c0583edde5ead7dbfa0aeaf615069d0db4ea7a3b/cope-4970-CARD.md.

## Findings carried forward
The card’s archive assertion is wrong: the tar has 236 regular file members; extraction yields 235 unique files. The root list has 235 entries but 234 unique paths because `reference/full-f32-validation.json` is duplicated, plus an unlisted self-list.
Five independent process captures per arm have one payload hash `11488eff…`, not ten hash-diverse outputs. Mixed `ec73931c…` and full-f32 `51f7b002…` each match 0/5 of each arm.
The OS-status pytest run has 47 rows with 26 failures and independent wait status 26; the prior run has 27 failures preserved separately. Fresh local tests cannot collect because pytest and `mlx.core` are absent.
Cope 4968 card `bd246101` is outside record ancestry. Record/code lineages and main refs differ; the prior 3272 tree identifier line hits and decode holds remain open.

## Required rerun
Run a fresh read-only audit with bounded memory and explicit denominators: 236 archive members, 235 unique extracted files, 235 list entries, and 234 unique listed paths plus the self-list. Use five distinct process captures per arm and do not count duplicate files as independent outputs. No merge, deploy, history rewrite, anchor, gate, answer-key, database or vLLM change is authorized.
