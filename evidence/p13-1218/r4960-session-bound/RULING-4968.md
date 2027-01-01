# RULING-4968 — R4960 session-bound terminal audit

VERDICT: BROKEN for the asserted delivery and provenance. HOLD remains; byte exactness is not met.

This ruling corrects two load-bearing assertions in the review brief: `pytest/session.log` has 49 lines, not 48, and the named cope 4966 card commit is not in record ancestry. Full audit card: https://github.com/marzukia/mlx-rocm/blob/bd246101599187f5dd531df3b3ae5af13fdb060e/cope-4968-CARD.md.

## Evidence and findings
Record `e147858be` and code `458bc6fc` are separate lineages. The raw archive MD5 is `5482b66fa288d598d82b41c369d2fd16`; it has 148 files, with 147 listed payloads plus the root self-list. All listed hashes match. The mixed reference `ec73931c…` and full-f32 reference `51f7b002…` each match 0/5 of each arm.
The 20 arm logits files are 10 duplicated capture pairs with one unique hash `11488eff…`, not 20 independent outputs. The process denominator remains five per arm. Internal `all_gates=true` does not clear the external byte-exact reference gate. The actual full-f32 binary requires the earlier-archive mapping; wheel, libmlx and independent model artifacts are absent.
The selected pytest files each have 47 test rows: 18 PASS, 2 SKIP, 19 FAIL, 5 TIMEOUT, 1 COLLECTION_ERROR and 2 ERROR. Failure count is 27. `pytest/session.log` has 49 lines: one fingerprint JSON line, 47 test rows and one summary JSON line. The raw runner exit-code file is script-generated, not an independent operating-system status. Fresh local targeted tests cannot collect because pytest and `mlx.core` are absent.
The named cope 4966 card commit `70afab18` is not ancestral; its merge-base with the record is `87d42f5f`. RULING-4966 commit `6c85d66e` is ancestral, so the earlier findings remain available but the ancestry assertion is false.
The prior decode terminal has packed decode above 80% on 2/7 faces and unpacked on 0/7; all six MTP values are below 80%. Hosted main differs from bare-mirror and box main. Record/code lineage divergence and the prior 3272 tree identifier line hits remain open.

## Required next test
Run the existing reference runner once with the frozen 1021-token prompt and a like-for-like earlier-layer payload, capturing distinct logits for five packed and five unpacked processes. Do not count duplicate files as independent captures. A reference SHA of `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` would change only the reference gate; `51f7b002…`, `ec73931c…` or any other SHA leaves HOLD in place. Pytest, decode, main-ref, ancestry and tree-hit items remain open either way.

## Delivery
This ruling is banked on `candidate/r242-repeat-control`; hosted and bare-mirror readbacks are required. No merge, deploy, history rewrite, anchor, gate, answer-key, database or vLLM change is made.
