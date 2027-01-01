VERDICT: BROKEN for the asserted delivery/provenance; the terminal HOLD remains supported.

# Cope-check 4970: RULING-4968 correction audit

The raw evidence supports the correction's HOLD, but assertion 2 uses an unqualified archive file count that the tar inventory contradicts. No product-code, anchor, gate, answer-key, precision, hardware, board, merge, deploy, database, remote-history, or vLLM change is made.

Sources read this run: record `b996a107ece18d2f7e19acbd8f655da32e33c786` and its diff; the downloaded raw archive and extracted files; raw arm, capture, reference, runner, and pytest files; fresh `git ls-remote` reads on GitHub, `/srv/fleetwork/mlx-rocm.git`, and the box; the GitHub open-PR and PR #23 APIs; RULING-4968 at `79b4de468468af8d0568ef6996011faa6e932f52`; cope 4968 card `bd246101599187f5dd531df3b3ae5af13fdb060e`; the prior terminal card and banked analysis; the frozen pins; and the prior identifier scan. No compile, build, model load, benchmark, new GPU job, or whole-binary `nm`/`objdump`/`readelf` was run.

The scratch recomputation completed 114/114 raw controls with 0 failures and detected 10/10 deliberate bad cases. These are audit controls, not product gates. The separate assertion-level archive-member claim is false as described below.

## PER ASSERTION

1. **FOLLOWS: YES for the named hosted refs and PR state; additional mirror/box PR-ref lag remains open.** Fresh reads resolve hosted and bare `candidate/r242-repeat-control` to `b996a107ece18d2f7e19acbd8f655da32e33c786`; `79b4de468468af8d0568ef6996011faa6e932f52` is ancestral. Box remains `82600f5c13c62fee0bca57fcb4088ceb76592422`. The correction names code `458bc6fc94dde22b4387564e619ea10ec0c80054` and MD5 `d0d21322e66f56b01fa518a46b32f8e4`. The GitHub API returns exactly one open PR, #23, at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`, with `merged=false`; its fresh `mergeable_state` is `blocked`. The wheel and libmlx bytes are not supplied for independent hashing, so the MD5 is a named provenance value, not a fresh wheel-byte hash. Separately, bare mirror and box `fix/jimmy-correctness-20261226` remain at ancestor `fbb5bd48d5b7d8c0fed4e8c0380ea4bda619d8d0`, not the hosted PR head. **CANNOT TELL for fresh wheel-byte equality.**

2. **FOLLOWS: NO as written; the 235-extracted-unique-file interpretation follows.** The archive MD5 is `6c46e9d13777820a273e90ea6f4ba56e` and SHA256 is `2dde5c537689c820eeafc64b080ccaec91ec95c3de399efa77cf920955a1ea76`. The tar has **236 regular file members**, 235 unique member paths, and extraction yields 235 unique files. Thus an unqualified “contains 235 files” is not the archive-member count. The root `raw-file-list.json` has 235 entries but 234 unique paths: `reference/full-f32-validation.json` occurs twice, in both the list and tar; both copies are byte-identical. The root self-list is the only unlisted extracted file. All 235/235 listed byte-count, MD5, and SHA256 tuples match the extracted files, and all listed tuples also match every tar occurrence; mismatches are 0. The reference binaries hash to `ec73931cfe7852fd96989c480e4f5587481ff4b4f911fdc13c675e1aa3e35821` and `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`, each at 513024 bytes. The saved prompt and code-head frozen payload each have 1021/1021 IDs equal to the 1021 binary int32 IDs. The established SHA256 of the space-joined decimal IDs is `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b`; this is not the hash of the whole prompt-text file or token binary. The two tracked reference binaries and ten tracked arm payloads map byte-exactly to the raw archive (12/12 mappings).

3. **FOLLOWS: YES for separate process provenance and recomputed arm gates; NO for a ten-hash-diverse-output reading.** Raw `arms/summary.json`, all ten process JSONs, capture files, driver log/script, and code-head PR pins were read. Each arm has five distinct process directories and five capture events, hence five independent process captures per arm. `capture.json` is a mirror of the single `captures.jsonl` record, not a second capture event. Every raw exit code is 0; every process names code `458bc6fc...`, wheel `d0d21322...`, and the frozen prompt. Prompt, one-token, eight-token, stream-bank, valid, complete, raw-JSON-hash, and all-gates values recompute true in 5/5 rows per arm, with 0 summary-field or gate mismatches. Each process has one `logits.bin`; all ten payloads hash to `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`. There is one unique payload hash across ten processes, so these are separate process provenance records, not ten hash-diverse outputs. Mixed `ec73931c...` and full-f32 `51f7b002...` each match 0/5 processes per arm. Duplicate capture pairs and the failed-attempt directory are not counted in the five-per-arm denominator. Internal `all_gates=true` does not clear the external reference gate.

4. **FOLLOWS: YES for the archived OS-status and prior runs; the fresh local targeted gate is a failure, not a pass.** `pytest-os-status/summary.txt` and `exit-codes.jsonl` each have 47 parseable, agreeing rows: 19 PASS, 2 SKIP, 18 FAIL, 5 TIMEOUT, 1 COLLECTION_ERROR, and 2 ERROR. The failure denominator is `18+5+1+2=26`, and `19+2+26=47`. `os-wait-status.json` reports OS wait 26 and runner-reported 26 with `independent_os_status=true`; `os-wait-returncode` and `raw-runner-exit-code` also contain 26. The fingerprint binds repo head, wheel version, core SHA256, Python, pytest 9.2.0, wrapper, 47 tests, and timeout 120 seconds. The actual core binary is not in the archive, so its SHA256 remains fingerprint metadata rather than a fresh byte hash. `pytest-prior` separately preserves 47 rows with 18 PASS, 2 SKIP, 19 FAIL, 5 TIMEOUT, 1 COLLECTION_ERROR, and 2 ERROR; failures are `19+5+1+2=27`, and its raw runner file contains 27. Both session logs have 49 lines (one fingerprint JSON, 47 test rows, one summary JSON); the test denominator remains 47 rows, not 49 lines. A fresh local 47-node invocation exits 1 with `No module named pytest`; a root import probe also finds `mlx.core` absent. No local test or GPU job executed.

5. **FOLLOWS: YES.** `git diff --name-status 79b4de46..b996a107` has exactly 28 additions, all under `evidence/`, and no product-code file. `git diff --name-status 694dea53..458bc6fc` changes only `harness/f32_logits.py`. RULING-4968 commit `79b4de468468af8d0568ef6996011faa6e932f52` is ancestral to the record. Cope 4968 card `bd246101599187f5dd531df3b3ae5af13fdb060e` is not ancestral: `merge-base --is-ancestor` returns 1 and the merge-base with the record is `e147858be42f652f608215f83f7ce1bf29651c23`. The record and code heads also remain separate lineages with merge-base `98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a`; the named commits are not both ancestral.

6. **FOLLOWS: YES as banked HOLD evidence, not as a fresh decode pass.** Fresh refs confirm hosted main `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`, while bare-mirror and box main remain `b5251cb7736bb3e554ecbe60f6ca7377ef0d1`. The prior 3272 tree identifier line hits remain open: the banked prior scan's class counts sum to 3272, and no fresh whole-tree clearing scan was run. The correction manifest's zero is scoped to its 27 listed tracked copies, not to the whole tree.

   The banked prior analysis was recomputed from five per-round medians per arm/face. For each cell, `wall=median(per-round medians)`, `rate=511000/wall`, and `pct=100*rate/frozen decode_tok_s`; the aggregate denominator is 7 faces, not 70 arm-process records.

   | face | frozen anchor tok/s | packed % | unpacked % |
   |---|---:|---:|---:|
   | gemma-4-e4b | 107.8 | 56.022350 | 46.655047 |
   | llama31-8b | 103.9 | 83.421966 | 67.941039 |
   | llama32-3b | 190.5 | 78.215173 | 60.242729 |
   | mistral-7b | 109.0 | 83.785831 | 78.797002 |
   | nemotron-e4b | 95.5 | 63.231330 | 52.662672 |
   | phi4-mini | 111.7 | 79.934323 | 64.970000 |
   | qwen35-4b | 133.2 | 71.954901 | 55.165504 |

   Packed decode is at/above 80% on 2/7 faces (`llama31-8b`, `mistral-7b`); unpacked is 0/7. For MTP, each percentage uses n=25 per arm/leg and its named anchor; the denominator for the aggregate count is six arm/leg values.

   | leg | anchor tok/s | packed % | unpacked % |
   |---|---:|---:|---:|
   | k1 | 169.01 | 25.627260 | 25.623277 |
   | k2 | 175.81 | 22.583467 | 22.573236 |
   | k3 | 183.16 | 19.980229 | 19.974350 |

   All six MTP values are below 80%. These are banked prior results; no new decode or rollback measurement was executed. **CANNOT TELL for a fresh whole-tree identifier count.**

## COPES FOUND

- **Wrong denominator / archive inventory:** assertion 2 says 235 files, but the raw tar has 236 regular file members. The defensible statement is 236 members, 235 unique paths/extracted files, 235 list entries, and 234 unique listed paths plus the unlisted root self-list.
- **Duplicate raw-list entry remains open:** `reference/full-f32-validation.json` is duplicated in both the tar and list. The duplicate bytes and all listed hashes match, but the inventory is not a unique-path list.
- **Self-graded pass / no hash diversity:** ten process records have one payload hash. Separate process provenance supports five captures per arm; it does not support ten diverse payloads or clear the external byte-exact gate.
- **Unsupported binary provenance:** the wheel and libmlx bytes are not supplied in the archive. `d0d21322...` and the fingerprint core SHA256 are named metadata, not independently rehashed binaries.
- **Unsourced status / mirror lag:** fresh refs show hosted PR #23 at `1aea7c32...`, but bare mirror and box `fix/jimmy-correctness-20261226` remain at `fbb5bd48...`. Hosted and bare/box main refs also differ. No merge is authorized.
- **Pytest provenance and missing dependencies:** the archived OS wait status is independent, but fresh local targeted tests cannot collect because pytest is absent; `mlx.core` is also absent. Banked exits 26 and 27 are not fresh passes.
- **Ancestry and skipped rollback:** the cope card is outside record ancestry, and record/code heads diverge. Last-known-good commits establish lineage only; no fresh rollback measurement is supplied.
- **Pre-existing hits and regressions:** the prior 3272 tree identifier hits, failed pytest gates, and failed decode gates remain open rather than being named as cleared follow-ups.

## REFUTED BY EXAMPLE

- RULING-4808 at `evidence/p13-1218/decode-floor/RULING-4808-run-4948-driver-terminal-adjudication.md` records a completed 70/70/150 driver and finalizer rc=0 but a FAIL-WITH-FINDINGS/HOLD verdict. Completion is not a pass.
- The frozen pins `harness/pins/llama-anchors-9070xt-1209.json` and `llama-mtp-anchors-9070xt-1214.json` show a same-class RX 9070 XT reference, but their prompt SHA is `d28eebde...`, not the R4960 prompt `2621dc4e...`. They do not supply a like-for-like R4960 logits payload.
- Both actual reference binaries are present, yet mixed `ec73931c...` and full-f32 `51f7b002...` each match 0/5 packed and 0/5 unpacked processes. Existence of a reference does not establish byte equality.
- Last-known-good lineage `98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a` -> `def837d62b47c7724a214c6cce86abdec73148cd` -> `458bc6fc...` is ancestry, not a fresh passing rollback. Cope 4968 card `bd246101...` remains available on its hosted branch but is outside the record ancestry.

## THE GAP

- No supplied external reference payload is byte-equal to arm payload `11488eff...`; the operator's byte-exact requirement remains unmet.
- Assertion 2 needs the archive-member denominator corrected to 236, or an explicit “235 extracted unique files” qualifier.
- The actual wheel, libmlx, and independent model artifacts are not supplied for fresh hashing. The arm payloads are present, but the binary provenance chain is incomplete.
- Fresh local targeted tests did not execute because pytest is absent; `mlx.core` is also unavailable. No missing dependency is converted into a pass.
- No fresh decode, rollback, or performance pass was executed. The banked decode gate remains failed.
- Hosted/bare/box main mismatch, the bare/box PR-branch lag, record/code lineage divergence, cope-card non-ancestry, and the pre-existing 3272 tree hits remain open.

## CHEAPEST NEXT TEST

Run the existing reference runner once with the frozen 1021-token prompt and a like-for-like earlier-layer payload, capturing distinct logits for five packed and five unpacked processes (denominator 5 per arm). If the raw reference SHA256 is `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`, both arms match 5/5 and only the external reference gate changes. If it is `51f7b002...`, `ec73931c...`, or any other SHA, the named mismatch remains 0/5 per arm and HOLD remains. If the earlier layers still differ, the result is diagnostic and cannot clear the operator's byte-exact gate. Pytest, decode, main-ref, ancestry, and tree-hit items remain open in either outcome.

## DELIBERATE BAD CASES

The scratch recomputation detected all 10/10 deliberate bad cases: bad archive MD5, wrong archive member count, bad listed byte count, flipped prompt ID, wrong mixed-reference hash, wrong arm hash, wrong pytest denominator, injected product-code diff, wrong ancestry merge-base, and wrong remote ref. None was missed. These are audit controls, not product gates; the real mixed/full-f32 mismatches remain negative controls.

## GATES

Fresh execution on audit branch `cope/4970-r4968-correction-audit`, based at `b996a107ece18d2f7e19acbd8f655da32e33c786`:

gates: ruff check ✓ rc=0; `/home/cloudy/.local/bin/ruff` 0.17.8; `All checks passed!`.
gates: ruff format --check ✓ rc=0; ruff 0.17.8; `3724 files already formatted` (denominator: 3724 files in the committed audit tree).
gates: targeted tests ✗ rc=1; `/usr/bin/python3` 3.13.12; 47 node IDs from raw `pytest-os-status/exit-codes.jsonl`; output `No module named pytest`. A root import probe found `pytest=None` and `mlx.core=None` (`ModuleNotFoundError: No module named 'mlx.core'`). No test or GPU job executed.

Banked code-head CPU records and banked raw runner exits 26 and 27 are not fresh passes.

## DELIVERY

Audit branch: `cope/4970-r4968-correction-audit`, based directly on `b996a107ece18d2f7e19acbd8f655da32e33c786`. The card is `cope-4970-CARD.md`. Hosted GitHub and bare-mirror readbacks and the card link are to be recorded in the run record. No merge or deploy is authorized.

