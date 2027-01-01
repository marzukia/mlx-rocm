VERDICT: BROKEN

# Cope-check 4968: R4960 session-bound terminal audit

The terminal HOLD remains supported. BROKEN is the verdict on the asserted delivery and provenance: assertion 4 is contradicted by the raw session log, and assertion 5 is contradicted for the named cope 4966 card commit. No product-code, merge, deploy, anchor, gate, answer-key, precision, hardware, board, database, remote-history, or vLLM change is made.

Sources read this run: the record card and manifest at `e147858be42f652f608215f83f7ce1bf29651c23`; the downloaded raw archive and all extracted payloads; the earlier exactness-fix and mixed-reference archives; the raw arm/process/capture JSON and logs; the raw pytest files and runner scripts; fresh `git ls-remote` reads on GitHub, `/srv/fleetwork/mlx-rocm.git`, and the box; the GitHub PR API; `git show --stat`, diffs, and ancestry; RULING-4966 at `6c85d66e45e3995ba46616065936f59df70b29bb`; cope 4966 card `70afab189572aa33ebfdc7809e40f0874c7b8f61`; the prior terminal card; the frozen pins; and the box prior analysis `/var/tmp/r4956/out/analysis.json`. The scratch recompute completed 62/62 raw controls with 0 failures and detected 8/8 deliberate bad cases. These are audit controls, not product gates. No compile, build, model load, benchmark, new GPU job, or whole-binary `nm`/`objdump`/`readelf` was run.

## PER ASSERTION

1. **FOLLOWS: YES.** Fresh `ls-remote` reads resolve hosted GitHub and the bare mirror `candidate/r242-repeat-control` to `e147858be42f652f608215f83f7ce1bf29651c23`; `34e57b8426a772c5d83141c325e47caf90dc40e8` is an ancestor. The box record remains `82600f5c13c62fee0bca57fcb4088ceb76592422`. The terminal card names code `458bc6fc94dde22b4387564e619ea10ec0c80054`, wheel version `0.32.3.dev20270101+458bc6fc`, and libmlx MD5 `d0d21322e66f56b01fa518a46b32f8e4`. The GitHub open-PR API contains exactly one PR, #23, at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`. The wheel and libmlx bytes are not supplied for independent hashing; `d0d21322...` is a named libmlx MD5, not a fresh wheel-byte hash.

2. **FOLLOWS: YES WITH CROSS-ARCHIVE QUALIFICATION; CANNOT TELL FOR A NEW-ARCHIVE-ONLY FULL-F32 PAYLOAD.** The downloaded `r4960-session-evidence-raw.tar.gz` has MD5 `5482b66fa288d598d82b41c369d2fd16` and SHA256 `ad8af614c0e396933e08fc3f79489259955a394aaee37713d819dc74cc1b68e7`. It contains 148 files. The root `raw-file-list.json` has 147 entries; the sole unlisted file is that root self-list, so the archive denominator is 147 listed payloads + 1 self-list = 148 files. All 147/147 listed byte-count, MD5, and SHA256 tuples match the extracted files. The nested `reference/raw-file-list.json` separately has 14/14 matching entries and its own unlisted self-list. `reference/reference-logits.f32.bin` is 513024 bytes with SHA256 `ec73931cfe7852fd96989c480e4f5587481ff4b4f911fdc13c675e1aa3e35821`. The saved prompt has 1021/1021 text IDs equal to the 1021 binary int32 IDs; the SHA256 of the space-joined IDs is `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b`. The earlier `r4960-exactness-fix-raw.tar.gz` preserves the actual full-f32 payload at `r4960-reference-output-exact/llamacpp-model-f32.bin`, 513024 bytes with SHA256 `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`; the new archive preserves its hash and validation metadata, not that binary. The F16-norm stopped attempt is preserved by `failed-f16-norms-probe.log` (`GGML_ASSERT` and `ggml_cuda_op_bin_bcast`) and its export manifest.

3. **FOLLOWS: YES FOR THE LITERAL HASHES AND SUMMARY FIELDS; CANNOT TELL FOR 20 INDEPENDENT PAYLOADS.** There are five processes per arm, 10 processes total. For each arm, all five raw exit codes are 0 and all five process JSONs name head `458bc6fc...`, the `wheel_so_md5` value `d0d21322...`, and the frozen prompt. Each arm has 10/10 raw `logits.bin` and `logits-1.bin` files with SHA256 `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` (20/20 files across both arms). Each arm's five summary rows have `prompt_gate`, `one_token_gate`, `eight_token_gate`, `stream_bank_match`, `valid`, `complete`, `raw_json_hash_match`, and `all_gates` true in 5/5 rows; code-head, wheel, and exit-code values also match in 5/5 rows. Those three gates are recomputed from raw fields, not accepted from a separate summary Boolean. The mixed and full-f32 references each match 0/5 processes per arm for each payload filename. The tracked `raw/` files map byte-exactly to the archive's `arms/` directory: 20/20 tracked-to-archive payload comparisons and 1/1 reference comparison match. However, each process has one capture record, and `logits.bin` equals `logits-1.bin` in 10/10 process pairs. Thus 20 files represent 10 captures with one unique payload hash, not 20 independent outputs. The banked unpacked hash `11488eff...` is matched in 5/5 processes per arm, but the summary's internal `all_gates=true` does not clear the separate external reference gate.

4. **FOLLOWS: NO.** `pytest/summary.txt` and `pytest/exit-codes.jsonl` each have 47 test rows. The independent counts are 18 PASS, 2 SKIP, 19 FAIL, 5 TIMEOUT, 1 COLLECTION_ERROR, and 2 ERROR; the failure denominator is 19 + 5 + 1 + 2 = 27, and 18 + 2 + 27 = 47. `pytest/raw-runner-exit-code` contains 27. But raw `pytest/session.log` has 49 lines, not 48: line 1 is the fingerprint JSON, lines 2–48 are the 47 test rows, and line 49 is the summary JSON. The test denominator remains 47 rows, not 48 or 49 lines. The fingerprint binds repo head, wheel version, core SHA256, Python, pytest 9.2.0, wrapper, and timeout 120 seconds. The runner script writes the exit-code file from the computed counts; it is not an independent operating-system wait-status capture. The earlier archive still contains the alternate runs: each of the two named alternate summaries has 47 rows, with different status distributions, and the other alternate directories remain present. Those are banked artifacts, not fresh passes. The actual wheel and libmlx binaries are not in the archive, so their fingerprint hashes are not independently rehashed here.

5. **FOLLOWS: NO AS WRITTEN.** The record diff `34e57b84..e147858be` has 23 additions, all under `evidence/`, and no product-code file. The code diff `694dea53..458bc6fc` is limited to `harness/f32_logits.py`. RULING-4966 commit `6c85d66e45e3995ba46616065936f59df70b29bb` is an ancestor of the record. The named cope 4966 card commit `70afab189572aa33ebfdc7809e40f0874c7b8f61` is **not** an ancestor: `git merge-base --is-ancestor` returns 1 and the merge-base is `87d42f5f0e9f76cfe14794cc4ce1bedf2ecaed5a`. The card remains available on its hosted cope branch, and RULING-4966 is present in the record, so the findings are not erased; the assertion that both named commits remain in ancestry is false. The record head and code head also remain separate lineages with merge-base `98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a`.

6. **FOLLOWS: YES AS BANKED HOLD EVIDENCE, WITH A DENOMINATOR QUALIFICATION; NO FOR AN UNQUALIFIED ALL-FACES-BELOW-80 READING.** Fresh refs confirm hosted main `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`, while bare-mirror and box main remain `b5251cb7736bb3e554ecbe60f6ca7377ef0d1`. RULING-4966, cope 4966 card `70afab18`, and the prior terminal card preserve the prior HOLD findings. The prior 3272 tree identifier line hits are banked in the prior card; the new manifest's `identifier_hit_count=0` applies only to its 22 `tracked_files` entries, not to a whole-tree scan. The prior decode result is not a fresh measurement. Recomputing from the box analysis's five per-round medians per arm/face, using `wall=median(per-round medians)`, `rate=511000/wall`, and `pct=100*rate/frozen anchor`, gives the following percentages. The denominator for the aggregate count is 7 faces, not 70 arm-process records:

| face | frozen anchor tok/s | packed % | unpacked % |
|---|---:|---:|---:|
| gemma-4-e4b | 107.8 | 56.022350 | 46.655047 |
| llama31-8b | 103.9 | 83.421966 | 67.941039 |
| llama32-3b | 190.5 | 78.215173 | 60.242729 |
| mistral-7b | 109.0 | 83.785831 | 78.797002 |
| nemotron-e4b | 95.5 | 63.231330 | 52.662672 |
| phi4-mini | 111.7 | 79.934323 | 64.970000 |
| qwen35-4b | 133.2 | 71.954901 | 55.165504 |

Packed decode is at/above 80% on 2/7 faces (`llama31-8b`, `mistral-7b`); unpacked is at/above 80% on 0/7. For MTP, each percentage uses n=25 per arm/leg and its named anchor: k1 packed/unpacked 25.627260%/25.623277% (anchor 169.01 tok/s), k2 22.583467%/22.573236% (175.81), and k3 19.980229%/19.974350% (183.16). All six MTP values are below 80%. The prior decode gate therefore remains FAIL/HOLD, but it is not true that every decode face is below 80%.

## COPES FOUND

- **Wrong line count and denominator:** assertion 4 says 48 `session.log` lines; the raw file has 49 lines because it contains both fingerprint and summary JSON in addition to 47 test rows.
- **Ancestry / skipped rollback:** RULING-4966 is ancestral, but the named cope 4966 card commit is not. Last-known-good `98c9ffe9...` and code head `def837d62...` establish lineage only; no fresh rollback measurement is supplied.
- **Payload denominator / duplicate captures:** 20 archive logits files are 10 capture records with 10 identical pairs and one unique hash. They do not provide 20 independent outputs.
- **Self-graded internal pass / footnote doing the void's job:** `all_gates=true` and the arm-internal gates do not clear the external byte-exact reference gate. Mixed `ec73931c...` and full-f32 `51f7b002...` each match 0/5 processes per arm.
- **Cross-archive mapping:** the new archive has full-f32 hash metadata, while the actual full-f32 binary is in the earlier archive. The tracked `raw/` and archive `arms/` mapping is verified, but the two archive roles must not be interchanged.
- **Pytest provenance:** the raw runner exit-code file is script-generated, the session-log assertion is wrong, and the fresh local targeted invocation cannot collect because pytest is missing. Earlier alternate distributions remain visible rather than being replaced by the new 19-FAIL/2-ERROR row.
- **Decode denominator:** the banked gate fails, but packed decode is above 80% on 2/7 faces; an unqualified “all decode below 80%” label would be wrong.
- **Unsourced status / open items:** hosted and bare/box main refs differ; record and code heads diverge; the prior 3272 tree hits remain open. The new manifest's zero is scoped to 22 listed files and is not a whole-tree clearing pass.

## REFUTED BY EXAMPLE

- RULING-4808 at `evidence/p13-1218/decode-floor/RULING-4808-run-4948-driver-terminal-adjudication.md` records a completed 70/70/150 driver and finalizer rc=0 but a FAIL-WITH-FINDINGS/HOLD verdict. Driver completion and CPU checks do not establish a performance or byte-exact pass.
- The frozen pins `harness/pins/llama-anchors-9070xt-1209.json` and `llama-mtp-anchors-9070xt-1214.json` show that a same-class RX 9070 XT reference exists, but their prompt SHA is `d28eebde...`, not the R4960 prompt `2621dc4e...`. They do not supply a like-for-like R4960 logits payload.
- The earlier raw archive contains a real full-f32 reference payload. Compared with the new archive's raw arm payloads, its SHA256 `51f7b002...` matches 0/5 packed and 0/5 unpacked processes; the earlier archive's own arm records are summary/log-only. The new mixed payload `ec73931c...` also matches 0/5 per arm. Existence of a reference is not equality.
- Prior cope 4966 is WEAK/HOLD and the prior terminal review is NO TERMINAL EVIDENCE/HOLD. The new evidence does not erase their failed pytest, decode, main-ref, or tree-hit findings.
- Last-known-good lineage `98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a` -> `def837d62b47c7724a214c6cce86abdec73148cd` -> `458bc6fc...` is ancestry, not a passing exemplar or a fresh rollback measurement.

## THE GAP

- No supplied external reference payload is byte-equal to the arm payload `11488eff...`; the banked unpacked hash match does not clear that external gate, so the operator's byte-exact requirement remains unmet.
- The new archive does not contain the actual full-f32 binary, wheel, libmlx, or independent model artifacts. The full-f32 binary requires the earlier-archive mapping, and wheel/libmlx hashes remain metadata.
- The 20 logits files are duplicated capture pairs, so independent one-token/eight-token payload evidence is not established by counting files.
- The session-log line-count assertion is false, and the raw runner exit-code file is not an independent OS status. Fresh targeted tests did not execute because pytest is absent; `mlx.core` is also absent locally.
- The named cope 4966 card commit is outside the record ancestry; record and code heads diverge. Hosted main differs from bare-mirror/box main, and the prior 3272 tree hits have no fresh whole-tree clearing result.
- No fresh decode, rollback, or performance pass was executed. The prior decode figures are banked evidence only.

## CHEAPEST NEXT TEST

Run the existing reference runner once with the frozen 1021-token prompt and a like-for-like earlier-layer payload, capturing distinct logits for five packed and five unpacked processes (denominator 5 per arm; do not count duplicate files as independent captures). If the raw reference SHA256 is `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`, both arms match 5/5 and only the reference gate changes. If it is `51f7b002...`, `ec73931c...`, or any other SHA, the named mismatch remains 0/5 per arm and HOLD remains. If the earlier layers still differ, the result is diagnostic and cannot clear the operator's byte-exact gate. Pytest, decode, main-ref, ancestry, and tree-hit items remain open in either outcome.

DELIBERATE BAD CASES: the scratch recompute detected all 8/8 cases (bad archive MD5, bad listed byte count, flipped prompt ID, wrong arm hash, wrong pytest denominator, wrong session-log line count, injected product-code diff, and wrong remote ref); 0 were missed. The real mixed/full-f32 mismatches are negative controls, not passes.

## GATES

Fresh execution on audit branch `cope/4968-r4960-session-terminal-audit`, based at `e147858be42f652f608215f83f7ce1bf29651c23`:

- gates: ruff check ✓ rc=0; `/home/cloudy/.local/bin/ruff` 0.17.8; output `All checks passed!`.
- gates: ruff format --check ✓ rc=0; ruff 0.17.8; output `3722 files already formatted` (denominator: 3722 files in this audit tree).
- gates: targeted tests ✗ rc=1; `/usr/bin/python3` 3.13.12; 47 node IDs from raw `pytest/exit-codes.jsonl`; output `No module named pytest`. A separate import probe found `mlx.core` absent. No test or GPU job executed.

Banked code-head CPU records and the banked raw runner exit 27 are not converted into fresh passes.

## DELIVERY

Audit branch: `cope/4968-r4960-session-terminal-audit`, based directly on `e147858be42f652f608215f83f7ce1bf29651c23`. Hosted GitHub and bare-mirror readbacks are recorded in the run record; no merge or deploy is authorized.
