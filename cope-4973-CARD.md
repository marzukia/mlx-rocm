# Cope-check 4973 — RULING-4973 audit

VERDICT: BROKEN — the HOLD direction is supported, but assertion 6's raw-full-precision k3 correction is contradicted; delivery also has stale separate refs.

Audit base: eaf36fa3fe88d08f7e958b1ce56913e7b0f31a10. Read-only judgement audit; no compile, build, model load, benchmark, GPU job, product-code edit, merge, or deploy. Banked results are not represented as fresh executions.

Sources read this run: RULING-4973 and the ERRATUM-4972 terminal/manifests/diagnosis/validation; the downloaded raw archive `https://drop.junkyard.sh/r4960-erratum4972-raw.tar.gz` and extracted raw payloads/logs; both frozen pin files; operator orders; the prior cope-4971 card; `git show --stat` and candidate/rollback diffs; fresh GitHub, `/srv/fleetwork/mlx-rocm.git`, box, and GitHub API reads. Scratch recomputation is in `/home/cloudy/cope-4973-audit/`.

## PER ASSERTION

1. **FOLLOWS: YES for the literal file, rule, and fingerprint finding.** `git show --stat eaf36fa3...` shows only `evidence/p13-1218/r4960-erratum4972-review/RULING-4973.md` added; its lines 1-18 say `WEAK — HOLD remains` and identify the candidate wheel fingerprint error. Provenance qualification: its Sources line names parent record `23a3ae26e9c948413c8255c9ca4538871e1b511e`, not eaf36fa3... itself.

2. **FOLLOWS: YES.** Terminal line 5 and validation `expected.candidate_wheel_md5`/arm rows use `903a30c12435f2aa9b9bfa124580191a` as candidate wheel MD5. `artifact-manifest.json` instead records wheel `e14f0ba5be98de041fff43702445239b` and libmlx `903a30c12435f2aa9b9bfa124580191a`. Fresh MD5 reads of extracted `artifacts/c3b59f3e-wheel.whl` and `artifacts/c3b59f3e-libmlx.so` reproduce those respective values; the wheel SHA256 is `16475a80fd2f1ac1ebf163bce304a255b201e2896c26d3098b47cb4e8d43bef7`.

3. **FOLLOWS: YES.** Fresh download is 90,163,168 bytes; MD5 `5bdc4d962978aeb1f0374404ccb39a36`, SHA256 `1eeee34e158675cebc3a85e1688432bdd5914677c52ef88e698089d4d63fd665`; tar listing has 694 members. Fresh `git archive` extraction at both 23a3ae26... and eaf36fa3... passes all five entries in `MD5SUMS` (five-check denominator: five listed files).

4. **FOLLOWS: YES for the banked/raw findings; no fresh GPU execution is claimed.** Raw `arms/packed-r1/logits.bin` hashes to `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; raw `reference/llamacpp-model-f32.bin` hashes to `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`. Each is 513,024 bytes = 128,256 float32 elements; direct comparison gives exactly 2/128256 equal elements (and 2/128256 equal 4-byte elements). New-lever raw steady medians give packed 114.632261206884 tok/s = 60.174415% and unpacked 114.8008196346264 tok/s = 60.262897% of the frozen Llama AR anchor 190.5 tok/s; denominator for each rate is 511 decode tokens, and each median uses 9 steady samples. Both are below the 80% threshold 152.4 tok/s. Raw pytest `exit-codes.jsonl` has 47 rows: 19 PASS + 2 SKIP + 18 FAIL + 5 TIMEOUT + 1 COLLECTION_ERROR + 2 ERROR = 47; failures are 18+5+1+2=26, with raw OS wait and runner status both 26.

5. **FOLLOWS: YES for current named refs and hosted PR state; CANNOT TELL for the historical fast-forward operation.** Fresh `git ls-remote` reads resolve hosted GitHub and the named bare mirror `/srv/fleetwork/mlx-rocm.git` `candidate/r242-repeat-control` to eaf36fa3fe88d08f7e958b1ce56913e7b0f31a10. Ancestry checks show 2a562657... and 23a3ae26... are ancestors of eaf36fa3..., consistent with fast-forward, but ref readbacks do not prove the historical command. GitHub API returns exactly one open PR, #23, at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`, unmerged. Additional delivery facts: bare mirror and box PR branch `fix/jimmy-correctness-20261226` remain `fbb5bd48d5b7d8c0fed4e8c0380ea4bda619d8d0`; separate box candidate remains `82600f5c13c62fee0bca57fcb4088ceb76592422`.

6. **FOLLOWS: NO as an exact raw-source claim; YES for withdrawal and no-clear.** `ERRATUM-4972.md` withdraws the invented wait-for-deviation precondition after operator msgIds 1588490990111563788 and 1588491301027057756; the earlier msgId 1586381313068503157 requires a cope check and no stop. RULING-4973 clears no operator gate. But the asserted prior k3 correction does not reproduce from raw absolutes: the five raw prior packed-k3 rates have median 36.84938060148159 tok/s, and the frozen denominator is 183.16 tok/s; `100*36.84938060148159/183.16 = 20.118683446976192%`, which rounds to **20.118683%**, not 20.118684%. ERRATUM's 20.118684% follows only after rounding the numerator first to 36.849381: `100*36.849381/183.16 = 20.1186836646%`. The below-80% conclusion is unchanged.

## COPES FOUND

- **Stale/rounding number:** ERRATUM-4972's k3 correction uses a rounded numerator; raw full precision gives 20.118683446976192% (20.118683% at six decimals), not the asserted 20.118684%.
- **Stale/unsourced delivery status:** RULING-4973 says both remotes now read 23a3ae26..., while the asserted current record is eaf36fa3.... Fresh named hosted/bare candidate refs do match eaf36fa3..., but the bare/box PR branch and separate box candidate lag as detailed above.
- **Mechanism as measurement / clearing label:** `diagnosis.json` calls the remaining mismatch “numerical engine/reference behavior.” Raw bytes prove a 2/128256-element mismatch, not that causal mechanism; the label cannot clear the external reference gate.
- **Self-graded pass control:** internal `all_gates=true` fields for capture/decode/MTP are banked flags, not fresh operator-gate passes. External reference, 80% decode, and pytest gates remain false.
- **Wrong denominator control:** the 18 FAIL-only rows are not the failure total; the correct 26-failure denominator includes 5 timeouts, 1 collection error, and 2 errors. RULING-4973's 26 is correct.
- **Invented gate:** the prior operator-deviation precondition is withdrawn by ERRATUM-4972; this audit adds no gate. The 80% comparisons use the frozen anchors and the brief's stated threshold.
- **Hardware excuse:** the current full-dequant control remains invalid with raw exit 2/HBM exhaustion; it is preserved as a failure, not used as a clearance.
- **Regression follow-up / footnote:** the exit-2 control and failed decode/exactness/pytest gates remain stops, not a hidden footnote or merely a future item.
- **Skipped rollback:** not hit. Candidate c3b59f3e... minus rollback def837d6... changes only `harness/f32_logits.py` (5 insertions, 10 deletions); raw rollback decode recomputes to 148.7516092303476 tok/s = 78.084834% of 190.5 tok/s, still below 80%.

## REFUTED BY EXAMPLE

The operator's byte-exact reference exemplar refutes any clearing-label interpretation of the external mismatch: the actual full-f32 reference payload `51f7b002...` differs from arm payload `11488eff...` at 128,254 of 128,256 elements. The known-good rollback exemplar `def837d62b47c7724a214c6cce86abdec73148cd` also does not clear the decode gate: 148.7516092303476/190.5*100 = 78.084834%, below 80%. The frozen reference pins therefore support HOLD rather than a necessity claim that the candidate is byte exact.

## THE GAP

- No server-side reflog or terminal record proves the historical controlled fast-forward; only current refs and ancestry are independently established.
- The bare mirror's PR branch and the separate box remote are not at hosted heads; no all-remote delivery or PR-delivery claim follows.
- The numerical-engine mechanism is not independently isolated. The raw reference mismatch remains open despite packed/unpacked byte equality.
- Fresh local targeted tests did not execute because pytest is absent; `mlx.core` is also absent. The earlier targeted path `evidence/p13-1218/r4948/test_r4948_finalize.py` is absent at this base. Banked pytest 26 and decode results are not fresh passes.
- No fresh model, benchmark, or GPU run was permitted or performed; no current gate is cleared by this audit.
- The named order artifact contains no later deviation, and the fleet inbox returned no messages this turn; out-of-band messages are not excluded.

## CHEAPEST NEXT TEST

Run the existing reference runner once with the frozen 1021-token prompt, capturing five packed and five unpacked raw logits (denominator: five processes per arm; exactness denominator: 128,256 elements). If the raw reference SHA256 is `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` and direct comparison gives 128,256/128,256 exact elements, only then can the external exactness gate change; if it is `51f7b002...` or any other hash, HOLD remains. Correct ERRATUM-4972's k3 display to 20.118683% (or explicitly declare rounded-input arithmetic) before citing 20.118684%. A provisioned pytest run is separately required; neither result clears decode by itself.

## GATES / ENVIRONMENT

gates: ruff check ✗ rc=1 — Python 3.13.12, ruff 0.17.8 (/home/cloudy/.local/bin/ruff); SIM401 at `evidence/p13-1218/r4960-ruling-4970/audit_ruling_4970.py:142:40`; pre-existing, no fix made.
gates: ruff format --check ✗ rc=1 — ruff 0.17.8; 1 file would be reformatted and 3732 already formatted (3733 checked files); same pre-existing Python file.
gates: targeted tests ✗ rc=1 — `/usr/bin/python3` 3.13.12; `No module named pytest`; 0 tests executed for existing target `tests/test_qwen3_generation.py`; `mlx.core` absent.
model_origin: toggle

## DELIVERY

Fresh branch `cope/4973-r4973-judgement-audit`, card `cope-4973-CARD.md`, based directly on eaf36fa3fe88d08f7e958b1ce56913e7b0f31a10. Hosted GitHub and `/srv/fleetwork/mlx-rocm.git` readbacks and the run-record card link are required at exit. No merge or deploy.
