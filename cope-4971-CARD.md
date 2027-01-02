VERDICT: BROKEN — the HOLD direction is supported, but the RULING-4972 wait-for-operator-deviation judgement is contradicted.

Audit base: c230e637ffe9307f1a24cf7153eecfecb3f9756b. Read-only judgement audit; no compile, build, model load, benchmark, GPU job, merge, deploy, or product-code edit. Banked gates are reported as banked, not as gates executed here.

## PER ASSERTION

1. FOLLOWS: YES for the literal ruling text and the HOLD direction; CANNOT TELL for independent fresh raw execution.
   Source read: `evidence/p13-1218/r4960-fresh-mission/RULING-4972.md:3,8-12,15` at c230e637. It says WEAK/HOLD, external reference false, 47 pytest rows/26 failures, and covered decode below 80%. The actual banked full-f32 binary `evidence/p13-1218/r4960-ruling-4968/full-f32-logits.bin` hashes to `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`; the ten raw arm payloads in that earlier archive also hash to `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`, so the hashes are unequal (cross-archive banked evidence, not fresh candidate bytes). `ab-summary.json` records full-f32 matches 0/5 per arm (banked, not rerun). The fresh pytest denominator recomputes as 19 PASS + 2 SKIP + 18 FAIL + 5 TIMEOUT + 1 COLLECTION_ERROR + 2 ERROR = 47 rows; failures are 18 + 5 + 1 + 2 = 26, not merely the 18 FAIL rows.

2. FOLLOWS: YES as a statement about what the terminal reports; CANNOT TELL for fresh provenance.
   Source read: `R4960-FRESH-TERMINAL.md:5-6,16-17,41-42`. It reports candidate c3b59f3e41380f4197f0df079bae2b6d766290e2, rollback def837d62b47c7724a214c6cce86abdec73148cd, arm SHA256 11488eff…, corrected-reference SHA256 51f7b002…, runner exit 26 and independent wait 26. The candidate and rollback commits exist; candidate-minus-rollback changes only `harness/f32_logits.py` (5 insertions, 10 deletions). The fresh directory contains only the ruling and this 48-line scrubbed terminal, not fresh raw JSON, payload, or OS-wait artifacts. The same code/wheel fingerprint in the prior banked pytest summary has 27 failures and exit 27; that is preserved history, not proof that the fresh 26 is false, but it is not independently reproduced here.

3. FOLLOWS: YES for the artifact's quoted content; NO for an inferred operator-deviation wait.
   Source read: `evidence/p13-1218/operator-orders/2027-01-01-byte-exact-standing-instruction.md:3-9`. It records msgId 1588490990111563788: “Stop blocking it on me, there is nothing to discuss” and “Deviations are not accepted, it must be byte exact. It is possible, do not tell me it is not we literally have a reference.” MsgId 1588491301027057756 requests the standing-instruction rephrase. The artifact contains no later deviation msgId. The earlier banked order `2026-12-26-continue.md` (msgId 1586381313068503157) instead says “DO NOT GATE on me” and “you fucking do a cope check and do not stop.”

4. FOLLOWS: YES for the named record branch and bare mirror; worktree clean.
   Fresh sources read this run: `git ls-remote https://github.com/marzukia/mlx-rocm.git refs/heads/candidate/r242-repeat-control` -> c230e637ffe9307f1a24cf7153eecfecb3f9756b; `git ls-remote /srv/fleetwork/mlx-rocm.git` for the same ref -> the same full SHA; `git status --porcelain=v1` -> empty. Hosted RULING-4972 HTTP readback was 200. The separate `box` remote is not the named bare mirror and read 82600f5c13c62fee0bca57fcb4088ceb76592422; it is not silently substituted for the bare mirror.

5. FOLLOWS: NO as a current/standing assertion; CANNOT TELL for the exact historical instant at which RULING-4972 was written.
   Source read: RULING-4972 line 15 says no replacement cope run before operator deviation. The run 4971 API record read this run has requested_chain “operator msgId 1588490990111563788 and 1588491301027057756 + RULING-4972 at record c230e637 + fresh cope audit after handoff”, created 2027-01-01T23:56:58.506Z. The lane ledger also contains fresh cope audits in the same post-order sequence: runs 4963, 4964 and 4965 explicitly name msgId 1588490990111563788, and runs 4966, 4968 and 4970 follow in that sequence. The fleet inbox and provisioned mail-history reads returned zero messages, and no later operator deviation is present in the named artifact. Thus the ruling's own sentence is not evidence of absence, and the ledger affirmatively shows cope work while no deviation is banked.

## RECOMPUTATION

Denominators are the frozen pin rows' `decode_tok_s`, not run wall time and not the 80% threshold itself. Numerators are the absolutes quoted by RULING-4972; the scrubbed terminal supplies only rounded medians.

| face | numerator tok/s | denominator tok/s | recomputed percent | ruling percent | below 80% |
|---|---:|---:|---:|---:|---|
| AR packed | 114.631485 | 190.5 | 60.174008% | 60.174008% | yes |
| AR rollback | 148.751609 | 190.5 | 78.084834% | 78.084834% | yes |
| AR unpacked | 114.830844 | 190.5 | 60.278658% | 60.278658% | yes |
| MTP k1 | 43.550580 | 169.01 | 25.768049% | 25.768049% | yes |
| MTP k2 | 39.928313 | 175.81 | 22.711059% | 22.711059% | yes |
| MTP k3 | 36.849381 | 183.16 | 20.118684% | 20.118683% | yes |

The k3 last-digit mismatch is a finding, although it does not change the below-80% result. The 80% absolute thresholds are AR 152.4, MTP k1 135.208, MTP k2 140.648 and MTP k3 146.528 tok/s; every quoted numerator is below its own threshold. This is one AR face plus three MTP legs, not an all-seven-face pass.

## COPES FOUND

- Invented gate: RULING-4972 line 15 makes an operator deviation a precondition, while msgId 1588490990111563788 says to stop blocking on the operator and says deviations are not accepted; the earlier continue order expressly requires a cope check without stopping.
- Unsourced status / self-graded pass: line 15 asserts the absence of a replacement cope run from the ruling itself. The run record and lane ledger show fresh cope audits; the fresh terminal is a scrubbed summary without its raw artifacts. No banked capture or pytest gate is converted into a pass by this audit.
- Stale/rounding number: MTP k3 recomputes to 20.118684%, not the quoted 20.118683%, using 36.849381/183.16 × 100. The fresh 26-failure pytest report also lacks the raw fresh status needed to reconcile it with the preserved same-fingerprint 27-failure run.
- Scope qualification: the separate box remote remains at 82600f5c…, so an unqualified all-remotes claim would be stale; assertion 4 names hosted GitHub and the bare mirror, which do match.
- No additional footnote-voiding, mechanism-as-measurement, clearing-label, hardware-excuse, regression-follow-up, or skipped-rollback hit was found in the named record. The rollback is named and the candidate/rollback diff was inspected; fresh raw rollback provenance remains a gap, not a pass.

## REFUTED BY EXAMPLE

The operator's byte-exact reference exemplar does not match the banked arm payload set used by the ruling: the actual full-f32 reference payload hashes to 51f7b002… while all ten read banked arm payloads hash to 11488eff…. This is cross-archive banked evidence, not a fresh candidate-byte hash. The controlled candidate/rollback pair also shows a one-file code delta, supporting rather than independently proving the fresh rollback comparison. Separately, operator msgId 1586381313068503157 (“do a cope check and do not stop”) and msgId 1588490990111563788 (“Stop blocking it on me”) refute treating another operator decision as a prerequisite for the audit.

Deliberate bad cases executed in `/home/cloudy/cope-4971-scratch/equality-controls.log`: arm != reference (expected false equality), one-nibble-mutated arm != reference (expected false equality), stale record 8030ef… != current c230e… (expected false equality), and FAIL-only count 18 != the claimed 26-failure denominator (expected bad denominator).

## THE GAP

No fresh raw terminal archive, fresh reference/arm payload set, fresh wheel/libmlx/model binaries, or fresh OS-wait JSON is supplied in `r4960-fresh-mission`; exact fresh hashes, capture gates, decode absolutes, and pytest status cannot be independently re-derived. Only one AR face and three MTP legs are covered. No later operator deviation is banked, and the empty inbox/mail surfaces cannot exclude an out-of-band message. Complete sent-message bodies were not available on the read surfaces. Local targeted tests did not execute because pytest is absent; `mlx.core` is also absent. Full-tree ruff gates fail on pre-existing `evidence/p13-1218/r4960-ruling-4970/audit_ruling_4970.py`, not on this Markdown card.

## CHEAPEST NEXT TEST

Read the operator channel burst around msgIds 1588490990111563788 and 1588491301027057756 for a subsequent deviation msgId. If a later deviation exists, quote its msgId and re-evaluate assertion 5 against the run ledger; if none exists, the invented-gate finding stands and the next action is the byte-exact reference/test work, not another wait. The targeted pytest command remains `python3 -m pytest -q evidence/p13-1218/r4948/test_r4948_finalize.py` in a provisioned environment: rc=0 would pass only that targeted gate, while nonzero preserves the failure; neither outcome clears the reference or decode HOLD.

## GATES / ENVIRONMENT

gates: ruff check ✗ rc=1 — SIM401 at `evidence/p13-1218/r4960-ruling-4970/audit_ruling_4970.py:142:40`; Python 3.13.12, ruff 0.17.8; no fix made.
gates: ruff format --check ✗ rc=1 — 1 file would be reformatted, 3730 files already formatted; same pre-existing Python file; no fix made.
gates: targeted tests ✗ rc=1 — `/usr/bin/python3: No module named pytest`; 0 tests executed; `mlx.core` absent.
model_origin: toggle

## DELIVERY

Branch `cope/4971-r4972-judgement-audit`, card `cope-4971-CARD.md`, based on c230e637ffe9307f1a24cf7153eecfecb3f9756b. Hosted GitHub and `/srv/fleetwork/mlx-rocm.git` readbacks and the run-record card link are part of this delivery.
