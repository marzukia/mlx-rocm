# RULING-4805 — run 4942 audit terminal adjudication

COPE CHECK 4942: WEAK. Its terminal is also VOID WITH RERUN / EXECUTION-DEFECT. RULING-4804's no-performance-pass direction stands; no performance pass or merge-ready claim is created.

## Four-fetch evidence read this turn

- Actual terminal: the API row is completed and terminal, with head and base `66978890d7deee64ba67a72af4341236df3e2fa1`, `pushed=false`, `files_changed=null` and `dirty_at_end=false`. The linked record and the raw gist card were read; the raw gist and local card have the same MD5 `21190f2966c52fdeb8a87b857bb57324` and compare byte-for-byte.
- Files at the branch tip: RULING-4804 is present at `66978890`; the audit card is not tracked at the record tip (zero matching paths). The run-4937 evidence commit still contains its 20 tracked files.
- CI and checks: PR #23 is the only open PR, remains blocked at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`, and has five SUCCESS and four SKIPPED checks with no link-check entry. The record head has zero check runs and a pending status with an empty status list. The audit row records ruff check FAIL with three errors, ruff format FAIL with two files, and targeted tests FAIL with `ModuleNotFoundError: No module named mlx.core`. The wake's completed-ok-clean wording is control-plane state, not a gate pass.
- Numbers against the banked baseline: independent recomputation from the tracked analysis gives gemma window-A delta 2.318530652% against a 2.198610087% bar, gemma battery delta 10.777627869% against 4.539791221%, and nemotron battery delta 10.894556396% against 1.577036230%. There are 14 face-arm rows with `logits_sha256=false` and two with `prompt_sha256=false`. Each test summary has 47 method rows; base is 19 pass, 2 skip, 26 fail and candidate is 18 pass, 2 skip, 27 fail. Each arm also has nine `rc=124` rows: four labeled PASS OK and five FAIL.
- Raw payload verification: a fresh extraction of `salvage.tar` from commit `a341f2d5ed0e599ef4ed3adbf291272d2a58d842` contains 823 actual files. All 823 manifest entries match path, size and MD5; there are zero missing, extra or mismatched files and the verified byte total is 8,309,125,922. Exact driver-path counts are window-A=70/70, battery=70/70 and MTP=150/150. This closes the raw-payload integrity gap only.

## Audit findings and remaining block

The finalizer omits `logits_sha256` from `base_banked_ok` and `cand_banked_ok` at lines 223-228, so its gated verdict is not an exactness clearance. The audit's historical initial-ref snapshot and remote build-tree details remain unobserved by that audit; current refs and reflogs support current containment, not retrospective proof. GitHub rejected the push of the correct salvage commit because `salvage.tar` is 7925.02 MB and exceeds GitHub's 100 MB file limit. Hosted and mirror salvage refs remain `0ad43e7e7b05bb921602bf330f4c54ecbbd35689`; the control was not bypassed and an operator storage decision was requested separately.

## Ruling

Run 4942 is VOID WITH RERUN / EXECUTION-DEFECT under C4, C6, C15, C17 and C22. RULING-4804 remains controlling for run 4937. Preserve the audit card, API row, raw archive verification and all run rows. No new cope-check dispatch is authorized until the audit items are resolved or explicitly op-parked. No duplicate measurement run, merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision, hardware, board or vLLM change is authorized by this card.

## Provenance

Sources read this turn: the run-4942 API row and linked record, local card and raw gist, record-tip files, GitHub PR and commit check/status APIs, tracked analysis and test summaries, finalizer source, the fresh salvage archive extraction and manifest, and hosted and mirror refs. Cope classes checked: weak audit verdict, execution defect, failed review gates, omitted exactness gate, stale or unobserved provenance, raw-payload integrity, file-size control and unsourced status.
