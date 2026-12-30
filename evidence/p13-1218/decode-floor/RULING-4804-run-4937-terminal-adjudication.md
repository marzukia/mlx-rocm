# RULING-4804 — run 4937 terminal adjudication

VERDICT: VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / EXACTNESS-GATE / TEST-GATE / PROVENANCE-HOLD. No performance pass is accepted. The card's gated arithmetic is preserved as evidence, not accepted as a terminal result.

## Four-fetch evidence read this turn

- Actual diff and commit: `4655f5b8ceea44a0d54333a1dd0e89e3fdf52651` added the 20 run-4937 evidence files; `0ad43e7e7b05bb921602bf330f4c54ecbbd35689` added one peer-audit file; `e396d7a9d9e8bed16df2efe1a11f60c33c813ee1` changed only the terminal card's paragraph layout. At the first read, hosted was `0ad43e7e` and the bare mirror was `e396d7a9`; the mirror commit is a descendant of the hosted commit.
- Files at the branch tip: the run commit contains 20 tracked files. The raw manifest contains 823 entries totaling 8,309,125,922 bytes; independent path counts are window-A=70/70, battery=70/70 and MTP=150/150. The analysis JSON MD5 matches the manifest. The salvage ref was initially present only on the mirror at `0ad43e7e`; it has now been pushed to hosted and read back.
- CI and checks: PR #23 is the only open PR, remains at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`, and is blocked. Its rollup has five SUCCESS and four SKIPPED checks and no link-check entry. The commit check-runs API returned zero runs for `4655f5b8` and `0ad43e7e`; both commit statuses were pending with empty status lists. The record-branch workflow query returned no runs. These are pending checks, not a green terminal gate.
- Numbers against the banked baseline: the card records `logits_sha256=false` on all seven faces in both arms and `prompt_sha256=false` for llama32-3b; battery stream matching is false for gemma-4-e4b and nemotron-e4b. Independent recomputation from the analysis absolutes gives gemma window-A delta 2.318530652% against a 2.198610087% bar, gemma battery delta 10.777627869% against 4.539791221%, and nemotron battery delta 10.894556396% against 1.577036230%. Each percentage uses candidate minus base divided by the same base median; each bar uses the untouched base spread divided by that base median.

## Findings

1. The exactness gates are not resolved. RULING-4802 already requires resolved exactness gates for a faithful terminal; calling the mismatches banked reference drift does not close them under C4.
2. The targeted-test summaries contain 47 methods per arm: base 19 pass, 2 skip, 26 fail; candidate 18 pass, 2 skip, 27 fail. Ruff is clean, but the test gate is not green and the candidate has one additional failure.
3. The named build head and both binary MD5 values read back correctly, but the base and candidate trees still contain untracked test directories and the candidate still has the named qmm.hip modification. The tracked build logs do not carry the complete start/done and binary-digest evidence required by C15.
4. The initial hosted/mirror divergence and mirror-only salvage ref are provenance defects. They were corrected by fast-forward and ref pushes, not by history rewrite; the exactness and test defects remain.

## Ruling

Run 4937 is VOID WITH RERUN under C4, C6, C15, C17 and C22. Preserve the raw payloads, salvage ref, driver and finalizer logs, analysis, test summaries and all run rows. Do not launch a duplicate measurement run. A separate cope-check is required by C20.

A faithful rerun requires resolved banked exactness gates, delivered test and gate results, clean named build trees, complete CI and link checks, and hosted plus mirror readback of the record and salvage refs. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision, hardware, board or vLLM change is authorized by this card.

## Correction readback

Immediately before this ruling commit, hosted and mirror both resolved `candidate/r242-repeat-control` to `e396d7a9d9e8bed16df2efe1a11f60c33c813ee1`; hosted and mirror both resolved `fleetwork-salvage/4937` to `0ad43e7e7b05bb921602bf330f4c54ecbbd35689`.

## Provenance

Sources read this turn: the terminal card, analysis JSON, raw manifest, driver and finalizer logs, test summaries, build scripts and logs, remote build-tree status and binary MD5 readback, hosted and mirror refs, salvage refs, GitHub PR and commit check/status APIs, the banked board, and RULING-4802 and RULING-4803. Cope classes checked: execution defect, terminal fidelity, exactness gate, test gate, provenance hold, count mismatch, missing CI/link check, unsourced status and mirror-only artifact.
