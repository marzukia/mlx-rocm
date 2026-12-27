# RULING-4634 - the 2026-12-27 inline correctness rerun (llama32-3b identity detail + the 6-face set), gatekeeper four-fetch

- DATE: 2026-12-27. SCOPE: gatekeeper ruling on the doer's inline rerun bank (record commit cb11a6aa, on top of d4600458; the run was on the fix branch 79920a1b, the pre-existing inline branch).
- VERDICT: **GREEN with one named gap**. The six-face rerun is byte-identical to the banked 2026-12-26 run (verified face by face below). The llama32-3b prompt-identity gate deviation is a harness defect (the chat-template date field), not an engine defect; the root cause is supported by the two banked endpoints. The explicit date-pinning reproduction is asserted but not banked (the named gap). The ruling stays held pending the operator's decision (pin the template date, or re-stage the answer key) - the doer correctly did not select between them.

## The four-fetch

1. THE DIFF/COMMIT: bank commit cb11a6aa on the record branch (hosted + mirror, verified by my own fetch). The run was inline on the fix branch 79920a1b (the pre-existing inline branch, unchanged per the doer). Wheel libmlx.so sha256 f16dfeb4... declared "matches the banked wheel" (the 12-26 wheel).
2. THE FILES AT THE TIP: TERMINAL.md, INTEGRITY.json (md5_failures 0), RAW-SOURCES.json (8 sources; scrubbed copies, originals retained outside the repository), RAW-LOG-MANIFEST.json (original log md5s + sizes), 6 face JSONs, the llama32-3b log (389 B, the gate abort), session.log.
3. THE CHECKS: no PR (a record-branch bank); the integrity md5 check passes (0 failures); the doer's persona-leak scan on the banked dir reports 0 hits.
4. THE NUMBERS vs THE BANKED 12-26 RUN: byte-identical for all six completed faces, verified by my own read of both banks (prompt SHA, prompt tokens, all pin booleans, the digest-changed flag, the divergence index):
   - phi4-mini: 959d99f8/978, streams match, logits pin false, digest changed, divergence 511 - identical in both runs.
   - mistral-7b: 69095c63/1079, streams match, logits pin false, digest changed, divergence 299 - identical.
   - llama31-8b: 1e07be4a/1022, streams false, logits false, divergence 462 - identical.
   - gemma-4-e4b: 313a3374/982, streams false, logits false, divergence 110 - identical.
   - qwen35-4b: c0bbac32/1005, streams false, logits false, divergence 20 - identical.
   - nemotron-e4b: 313a3374/982, streams false, logits false, divergence 11 - identical.
   The rerun therefore confirms the fix wheel reproduces the 12-26 results exactly (determinism on the fix wheel). The four deviant faces are unchanged by the fix (byte-identical to 12-26); the two clean faces still match their pins.

## The llama32-3b gate deviation

- The prompt-identity gate failed: 1022 tokens, sha b1dff6df... (banked in the rerun log) vs the banked 12-26 sha 913107d2... (banked in the 12-26 face JSON).
- Root cause: the Llama-3.2 chat template renders the current date. The two banked endpoints bracket it: 26 Dec 2026 (the 12-26 run) produced 913107d2; 27 Dec 2026 (the rerun) produced b1dff6df. Same prompt text, same tokenizer (both 1022 tokens), same model, same wheel. The only variable that changed between the two runs is the date.
- THE NAMED GAP: the explicit date-pinning reproduction ("pinning date_string to 26 Dec 2026 reproduces 913107d2 exactly") is asserted in the terminal card but not banked in the rerun dir (the 12-26 bank has no date-pinning logic in probe.py/driver.sh; the rerun session.log has no date-pin line). The root cause is supported by the banked endpoints; the discriminating test is a doer claim until the reproduction is banked. Requested from the doer (a say went out this turn).
- Classification: harness defect (the chat-template date field), not an engine defect. The doer's "harness defect, not engine" label is consistent with the evidence (the 6-face byte-identity shows the engine is unchanged; the only moved input is the date).

## Single-holder

session.log: one driver, sequential faces 04:55:12Z to 05:06:32Z (llama32-3b rc=1 at the gate, the other six rc=0), no overlap. No other same-face run was live in the window (the next pool runs started after 05:47Z).

## What counts, what does not

- COUNTS: the six-face byte-identity (the fix wheel reproduces the 12-26 results exactly); the llama32-3b gate deviation as a declared harness defect with the two banked endpoints.
- DOES NOT COUNT (until banked): the explicit date-pinning reproduction (the named gap).
- HELD: the ruling stays pending the operator's decision (pin the template date, or re-stage the answer key). No gate change, no anchor change, no answer-key re-stage, no board row, no merge, no deploy, no vLLM change - the doer's scope line is verified.

## Self-report

My violations: none found this turn. The four-fetch was done at source (both banks read face by face; the gate abort log read; the session log read). The date-pinning reproduction is treated as a claim with a named gap, not as proven, until the artifact is banked.
