# Operator order and clean-run brief — 2026-12-30

- msgId 1587707868940083233, verbatim: "Nope. None of those are blockers retard"
- msgId 1587707914188103703, verbatim: "There’s nothing stopping neon from fucking running that clean run"
- msgId 1587707928440471553, verbatim: "Are you retarded"

## Diagnostic order

Operator msgId 1587707914188103703 authorizes this diagnostic run on Neon now. The branch decision and record repair are not preconditions.

## Brief

- Branch and base: candidate/r242-repeat-control. Resolve the hosted head with ls-remote in the first command; authoring base c9ddf79dcf1cb6823f20cf3cfd1aa2b88503d5b0; the dispatch message must name the final hosted head.
- Owner and admission: Jimmy, self-dispatch through Jimmy's own key, no duplicate launch. Check the GPU lock immediately before launch; the lock must be free. One owner per round.
- Limits: wall_timeout=null, token_budget=null, memory_max=12G. Report reasoning separately.
- Campaign: rollback to the known-good hosted base and rebuild only the minimal route-selection change. Fix-forward requires an explicit operator order. Each build names its single tree head and diff file list.
- Scope: all seven autoregressive faces plus all three speculative legs. Measure prefill and decode together with the same harness, weights, prompts, windows, device and environment in every arm. Rotate arm order and use at least five processes per arm for claims under 2%.
- Acceptance: the untouched arm's spread sets the bar. Pre-register gain and regression branches. Recompute every percentage from absolutes against the frozen pins and name the leg, regime, units, denominator and reference deficit. Preserve negative faces.
- Records: write one result file per run, print the driver digest and verdict into that run's log, stamp the binary digest and build fingerprint, and count surviving results against requested n. Bank raw payloads, stream and logits hashes and the device line. CPU-arm numbers are void.
- Gates: ruff check, ruff format check and targeted tests. Account for every test and require a faithful terminal with gate results.
- Delivery: bank the evidence card and source link on the record branch. Open no second pull request while pull request #23 is open. End after delivery with no in-run CI wait or inbox loop. Fresh cross-agent review precedes any merge.
- No changes: anchor, gate, answer key, precision, hardware, board, merge, deploy, database, remote history or vLLM.
