# Clean decode rerun — 2026-12-30

Operator msgId 1587641186498384064 authorizes inclusion only when decode improves.

## Question

Does the minimal route-selection change improve decode without regressing prefill or exactness?

## Base and controls

- Resolve candidate/r242-repeat-control with ls-remote in the first command and use the hosted record head, not mirror-only 33b4a1e5.
- One owner: Jimmy. Self-dispatch through Jimmy's own key; no duplicate launch.
- Dispatch limits: wall_timeout=null, token_budget=null, memory_max=12G. The explicit 12G bound avoids the prior 8G soft stop. Report reasoning separately.
- Rollback to the known-good hosted base and rebuild only the minimal route-selection change. Do not carry mirror-only commits.
- No anchor, gate, answer-key, precision, hardware, board, merge, deploy, database, remote-history, or vLLM change is authorized.

## Required evidence

- Use the same harness, weights, prompt, window, device and environment in every arm. Rotate arm order and use at least five processes per arm for any claim under 2%.
- Measure prefill and decode together. Bank per-run result files, raw payloads, stream and logits hashes, the binary digest and the device line. CPU-arm numbers are void.
- Recompute every percentage from absolutes against the frozen pins. Name the leg, regime, units, denominator and reference deficit for every figure. Preserve negative faces.
- Include only a valid terminal with gate results and a countable decode improvement; otherwise keep the work as a branch item with no pull request.

## Delivery and exit

- Do not open a second pull request while pull request #23 is open. Push the feature branch to the bare mirror and GitHub only after a valid result and controlled integration.
- Bank the evidence card and source link on the record branch and record the URL before exit. End after delivery; no in-run CI wait or inbox loop. Fresh cross-agent xhigh review precedes any merge.
