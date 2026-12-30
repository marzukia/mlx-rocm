# 1.5x structural decode plan — 2026-12-30

Operator msgId 1587647707512832222, verbatim "Fix the plan and go".

## Objective

Test whether a 1.5x current decode outcome is achievable through the route-selection structural lever, without regressing prefill or exactness. Include only measured improvement.

## Quantitative plan

- Autoregressive current decode sum 517.7414 tok/s; 1.5x = 776.6121 tok/s. Total autoregressive frozen anchor 851.6 tok/s; relative change = 30.398156%.
- Speculative-decoding current decode sum 72.7 tok/s; 1.5x = 109.05 tok/s. Total speculative frozen anchor 527.98 tok/s; relative change = 6.884730%.
- Full board current decode sum 590.4414 tok/s; 1.5x = 885.6621 tok/s. Total board frozen anchor 1379.58 tok/s; relative change = 21.399317%.
- Required multipliers to 80%: mistral-7b 1.0095x, llama31-8b 1.1784x, phi4-mini 1.2324x, llama32-3b 1.3265x, qwen35-4b 1.4616x, nemotron-e4b 1.5201x, gemma-4-e4b 1.7159x. Speculative legs k=1 4.3475x, k=2 6.0729x, k=3 7.9462x. A 1.5x result alone does not clear gemma, nemotron or any speculative leg.

## Execution

- Continue active run 4917 under this amended plan; do not launch a duplicate. One owner: Jimmy. If the active run cannot cover the required faces, finish its terminal and dispatch one continuation with this brief.
- Resolve the base with ls-remote in the first command and use the hosted record head, not mirror-only commits. Dispatch limits: wall_timeout=null, token_budget=null, memory_max=12G; report reasoning separately.
- Use the same harness, weights, prompt, window, device and environment in every arm. Rotate arm order and use at least five processes per arm for any claim under 2%. Use the median of at least five processes, not process means. Measure prefill and decode together. Bank per-run result files, raw payloads, stream and logits hashes, the binary digest and the device line. CPU-arm numbers are void.
- Pre-register both outcomes and kill conditions before the run. The threshold must sit between the effect under test and the instrument's own repeat spread; the treated difference must beat the same-state repeat spread.
- Include only a valid terminal with gate results and a countable decode improvement; otherwise keep the work as a branch item with no pull request.

## Delivery and exit

- Do not open a second pull request while pull request #23 is open. Push the feature branch to the bare mirror and GitHub only after a valid result and controlled integration.
- Bank the evidence card and source link on the record branch and record the URL before exit. End after delivery; no in-run CI wait or inbox loop. Fresh cross-agent xhigh review precedes any merge.
- No anchor, gate, answer-key, precision, hardware, board, merge, deploy, database, remote-history, or vLLM change is authorized.
