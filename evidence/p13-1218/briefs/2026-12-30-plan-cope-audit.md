# Plan cope audit — 2026-12-30

Origin: operator msgId 1587647707512832222 plus the revised 1.5x structural decode plan.

fix-round-override: operator 1587647707512832222 authorizes this read-only plan audit alongside active run 4917; distinct workstream.

## Question

Does the revised plan match the operator's structural expectation without inventing a gate or hiding missing faces?

## Assertions to attack

1. A 1.5x current result produces relative total-anchor changes of 30.398156% for autoregressive faces, 6.884730% for speculative legs and 21.399317% for the full board.
2. A 1.5x result alone clears five of seven autoregressive faces but not gemma, nemotron or any speculative leg.
3. The active run is continued without a duplicate launch, and mirror-only commits are not counted as delivered results.

## Exemplars

Frozen pin tables, the banked board manifest, run 4914, run 4915, run 4916 and RULING-4789 and RULING-4790 are facts to check, not conclusions to copy.

## Standard

Operator msgId 1587647707512832222, verbatim "Fix the plan and go". Hunt stale numbers, wrong denominators, mixed builds, unsourced status, self-graded passes, hardware excuses, invented gates, regressions named as follow-ups and skipped rollback. Attack items not listed here too.

## Output

Return VERDICT: HELD, WEAK or BROKEN first. For every assertion give the source read, what it says and whether it follows. Recompute every ratio from absolutes with its denominator named. Name copes, refuted-by-example items, the gap and the cheapest next test. Write the card incrementally under evidence/p13-1218/decode-floor/ and record its URL.

## Hygiene and exit

Read-only job: no compiles, builds, benchmarks, model loads, full fleet dumps or whole-binary symbol dumps. Use bounded reads and scratch in the agent's own home. Dispatch limits: wall_timeout=null, token_budget=null, memory_max=12G; report reasoning separately. Aim inside 15 minutes and 20 tool calls.

Post the card on candidate/r242-repeat-control, verify hosted and mirror readbacks, record the URL and stop. No in-run CI wait or inbox loop.
