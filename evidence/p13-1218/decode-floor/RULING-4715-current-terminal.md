# RULING-4715 — current bank terminal

VERDICT: FAIL-WITH-FINDINGS / HOLD for pull request #23 at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. Evidence integrity checks pass; merge readiness does not. C13 remains FAIL_C13 / EXACTNESS_BLOCKED. No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is ordered.

## Scope and supersedure

RULING-4714 remains the ruling for 6f7510fadf42fd6c2185566c7f0c732fc07bf274. This ruling covers 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 and its bank; it does not rewrite either earlier file.

## Four-fetch

1. Actual diff and commit: the graph is linear from 6f7510fadf42fd6c2185566c7f0c732fc07bf274 through 53ed17542a91cbe4a95507fbf8d41c477a46c1f0 to 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The interval 6f7510fa..53ed1754 changes 182 files; 53ed1754..1aea7c32 changes 2 files; the total is 183 files, all under evidence/p13-1218/decode-uplift-f0c8/. The immediate commit adds MANIFEST.md and one MD5SUMS line; its parent adds the bank. The bank interval adds evidence and analyzer snapshots, not product code or gate files; the prior harness change remains at 6f7510fa.
2. Tip files and integrity: a fresh archive of the bank path contains 183 files, and git ls-files --with-tree also counts 183. MD5SUMS contains 182 entries; md5sum -c in the fresh archive returns 182 OK and 0 failures. FILE-COUNT.txt says 177 payload files; RAW-FILE-LIST.json has 177 entries; RAW-LOG-MANIFEST.json has 94 entries for original logs retained outside the repository; SNAPSHOT-MANIFEST.json has 3 snapshots.
3. Checks at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02: Check Lint succeeds; Linux Sanitizer UBSAN, Linux Fedora aarch64, Linux Fedora x86_64, and Linux Sanitizer ASAN are in progress; four other checks are skipped; commit status is pending with zero statuses; formal reviews equal 0; merge state is BLOCKED and review decision is REVIEW_REQUIRED. No separate link check was returned.
4. Numbers: independent recomputation from the archived raw JSONs uses each run’s recorded generation count and the frozen pins, with zero mismatches against analysis-v5.json and analysis-hybrid-v5.json. All validity checks pass, and the battery, hybrid, and final analyzers each return rc=0 when run in scratch.

## Recomputed speed and exactness results

- gemma-4-e4b final median 60.433231 tok/s = 56.060511% of the frozen anchor, spread 0.113423 tok/s; full_streams_match=False; logits_match=False.
- llama31-8b final median 86.762464 tok/s = 83.505740%, spread 0.165870 tok/s; full_streams_match=False; logits_match=False.
- nemotron-e4b final median 60.406621 tok/s = 63.253006%, spread 0.077565 tok/s; full_streams_match=False; logits_match=False.
- qwen35-4b final median 94.797621 tok/s = 71.169385%, spread 0.135430 tok/s; full_streams_match=True; logits_match=False.
- llama32-3b final median 148.856911 tok/s = 78.140111%, spread 0.672848 tok/s; full_streams_match=False; logits_match=False.
- mistral-7b final median 92.005758 tok/s = 84.408952%, spread 0.353908 tok/s; full_streams_match=True; logits_match=False.
- phi4-mini final median 89.239405 tok/s = 79.892037%, spread 0.136868 tok/s; full_streams_match=True; logits_match=False. This is 0.107963 percentage points below the 80% line.
- Only llama31-8b and mistral-7b exceed 80% on the five-process final median ruler: 2 of 7 autoregressive faces. No MTP rows are present, and the banked board remains 0 of 10 rows at or above the trigger.
- phi4-mini hybrid median 91.559681 tok/s = 81.969276%, spread 0.148929 tok/s; full-off median 74.098668 tok/s = 66.337214%, spread 0.045181 tok/s; paired full-off-minus-hybrid median wall difference 1312.444936 ms; full_streams_match=True; logits_match=False.
- gemma-4-e4b hybrid median 59.182912 tok/s = 54.900660%, spread 0.101562 tok/s; full-off median 49.487438 tok/s = 45.906714%, spread 0.111851 tok/s; paired full-off-minus-hybrid median wall difference 1688.939724 ms; full_streams_match=False; logits_match=False.
- The GATE0b control has untreated median 91.578538 tok/s and opt-out median 76.041313 tok/s, a 1140.121221 ms median decode-wall difference; both arms are valid and complete with stream_bank_match=true and matching output gates. This is diagnostic route evidence, not an exactness pass.
- The parity log records maximum absolute difference 0.09898757934570312 for the sampled float32 wide-QMV variants and 128 unequal values out of 128; the log, not a fresh tensor recomputation, is the source for that figure.

## Findings

- Speed uplift is real diagnostically, but the current head is not merge-ready: only 2 of 7 autoregressive faces exceed 80%, no MTP rows exist, and the banked board is unchanged.
- Exactness remains blocked: all seven final-battery logits comparisons fail, gemma-4-e4b full streams differ, and the parity log shows unequal packed-path values.
- Merge controls remain open: four Linux checks are in progress, commit status is pending, formal reviews equal 0, and the pull request is blocked.
- Provenance is disclosed rather than hidden: original probe logs are outside the repository, the initial final-battery session log lacks a DONE line, and the resume log plus preserved per-run JSONs are retained.

## Required next work

A fresh peer review is required at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. No merge is ordered until the current decode trigger, exactness gate, CI, and review controls pass. Cloudy’s self-dispatch cope check remains held until mirror prepare is healthy, as piboy ordered; the peer route is requested for the actual pull request.

## Checks

- Format: git diff --check passed.
- Persona leak: new diff hits 0; tree family hits 25 pre-existing; content scrub remains a branch item.
- Line wrap: the repository detector passed the ruling and failed a deliberate bad case as expected.
- Worktree cleanliness: clean after push; the verdict surface is this tracked ruling and the peer-review request.
