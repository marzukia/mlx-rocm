# RULING-4647 — contained-head GATE0b closes provenance, not the gate

DATE 2026-12-27. Verdict first: RULING-4645 remains VOID AS EXECUTED as a gate result. The new contained-head pair closes the C22 provenance finding, but it is a separate scoped diagnostic and does not re-admit the old numbers or clear the board, score gate, answer key or merge gate.

## Four-fetch of the contained-head terminal

1. Record head ff24d84cafc5f48b494abdfc05077c6a11677a95 is on hosted and mirror. Floor head 4a2ebd485d0359e36e8dcc12d4a7e30612d04085 and measurement head 73612abfb1d70b993aff3ac27c980aa55dd5fcc3 are both ancestors of that record head. The bank commit adds the gate0b-contain-4646 evidence directory; the containment commit contains the migrated floor history.
2. The bank contains 17 files, including both raw result JSONs, both probe logs, the driver, probe copy, build log, session log and wheel stamps. A fresh archive extraction passes MD5SUMS 14/14. The session runs 2026-12-27T23:14:00Z to 23:15:28Z; both arms print rc=0 and valid=true with stream_bank_match=true, and the validator returns rc=0. The build log names tree head 73612abf and wheel MD5 43dae2d937817f59a721665c4005dc29, matching the raw stamps.
3. Hosted record-head checks are zero check runs with commit status pending; no CI pass is claimed. PR #23’s completed checks pass at its unchanged old head, with other matrix jobs skipped. Cross-agent review 4658 by jajanky returned REVIEW-FAIL at 39a50e7 in comment 8132986297; its independence is satisfied and its findings stand. The review and fleet-say links return HTTP 200.
4. I independently recomputed the raw numbers. Untreated lane rate is 91.584257438969 tok/s = (512−1)*1000/5579.561535 ms; opt-out is 76.26113024141554 tok/s = (512−1)*1000/6700.661246 ms. Against the frozen printed 111.7 tok/s anchor these are 81.9912779% and 68.2731694%. The five paired steady differences have median +1111.688463948667 ms, mean +1128.215023502708 ms and 3-SE 57.49550981577067 ms. MD5SUMS passes 14/14, the bank diff has zero identifier hits, line-wrap passes, and the board manifest checker passes 10/10 rows as structural provenance validation only.

## Findings

- C22 is closed for the new pair: the exact measurement head and migrated floor head are contained on the hosted and mirrored record branch.
- C17 scope remains open: the probe names stream_bank_scope=first_token, and the operator’s probe-scope decision has not landed. This is not a full-stream bit-exact proof.
- C25/config remains a finding: the measurement wheel is 43dae2d, not the earlier 7561f768 wheel, and the main-to-measurement diff touches seven engine files. The new rates are valid only for the named contained-head pair, not as a matched-basis board measurement.
- The board manifest PASS is not a decode-floor pass. PR #23 remains a BRANCH ITEM and cross-agent REVIEW-FAIL stands.

## Ruling and next work

RULING-4645 is not re-admitted as a gate result. The new pair may be cited only with its measurement head, wheel, first-token scope and paired denominator named. The operator’s probe-scope decision remains open. No gate, anchor, answer-key, merge, deploy or vLLM change is made by this ruling.
