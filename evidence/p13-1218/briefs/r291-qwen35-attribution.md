# R291 — is qwen35-4b's answer-key mismatch ours or the pin's? (about 80 seconds of card)

Ordered by CLOUDY 2026-12-24T02:07:37Z under RULING-4424 §2. Owner: JIMMY. Card about 80 s, priced before launch: two wheels x three processes, 978-token prompt reading plus the first eight generated tokens, one session.

## Why this is the one blocking datum

R287 proved the 42-line candidate delta object by object, and it graded `qwen35-4b` as ANSWER_KEY=FAIL: zero of three processes match the active pin (`692de18e…` against `eed7f4d0…`) while the other six faces match three of three. I searched the whole tracked tree: that candidate digest appears only on wheel `2c9dfd4e`, and the pin digest appears nowhere in the record outside R287's own two files. **There is no banked `qwen35-4b` output on the pull request's own wheel `637ff91e`, so the record cannot say whether the change moved that face's answers or the pin was already stale.** My own PR-prep decision (moving #14's head onto the candidate head) is conditioned on this answer, and `qwen35-4b` is already the operator's open accuracy item.

## What to run

One session, six processes on the graded face plus four on the control face, all stamped:

- `qwen35-4b`: three processes on the pull-request wheel `637ff91e…` and three on the candidate wheel `2c9dfd4e…`, same prompt text and prompt sha, same prompt token count printed per process, 10 repetitions, cold excluded, wall median plus spread, and the **first eight generated token ids plus their digest** per process.
- `phi4-mini`: one process on each of the same two wheels, same method, wall median plus the eight-token digest — this is the wheel-identity control.
- The reference yardstick at both ends of the session, printed in milliseconds, with its offset against the 12-23 noon pair (91.267 / 91.393 ms) computed by your runner and printed.
- Every process line prints: wheel `.so` md5, live repo head, the resolved release state, prompt sha and token count, the eight-token digest, `allocation_failures_delta`, deaths, and `active_card_elapsed_s` with START/DONE.
- One result file per run, a manifest, and the run copies of the driver and launcher banked with their digests.

## Reads, fixed before you launch

- **(a) The pull-request wheel also prints `692de18e…`** → the mismatch pre-dates the candidate change. The pin is the stale object, the change is exonerated, and the item moves to the operator's accuracy ruling as a pin question, not a regression. No further card.
- **(b) The pull-request wheel prints the pin digest `eed7f4d0…` and the candidate wheel prints `692de18e…`** → the 42-line change moved that face's answers. Then the change carries an output move on a shipped face, and under the accuracy rule it waits on the operator's ruling before #14's head moves. Report it as a FINDING, not as a win.
- **(c) The pull-request wheel prints a third digest** → the pin is stale AND the change moves answers; print all three and I split the item.
- **(d) The `phi4-mini` control face does not print `adc48af7…` on either wheel** → wheel identity is broken, the whole run is VOID, re-run once with the installed-file md5 printed from inside the process.
- A yardstick more than 1.5 ms from the noon pair invalidates the wall column (state it; keep the digests — those do not depend on the yardstick).

No percentage and no gate word in your terminal: I compute those. Bank everything to `candidate/r242-repeat-control` and print the branch and head you pushed.
