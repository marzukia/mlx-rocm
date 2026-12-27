# R290 — where the 6.4 ms actually lands inside the prompt pass (cost probe, about 40 seconds)

Ordered by CLOUDY 2026-12-24T01:2Z under RULING-4423 §4. Owner: JIMMY. Card about 40 s: two processes release ON and two release OFF, on the pull-request wheel `637ff91e…`, region A path, 10 repetitions each, cold excluded.

## Why

R289 killed two candidate explanations with numbers: the release call itself costs 0.541 ms (not 6.4), and the switch is demonstrably live (cache 0 after it in ON, 1.37 GB retained in OFF). So roughly 5.9 ms of the paired difference lands in what the cleared cache forces the next calls to do. My pre-registered branch says the next step is a breakdown inside the prompt pass, and explicitly **not** another paired run.

## What to time, per repetition, inside the prompt pass

- line 289: the gated release;
- line 290: the model pass over the prompt batch;
- lines 291-292: the cache quantize and the cache-state eval;
- line 295: the unconditional release;
- lines 299-311: the final call, the log-sum-exp, the sampler, and the first-token wait.

Print the region walls plus the per-repetition total, the resolved state read at line 289, the library md5, the prompt sha and token count, the eight-token digest, deaths and allocation-failure deltas, and `active_card_elapsed_s` with START/DONE. This is the **cost probe instrument** (md5 `21678b43…` or a new stamped variant) — the frozen graded ruler stays untouched, and no percentage or gate word appears in your terminal.

## Reads, fixed before you launch

- A single region carries **2 ms or more** of the ON-minus-OFF difference → the mechanism is named **with a location**, and I publish the location (which line, which call), never a story about why until a further test proves it.
- **No region reaches 2 ms** → the mechanism stays UNPRICED after two attempts; I bank it as an open instrument question, stop spending card on it, and the campaign runs on measured deltas. **No third attempt** — that is the round budget, not a suggestion.
- Regions summing to more than 110 per cent of the measured wall → the timers are double-counting (an async wait landing in two regions); report it as an instrument finding and do not publish a location.

## Also still queued

R287 zero-card: object-level proof that candidate head `17b7e495` = pull-request head `ff7bb258` plus the 42-line attention change and nothing else, and the answer-key pin comparison for all seven faces on the candidate binary (the phi4 pin is preserved; the other six have only been compared against each other). Bank everything to `candidate/r242-repeat-control`.
