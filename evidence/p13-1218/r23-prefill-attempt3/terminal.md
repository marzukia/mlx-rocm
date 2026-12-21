# R23 prefill dispatch ruler terminal — attempt 3

STATUS: VOID_SAME_WORK_COUNT_AND_INSTRUMENT_COST_TOO_HIGH; FLOOR_NOT_PRODUCED; NO_MEMBER_VERDICT; NO_ANCHOR_PERCENTAGE.

PROVENANCE: source head 4b7792718429bc4ef74401b2fe5d59f95b37df39; instrumented wheel MD5 f5acd7b076798706937a038f888a0219; driver elapsed 35 s against the 240 s cap. Build and run phase START/DONE stamps are present. Route presence PASS with 281 `wmma-layout` records in the arm log. Output gate PASS: stream `adc48af7fc0a03dc`, logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`, tokens exact.

CONTROL GATE: the same-session uninstrumented control median is 137.84636300988495 ms, outside the pre-registered flag-off band 145.88399301283062–147.79853983782232 ms. The session is therefore `INSTRUMENT_COST_TOO_HIGH` and cannot produce a floor.

INSTRUMENT COST: the instrumented wall median is 141.29326911643147 ms. The delta is 3.446906106546521 ms. The raw intervals are reported below, but no wall remainder is used as a floor.

SAME-WORK GATE: each instrumented rep recorded eval_count=3045 and launch_count=95, with all stamps recorded. The launch population does not reproduce the banked 1887–1894 range; this is also `VOID_SAME_WORK_COUNT`. The raw result status remains `INSTRUMENT_COST_TOO_HIGH`; both failures are retained rather than hidden by precedence.

EVAL POPULATION: count=3045 per pass; same-pass eval-only excess=2950. Raw inter-dispatch median/p95/max = 1.042/12.043/85340.068 us. Instrument self-cost=1.1319888691449989 us/call. Deducted floor=-0.08998886914499882 us/call and is `PROVISIONAL` because self-cost exceeds half the raw interval. Price=N/A because the session floor was not produced.

LAUNCH POPULATION: count=95 per pass; excess versus the banked reference 1155 is -1060. Raw inter-dispatch median/p95/max = 52.54/3193.517/88494.391 us. Instrument self-cost=36.28322217417391 us/call. Deducted floor=16.25677782582609 us/call and is `PROVISIONAL` because self-cost exceeds half the raw interval. Price=N/A because the session floor was not produced.

MEMBER ANALYSIS: both prices and the smaller price are N/A. Cloudy retains the member decision. R22 remains queued.

ATTEMPT HISTORY: attempt 1 stopped on a `/tmp` disk-quota error before GPU time; attempt 2 was stopped during a cold full build. Attempt 3 reused the existing build tree and completed. Raw originals remain on the host; tracked copies have content-only identifier scrubbing.
