# R23 prefill dispatch ruler terminal — attempt 3

STATUS: VOID_ACCEPTED; VOID_SAME_WORK_COUNT_AND_INSTRUMENT_COST_TOO_HIGH; FLOOR_NOT_PRODUCED; NEGATIVE_FLOOR_ABORT; MACHINE_TIME_193_S; NO_MEMBER_VERDICT; NO_ANCHOR_PERCENTAGE.

PROVENANCE: source head 4b7792718429bc4ef74401b2fe5d59f95b37df39; instrumented wheel MD5 f5acd7b076798706937a038f888a0219; driver elapsed 35 s against the 240 s cap. Build and run phase START/DONE stamps are present. Route presence PASS with 281 `wmma-layout` records in the arm log. Output gate PASS: stream `adc48af7fc0a03dc`, logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`, tokens exact.

CONTROL GATE: the same-session uninstrumented control median is 137.84636300988495 ms, outside the pre-registered flag-off band 145.88399301283062–147.79853983782232 ms. The session is therefore `INSTRUMENT_COST_TOO_HIGH` and cannot produce a floor.

INSTRUMENT COST: the instrumented wall median is 141.29326911643147 ms. The delta is 3.446906106546521 ms. The raw intervals are reported below, but no wall remainder is used as a floor.

SAME-WORK GATE: each instrumented rep recorded eval_count=3045 and launch_count=95, with all stamps recorded. The launch population does not reproduce the banked 1887–1894 range; this is also `VOID_SAME_WORK_COUNT`. Cloudy's ruling identifies the gate defect: 1888 is a trace-row kernel-launch population, while this instrument stamped eval entries. A valid future gate must name and compare like populations. The raw result status remains `INSTRUMENT_COST_TOO_HIGH`; both failures are retained rather than hidden by precedence.

EVAL POPULATION: count=3045 per pass; same-pass eval-only excess=2950. Raw inter-dispatch median/p95/max = 1.042/12.043/85340.068 us. Instrument self-cost=1.1319888691449989 us/call. The deducted result is negative, so `ABORT_NEGATIVE_FLOOR`; no negative floor number is published as a floor and `PROVISIONAL` is not used for it. Price=N/A because the session floor was not produced.

LAUNCH POPULATION: count=95 per pass; excess versus the banked reference 1155 is -1060. Raw inter-dispatch median/p95/max = 52.54/3193.517/88494.391 us. Instrument self-cost=36.28322217417391 us/call. The deducted result is `PROVISIONAL` because self-cost exceeds half the raw interval, but it is not a measured floor and no price is produced.

MEMBER ANALYSIS: both prices and the smaller price are N/A. Cloudy retains the member decision. R22's 9.30000124 ms ceiling is struck; R24 is the priority no-card launch-path read and R25 is queued behind it.

ATTEMPT HISTORY: attempt 1 stopped on a `/tmp` disk-quota error before GPU time (1 s). Attempt 2 was stopped during a cold full build (157 s); its `PHASE-ABORT rc=0` is `ATTEMPT2_PHASE_ABORT_RC_ZERO_NOT_A_STATUS`, not a success status. Attempt 3 reused the existing build tree and completed (35 s). Total machine time is 193 s. Raw originals remain on the host; tracked copies have content-only identifier scrubbing.
