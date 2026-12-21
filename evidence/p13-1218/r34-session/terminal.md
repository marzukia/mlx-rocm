# R34 corrected-session admission finding

STATUS: BUILD_PASS; ADMISSION_FAIL_NUMERICS_MOVE; PROBE_NOT_RUN; ZERO_WORK_NOT_RUN; NO_PHASE_SHARES_BANKED.

BUILD: START=2026-12-21T13:04:47Z; DONE=2026-12-21T13:05:14Z; elapsed=27 s; rc=0. The rebuilt wheel MD5 is 50a0925663a0b98c6d6d47e49afdf8c6, identical to the previously admitted wheel.

ADMISSION: START=2026-12-21T13:05:14Z; DONE=2026-12-21T13:05:19Z; elapsed=5 s; rc=2. The profiled flag-off model-prompt control produced logits 4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7 instead of required db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. Streams 3cb65cad26f0a517 and adc48af7fc0a03dc passed. In-model WMMA launch counts were [31, 31, 31], but steady median wall=193.125154474 ms versus graded 145.0205 ms, outside the 5.454 ms tolerance. Status=NON_GRADED_ROUTE; the probe was not run.

CONTEXT: the earlier unprofiled control on the same wheel MD5 passed the pin and wall gate at evidence/p13-1218/r34-zero-base/results/admission.json. This record does not claim that the profiler caused the numerics move; no paired profiler A/B was ordered or run.

STOP: Cloudy's G1 stop rule fired before the zero-work trial and before the 3-rep probe. No probe result, probe trace, phase share, or second card is claimed. Ordered build+admission elapsed=32 s.
