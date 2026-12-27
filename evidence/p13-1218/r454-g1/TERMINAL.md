# R454 G1 route discriminator

BRANCH READ: EXECUTED. This is not a brief-defined pass state.

Attempt 1 was invalid because R446_DECODE=0 made the probe subtract two full 32-token generations. It returned rc=0 after 21 s and was not used as a G1 measurement. Attempt 2 used R446_DECODE=1, a 32-token window, six reps, one cold exclusion and five steady reps per arm, and completed in 17 s.

The shortened 32-token experiment is not the 512-token board experiment. One process ran per arm, so a between-process SE is not available; the reported three-SE uses the five steady reps within the untreated process and the sample-SD denominator n-1=4.

- control: surviving reps 5; lane median 98.221299 tok/s at 10.181091 ms/token; matched-generation median 101.389728 tok/s at 9.862932 ms/token; stream ['9ac7d64618a9b152']; output stream adc48af7fc0a03dc.
- optout: surviving reps 5; lane median 81.649885 tok/s at 12.247415 ms/token; matched-generation median 84.283752 tok/s at 11.864683 ms/token; stream ['9ac7d64618a9b152']; output stream adc48af7fc0a03dc.

Treated minus control, lane basis: -16.571414 tok/s and 2.066323 ms/token. Untreated three-SE: 1.446392 tok/s and 0.150510 ms/token.
Treated minus control, matched-generation basis: -17.105975 tok/s and 2.001751 ms/token. Untreated three-SE: 1.493050 tok/s and 0.145807 ms/token.

The rate discriminator selects EXECUTED under the pre-registered slowdown branch. G5 remains waiting for the gatekeeper to read this bank.
