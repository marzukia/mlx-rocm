# R183 attempts

wall-a: COMPLETE=false; one HBM allocation error; unprofiled checksum db90f0326f0b0c matched; rc=2; retained as a failed wall leg.
wall-b: COMPLETE=true; unprofiled checksum db90f0326f0b0c matched; rc=0; valid unprofiled wall arm.
profiled: COMPLETE=true but ZERO_ROWS and REGIME_MIX; actual db90f0326f0b0c versus required profiled 4ffaaad456bacc; rc=0; retained as a failed instrument leg.
profiled-retry: COMPLETE=true but ZERO_ROWS and REGIME_MIX; actual db90f0326f0b0c versus required profiled 4ffaaad456bacc; rc=0; retained as a failed instrument leg.
profiled-supported: COMPLETE=true; supported <GUEST_MODELS> rocprofv3 path; 14,214 kernel rows; checksum 4ffaaad456bacc matched; rc=0; valid profiled follow-on.
RUNS_REQUESTED=3 RUNS_ATTEMPTED=5 RUNS_PROCESS_COMPLETED=4 RUNS_COMPLETED=2. COMPLETED counts valid complete runs with matching regime gates: wall-b and profiled-supported.
