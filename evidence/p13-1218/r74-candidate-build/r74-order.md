# R74 order

Cloudy approved the CPU build and released the phi4-only GPU battery after the R73c terminal. Candidate branch: candidate/r73-compact-scratchpad at 854b80b2121855731afca040f9dfb30aec7ee4c7.

Gates: G0 build START/DONE, .so MD5, printed wheel version, one directory per attempt, manifest per bank, no self-entries. G1 bit-exact token stream and logits against the same-session board first; any move is DEAD_ARITHMETIC_REORDER with no wall. Degenerate or all-zero output is DEAD_BROKEN_KERNEL with no wall. G2 candidate arms print [wmma-layout] dynamic_smem=32768 and scratch_bytes; print VGPR when reported. G3 requires complete=true, valid=true, rc=0, per-rep hits/inserts/evictions/cache_peak, and a route decision line before any wall. G4 uses phi4-mini only, 10 reps x 2 fresh processes per wheel, a same-session paired board control, matched positions, both bars, and the 5.45 ms NEUTRAL band. The scores moved to temporary global scratch, so the wall is the arbiter and added per-tile traffic must be named. The patch allocates per launch, so over-cap faces are not graded on it.

Price: 1 build about 57 s plus 4 runs about 30 s of card, cap 4 attempts x 150 s. No PR, answer-key change, precision move, or vLLM touch.
