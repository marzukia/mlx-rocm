# R269 ROUND 2 brief — graded-window release pair with per-repetition memory proof

Ordered by Cloudy RULING-4404. Attempt 1 remains preserved under `evidence/p13-1218/r269-paired-on-off/`; ROUND 2 uses a separate output bank. This brief must be committed before the START stamp, and the terminal prints its MD5 and the executed head.

## Design

Use six fresh processes on the shipping wheel `2c9dfd4e5611b5defd39e3d745d4c95d`: `p1 ON`, `p2 OFF`, `p3 OFF`, `p4 ON`, `p5 ON`, `p6 OFF`. Each process performs ten one-token `identity_run` repetitions, excludes cold repetition zero, and then performs one eight-token output check. The pair order rotates across the three rounds. The per-process bound is 60 seconds; the session hard stop is 300 seconds and there is one attempt. Take `/var/tmp/gpu.lock.1` before the first process and leave the operator’s foreign config probe running.

The instrument is `scripts/r269_probe.py`, `scripts/r269_run.sh`, and `scripts/r269_finalize.py` at the committed run head. The graded region remains `harness/run.py:identity_run`; the release branch is read from the installed `mlx_lm/generate.py` at run time. The runner checks the host/device probe and tracked instrument digests. A death stops that arm at its first failed repetition, but the runner continues to the next process so an OFF-arm result at the same repetition can exist.

## Per-repetition proof and identity gate

Every repetition records wall milliseconds, free card memory before and after the call, allocation-failure count before and after, the per-repetition failure delta, active cache peak, and reclaimed bytes. Memory probes run outside the graded timer. Every process also prints the library path and MD5, imported generator and cache paths and MD5s, release value at call time, graded-region file and line, knob file and line, prompt token count, and output digest. The session starts with host, device, and device-checksum lines and prints holder snapshots before the first process and after the last process.

The terminal quotes the identity-gate function source at `scripts/r269_finalize.py` with its line number. The gate passes only when every process is complete and all gen8 stream SHA-256 values match a non-empty stream; the empty-input digest is rejected.

## Pre-registered reads

First, if ON and OFF each complete all ten repetitions in at least two of three processes and the controls are in band, Cloudy computes the gate figure and the memory finding stands as measured. Second, if ON dies at or near repetition 9 in two attempts with the holder present, using zero-based `rep >= 8` as the near band, the memory-clear state is fragile at the tenth repetition on this face; that is a capability finding for ship-or-hold, and the remaining options are the operator’s 209 MB back to the pool or a repetition-count change approved by the operator. Third, if ON and OFF die alike, the result is instrument or environment and the holder and box state are escalated rather than re-running blind.

## Record and terminal

Write one JSON result per process and preserve the session log, per-process logs, terminal, analysis, manifest, MD5 sums, file count, and path/persona/wrap scans under `evidence/p13-1218/r269-round2/`. The terminal is milliseconds-first and carries counts, no percentage, and no build-comparison sentence. Holder movement, a missing snapshot, a failed control, or an identity failure produces an instrument finding and stops the grade.
