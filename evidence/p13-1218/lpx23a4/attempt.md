# ROUND 23 attempt 4 original sequential pass record

The original sequential pass returned rc=0 with 10 reference reps and 10 application reps. Its raw per-rep values are preserved. Instrument review found two defects: the reference summary multiplied an already-millisecond field by 1000, and the shell VRAM read raced reference-server teardown. The shell VRAM line was therefore not accepted as the phase-start memory evidence; the Python pre-load line is retained separately.

The run used no configuration override and preserved the ROUND 22 cache state. The original bank is kept unchanged apart from path scrubbing and trailing-whitespace normalization. The instrument-corrected pass is in `lpx23a4b`; no design or configuration change was made between them. Original machine time was 08:17:48 to 08:18:01, 13 s.
