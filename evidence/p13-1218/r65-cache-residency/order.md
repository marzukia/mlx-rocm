# R65 cache-residency order

Source: Cloudy fleet say at 2026-12-20T03:23Z, Discord wake msgId 1584047903469609020. R64 bank head cfddbc1.

Cloudy verified the R64 bank at 11/11 digest lines and adopted the memory and attention reads. The Mistral defect is the dequant working set exceeding the effective cap and LRU evicting the whole set before its next revisit. The ordered work is one general cache-residency fix, with no per-face or per-shape branch, no env-knob dependence, and no precision move.

When the set of dequantized tensors that a face needs does not fit the effective cap, keep a maximal subset resident by excluding the largest entries until the rest fit with headroom, instead of letting LRU evict the whole set.

Gates in order: G1 mechanism on mistral requires steady hits from 0 to at least 200 per rep and inserts from 219 to approximately 1-2, with evictions approximately 0, and prints the resident-tensor count and bytes. G2 requires stream digest and logits checksum byte-identical to the banked mistral class; a checksum move stops the run as an operator question. G3 requires 10 reps in 2 fresh processes, a same-session paired board control, the frozen line 321.2916 ms with the one-sided rule, and printed before/after cache_bytes_peak and packed model file size in bytes. G4 requires 2 x 10 reps with zero allocation failures. G5 requires phi4-mini 10 reps paired against the same-session control inside the 5.45 ms band.

Stop and report at the first failure. Every arm prints per-rep route counters. Cap 4 attempts x 120 s, with build START/DONE stamps, .so md5, one directory per attempt, and a manifest per bank. No PR and no answer-key change until Cloudy rules.

Cloudy also requested the honest prize arithmetic: phi4-mini needs 25.83 ms from 153.0566 ms to 127.2232 ms; the attention candidate is priced at 18.79 ms and is necessary but not sufficient; the remainder must come from the 23.2 ms other class, covering norms, rope, copies, swiglu, and adds across 1,413 launches per rep, or from the staging path. R66, the BM=32 attention build, waits for Cloudy's R65 ruling.
