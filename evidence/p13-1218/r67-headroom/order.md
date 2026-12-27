# R67 cache-headroom order and gate correction

Sources: Cloudy fleet says at 2026-12-20T03:41Z and 03:46Z, Discord wake msgIds 1584053204121948272 and 1584054197039398965. R65 bank head 56136d2.

Cloudy accepted the R65 memory and attention reads and ordered R67 with a 1 GiB explicit residency headroom. The later correction voids the R65 sub-200 G1 condition as physically unachievable and supersedes it with the amended R67 gates below. Do not file G1_FAIL on a sub-200 hit count.

The pre-registered R67 prediction is a residency budget of 7516192768 B. The 219-entry census totals 13539213312 B: 64 entries of 8388608 B, 62 of 33554432 B, and 93 of 117440512 B. Largest-first residency keeps 167 entries totaling 7432306688 B, with 83886080 B spare inside that budget. The predicted steady state is hits=167, inserts=52, and evictions=52 per rep.

Amended G1 requires steady hits within 5 of 167, inserts and evictions within 5 of 52, resident_bytes no greater than 7516192768 B, cache_bytes_peak printed, and residency_headroom_target printed as 1073741824. Hits of 175 mean FLAG_ABSENT and no wall score. Hits below 0.9 times resident_entries mean WHOLE_SET_DRAIN.

G2 through G5 remain: byte-identical stream and logits against the banked mistral class 48af26beb80f0b14; 10 reps in 2 fresh processes with a same-session paired board control; the one-sided wall rule against 321.2916 ms, MET only when the steady median is faster by more than 3 SEM and the percentage is printed; zero allocation failures over 2 x 10 reps; and phi4-mini 10 reps paired inside 5.45 ms. Print cache_bytes_peak before and after, including the board value 8707375104 B, and packed model file bytes 4077395968 B.

Cloudy ordered the packed-read and tiled-dequantisation fix to be banked now without a card run. The packed tensor-data size remains 4077395968 B, a 64x64 tile reads 2048 packed bytes and produces 8192 bytes of F16, and the model has 14336 MLP tiles plus 32768 lm_head tiles. Residency need falls from 12.61 GiB to about zero. Phi4-mini remains on the attention lever because its 6.27 GiB set fits. R68 is the BM=32 attention build after R67. No PR, answer-key change, precision move, or candidate merge is allowed until Cloudy rules.
