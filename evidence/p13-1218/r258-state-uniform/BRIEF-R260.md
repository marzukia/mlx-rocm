# R260 - settling arm

ORDER: RULING-4380, 2026-12-23, after R259. Two processes, shipping state, no knob, wheel 2c9dfd4e5611b5defd39e3d745d4c95d. Each process has one prefill repetition followed by 40 steady repetitions. Start order is explicitly rotated as R260-B then R260-A. One attempt, approximately 80 seconds of measuring, a 300-second active-card hard stop. No PR movement, decode, anchor change, or vLLM touch.

Record per-repetition walls, hits, inserts, evictions, resident_entries, resident_bytes, cap, effective_cap, peak_after_bytes, and the whole-process dump beside the steady deltas. Print the cold closure as its own labelled line. Identity not MATCH voids only that arm and the round continues.

Convergence test: compute the OLS slope and standard error over the last 15 non-cold repetitions, and the absolute difference between the last-15 and last-5 medians. SETTLED requires absolute slope times 15 at most 1.5 ms and that median difference at most 1.5 ms.

Reads: (a) both arms SETTLED and their last-15 medians within 1.5 ms means STATE_UNIFORM_LEVEL; the level and distance from 127.223153053 ms go to the operator as the protocol answer without adoption. (b) an arm not settled by repetition 40 with end slope at least 0.1 ms per repetition means REPETITION_COUNT_CANNOT_DEFINE_GRADED_ARM and a settling rule is required. (c) a last-15 median above approximately 200 ms means MEMORY_GROWTH_TRANSIENT; name the transient from the counters and price it. Milliseconds are primary. REFERENCE_LICENCE_WITHHELD is stated. 79.690850 per cent appears only as FROZEN_ANCHOR_CONTEXT. Print file-vs-manifest reconciliation.
