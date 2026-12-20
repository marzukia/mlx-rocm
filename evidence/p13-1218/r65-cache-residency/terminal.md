# R65 cache-residency terminal

Verdict: G1_FAIL. The first failure is G1, so G2, G3, G4, and G5 are NOT_RUN_AFTER_G1_FAILURE. Allocation failures were observed in all three candidate attempts; the death class is not closed. No PR and no answer-key change were made.

Attempt 1 used source 18cf330658f464154654bed71059cf62e8521f92 and .so md5 db8937bf52a64f4cbbf8a11e5caaa74a. Build START/DONE was 03:28:08/03:29:06 UTC. A probe-launch IndexError occurred before model load and is preserved in probe-launch-error. The candidate retry ran 03:30:13-03:30:17 UTC; rep 0 completed, rep 1 died allocating 117440512 B, and the output gate died allocating 2211840 B.

Attempt 2 used source 02af57ed52c96b7be49ebb8d1ffd4ccc32355799 and .so md5 82b9a5123b0f3ebd75b15c02a57c0a1c. Build START/DONE was 03:31:45/03:32:41 UTC. The run was 03:32:47-03:32:51 UTC. Its one completed steady rep had hits=175, inserts=44, evictions=44, wall=268.5793999116868 ms, resident_entries=175, resident_bytes=8371830784, and headroom=218103808 B. Rep 2 then died allocating 8830976 B. This is the primary G1 failure: hits are below 200, inserts and evictions are not approximately 1-2 and 0, and the 10-rep arm is incomplete.

Attempt 3 used source efbec9d324277cc707668d173afdff501f4b575b and .so md5 854328900ba869b308b25ebf8b541a50. Build START/DONE was 03:34:00/03:34:55 UTC. The traced run was 03:35:00-03:35:04 UTC. Its first rep inserted 219 entries totaling 13539213312 B: 64 entries of 8388608 B, 62 of 33554432 B, and 93 of 117440512 B. The smallest 175 entries total 8371830784 B, matching the observed resident set. The smallest possible 200 entries total 11307843584 B, exceeding the frozen effective cap 8589934592 B by 2717908992 B. Therefore the required 200 hits cannot fit at this cap without changing the gate, the cap, the precision, or the tensor representation.

Attempt 3's separate output gate produced eight tokens, stream sha 1f9c64a3064d39df, and logits sha256 99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64. It is not a G2 pass because the required same-session paired board control was not run after G1 failed. Per-rep stream digests that completed matched the banked mistral class 48af26beb80f0b14; no paired logits comparison is claimed.

The ordered cap was 4 attempts x 120 s. Three candidate attempts were used, plus one preserved probe-launch error. Each build and run was stamped; the board package md5 7f741814096164ab1883328c11882965 was preserved but not used after the G1 stop.

Prize arithmetic for the operator line: phi4-mini needs 25.83 ms, from 153.0566 ms to 127.2232 ms. The attention candidate is priced at 18.79 ms and is NECESSARY_BUT_NOT_SUFFICIENT. The remaining 23.2 ms must come from the other class, covering norms, rope, copies, swiglu, and adds across 1413 launches per rep, or from the staging path. R66 waits for Cloudy's R65 ruling.

The implementation is one general largest-entry residency policy with reserved headroom and route/residency instrumentation. It has no per-face or per-shape branch, no env-knob dependence, and no precision move. Raw artifacts are scrubbed copies; source artifacts remain on the lane box. Reproduction: run analyze_r65.py in this directory. Bank: evidence/p13-1218/r65-cache-residency.
