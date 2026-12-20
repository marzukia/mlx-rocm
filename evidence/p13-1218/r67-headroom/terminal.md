# R67 cache-headroom terminal

Verdict: R67_G4_FAIL_PACKED_READ_MANDATORY. Cloudy's correction voids the R65 sub-200 G1 condition; the current R65 label is G1_VOID_SUPERSEDED. The corrected R67 run does not grade mistral G1 or G3 because both candidate processes die before a steady rep. G4 fails. Phi4 G5 passes.

The corrected candidate source is 48ce3df12baf6f7297cba79c423dabc381544b49 with .so md5 02c34441603f26f3571a1cbf6cb34b91. Build START was 03:45:25 UTC. The SSH turn was interrupted before later shell log calls; build-recovery.log preserves the artifact timestamps, install completion, smoke result, and read-back MD5. The candidate package and board package MD5 checks passed before the paired run. The paired session ran 03:48:09-03:48:51 UTC with TMPDIR on the root filesystem.

Amended G1 is NOT_GRADED_INCOMPLETE. Both candidate cold reps reproduce the predicted route: inserts=219, evictions=52, resident_entries=167, resident_bytes=7432306688 B, cache_bytes_peak=8606711808 B, and residency_headroom_target=1073741824. Resident bytes are below the 7516192768 B target. FLAG_ABSENT is false. WHOLE_SET_DRAIN is not evaluable because there is no steady rep. No sub-200 R65 G1 failure is filed.

G2 is NOT_GRADED_ALLOCATION_FAILURE. Completed per-rep stream digests match 48af26beb80f0b14, but the candidate output gate dies allocating 30916608 B and the board output gate dies allocating 117440512 B. No paired logits checksum is claimed.

G3 is NOT_GRADED_INCOMPLETE. Candidate and board each have steady n=0, so the required full 9-rep steady median from two fresh processes does not exist. The frozen line remains 321.2916 ms; no median, SEM, or percentage is invented.

G4 is FAIL. Candidate process 1 dies at rep 1 allocating 117440512 B. Candidate process 2 dies at rep 1 allocating 8830976 B. Both board processes die at rep 1 allocating 117440512 B. Zero allocation failures across the required arms is not met.

G5 is PASS. All four phi4 arms complete with valid steady n=9 and stream digest 3cb65cad26f0a517. Candidate and board position means are computed across matched rep positions. The maximum absolute paired delta is 1.7251695971935987 ms, inside the 5.45 ms band. The paired median delta is 0.471157138235867 ms and paired SEM is 0.4719112251680606 ms. Candidate median position mean is 152.00912347063422 ms and board median is 152.06657361704856 ms; both are inside the frozen 155.2205 ms plus or minus 5.45 ms band. Candidate post speed is 6433.82434995051 tok/s, 66.95553537740797% of the 9609.1 tok/s anchor. The same-session pre-control is 6431.393676712355 tok/s, 66.93023984256959% of anchor.

The packed-read and tiled-dequantisation design is banked in packed-read-design.md and packed-read-analysis.json. It names the full-width allocation and cache store, keeps packed tensor data at 4077395968 B, prices 2048 B packed input and 8192 B F16 output per 64x64 tile, and predicts zero resident full-width cache bytes and entries. The discriminating build prediction is PACKED_READ_CLASS_DELETE. R68 remains queued behind this terminal; its CPU zero-card item is complete and no GPU is double-booked.

No PR, answer-key change, precision move, or candidate merge is claimed. Reproduction: run analyze_r67.py and price_packed_read.py in this directory. Bank: evidence/p13-1218/r67-headroom.
