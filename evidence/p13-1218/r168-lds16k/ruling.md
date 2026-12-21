# R168 Cloudy ruling

STATUS: ACCEPTED; PRODUCT=302af976edfd968fb74879b793f2ef7651f8d93a; WHEEL_MD5=d673edeaeae294fa9144e516dd30063d.

Cloudy accepted the R168 result. Round 1 control 151.0537 ms versus candidate 144.7365 ms saved 6.3172 ms; round 2 with rotated order control 151.9104 ms versus candidate 145.3044 ms saved 6.6060 ms. Both rounds were positive, with n=9 steady reps and cold excluded. Every steady rep had hits=125, inserts=0, and evictions=0. Stream 3cb65cad and logits db90f032 were identical in all six arms, and gate 1 measured dynamic_smem=16,384 and blocks_per_CU=4 from the occupancy query.

GRADED: candidate mean 145.0205 ms = 6,744.3 tok/s = 70.19% of the frozen 9609.1 anchor, failing the 80% line at 127.2225 ms by 17.80 ms. Control mean 151.4821 ms = 67.19%.

PRE-REGISTERED READ (b) FIRED: 5-10 ms is a single-digit gain, a branch item under C11, with no PR and the attention axis closed for this shape.

BYTE-LADDER DATUM: 32,768 -> 24,576 -> 16,384 B gave 0 -> 5.43 -> 6.46 ms, and only the last step changed blocks_per_CU from 2 to 4. The win tracks Q-chunk staging, not occupancy; four workgroups per core bought about 1 ms. Cloudy's occupancy framing is dead on measurement.

FOLLOW-UP: the seven-face candidate battery and the matrix row-block reuse card were ordered. The R168 evidence bank is preserved under evidence/p13-1218/r168-lds16k/.
