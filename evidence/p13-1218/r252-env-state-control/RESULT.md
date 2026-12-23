# R252 environment-state control result

Execution: COMPLETE. Final decision: UNRESOLVED. Publication: MILLISECONDS_ONLY. The single attempt ran E1, E2, E3 and E1b in 42.06648940988816 s.

## Instrument-state reads

- E1 control redirect OFF: 140.9150550607592 ms; SE 1.896698116606004 ms. E2 control redirect ON: 144.03448114171624 ms; SE 1.6386868476766212 ms. Absolute difference 3.119426080957055 ms; relative difference 0.022136925537246773.
- Read (a): true, outcome MITIGATION_MOVED_WALL_E3_GRADED. Read (b): false, outcome ENVIRONMENT_DIFFERS. Read (c): false, outcome SCATTER_WITHIN_PUBLISHED_RANGE.
- E1b repeat: 143.96531996317208 ms; SE 1.679120976870245 ms. E1 versus E1b difference 3.0502649024128914 ms; published scatter 18.4870189987123 ms.
- Controls in band: false; publishing band 131.9404-138.8661 ms. Grade eligible: false.
- E3 candidate redirect OFF: 128.72486701235175 ms; SE 1.291401217959815 ms; line 127.2232 ms; margin -1.5016670123517457 ms; three SE 3.8742036538794453 ms; raw decision UNRESOLVED; final decision UNRESOLVED.
- E3 minus E1 paired difference: -12.190188048407435 ms; protocol E3_MINUS_E1_REDIRECT_OFF_MATCHED_9_REPS.
- Evaluator correction: original publication GRADEABLE changed to MILLISECONDS_ONLY because controls are outside the publishing band. The original and corrected evaluations are both preserved.

## Phase evidence

- E1: status=COMPLETE rc=0 start=2026-12-23T11:45:45Z done=2026-12-23T11:45:53Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=140.9150550607592 within_arm_range_ms=18.4870189987123 spread_ms=18.4870189987123 mad_ms=2.5747339241206646 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].
- E2: status=COMPLETE rc=0 start=2026-12-23T11:45:55Z done=2026-12-23T11:46:03Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=144.03448114171624 within_arm_range_ms=12.786074774339795 spread_ms=12.786074774339795 mad_ms=1.8719928339123726 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].
- E3: status=COMPLETE rc=0 start=2026-12-23T11:46:06Z done=2026-12-23T11:46:14Z wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d median_ms=128.72486701235175 within_arm_range_ms=12.370439246296883 spread_ms=12.370439246296883 mad_ms=1.382376765832305 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].
- E1b: status=COMPLETE rc=0 start=2026-12-23T11:46:17Z done=2026-12-23T11:46:24Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=143.96531996317208 within_arm_range_ms=13.78738135099411 spread_ms=13.78738135099411 mad_ms=2.553093247115612 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].

## Provenance and lock

- Lock: /var/tmp/gpu.lock.1; append succeeded for every phase. Per-phase resolved environment diffs, occupants and settled-memory samples are preserved in attempt1/driver-output.log and attempt1/session.log.
- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674. Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d. Window A driver md5: 827fc065c4d507d7549af16a45b98846. Original runner md5: a000331642195c939c6a850417ff4fb9.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. R250, R250A and R251 remain separate session states.
