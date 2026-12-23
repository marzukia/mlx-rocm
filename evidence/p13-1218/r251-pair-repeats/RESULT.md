# R251 paired repeats result

Execution: COMPLETE. Final decision: UNRESOLVED. Publication: MILLISECONDS_ONLY. The single attempt ran P1, G1, H1, G2, H2, G3, H3 and P4 in 59.943825263064355 s.

## Decision audit

- Candidate central estimate: 128.90901393257082 ms; standard error: 0.31804755800480633 ms; line: 127.2232 ms; margin: -1.6858139325708095 ms; three SE: 0.954142674014419 ms.
- Raw three-SE decision: FAIL. Final decision: UNRESOLVED. Within-arm range: 24.782846914604306 ms; scatter unresolved: true.
- Controls: [140.41737816296518, 141.2470880895853, 143.8983459956944] ms; central estimate 141.85427074941495 ms; SE 1.0497281155807685 ms. Publishing band: 131.9404-138.8661 ms; controls in band: false.
- Bracket stable: true; yardstick delta fraction: 0.001380564716710364. Board settled: false.
- Derived matched-order paired difference: 12.945256816844145 ms; SE 0.7350631943066662 ms; differences [11.884049279615283, 12.594763189554214, 14.356957981362939] ms. This is not the absolute-line grade.
- Cost of halving the error: four times the processes, about 24 phases and roughly 2 minutes of card.

## Phase evidence

- P1: status=COMPLETE rc=NOT_CAPTURED start=2026-12-23T11:34:03Z done=2026-12-23T11:34:07Z wheel_or_server_md5=3c1f5c632b780f3ec521526ed8a96f6b median_ms=91.267 within_arm_range_ms=0.5549999999999926 spread_ms=0.5549999999999926 mad_ms=0.04800000000000182 steady_n=11 outlier_count=0 algorithm_ids=[].
- G1: status=COMPLETE rc=0 start=2026-12-23T11:34:07Z done=2026-12-23T11:34:15Z wheel_or_server_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=140.41737816296518 within_arm_range_ms=24.782846914604306 spread_ms=24.782846914604306 mad_ms=0.7786629721522331 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].
- H1: status=COMPLETE rc=0 start=2026-12-23T11:34:16Z done=2026-12-23T11:34:23Z wheel_or_server_md5=2c9dfd4e5611b5defd39e3d745d4c95d median_ms=128.5333288833499 within_arm_range_ms=19.224132876843214 spread_ms=19.224132876843214 mad_ms=1.5142371412366629 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].
- G2: status=COMPLETE rc=0 start=2026-12-23T11:34:23Z done=2026-12-23T11:34:31Z wheel_or_server_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=141.2470880895853 within_arm_range_ms=12.979662045836449 spread_ms=12.979662045836449 mad_ms=3.2324898056685925 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].
- H2: status=COMPLETE rc=0 start=2026-12-23T11:34:31Z done=2026-12-23T11:34:39Z wheel_or_server_md5=2c9dfd4e5611b5defd39e3d745d4c95d median_ms=128.6523249000311 within_arm_range_ms=11.690020095556974 spread_ms=11.690020095556974 mad_ms=3.4318279940634966 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].
- G3: status=COMPLETE rc=0 start=2026-12-23T11:34:39Z done=2026-12-23T11:34:47Z wheel_or_server_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=143.8983459956944 within_arm_range_ms=20.603615092113614 spread_ms=20.603615092113614 mad_ms=0.9848449844866991 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].
- H3: status=COMPLETE rc=0 start=2026-12-23T11:34:47Z done=2026-12-23T11:34:55Z wheel_or_server_md5=2c9dfd4e5611b5defd39e3d745d4c95d median_ms=129.54138801433146 within_arm_range_ms=12.686456087976694 spread_ms=12.686456087976694 mad_ms=1.4670970849692822 steady_n=9 outlier_count=0 algorithm_ids=["54c20100000000000000000000000000"].
- P4: status=COMPLETE rc=NOT_CAPTURED start=2026-12-23T11:34:55Z done=2026-12-23T11:35:00Z wheel_or_server_md5=3c1f5c632b780f3ec521526ed8a96f6b median_ms=91.393 within_arm_range_ms=0.5300000000000011 spread_ms=0.5300000000000011 mad_ms=0.08100000000000307 steady_n=11 outlier_count=0 algorithm_ids=[].

## Provenance and lock

- Lock: /var/tmp/gpu.lock.1; append succeeded. Cache and temp writers resolved under /var/tmp; opening and settled-memory witnesses are preserved in attempt1/driver-output.log and attempt1/session.log.
- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674. Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d. Window A driver md5: 827fc065c4d507d7549af16a45b98846. Original runner md5: a000331642195c939c6a850417ff4fb9.
- Reference server md5: 3c1f5c632b780f3ec521526ed8a96f6b. GGUF md5: 638ab78d9a60d636c768b0f0dbf9dcf7.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. R250 and R250A remain separate session states.
