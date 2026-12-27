# R253 drift-structure result

Execution: COMPLETE. Round: POSITION_DEPENDENT. Grade publishes: false. One attempt ran 10 control-wheel processes.

## Session

- START=2026-12-23T12:13:16Z DONE=2026-12-23T12:36:06Z wall_elapsed_s=1370.598685999168 active_card_elapsed_s=110.59671386424452 launcher_sleep_s=1260.0019721349236.
- Executed phases: L1A, L1B, L2-1, L2-2, L2-3, L2-4, L2-5, L2-6, L2-7, L2-8. Hard stop: 300 s of active card time; launcher sleeps were excluded.
- All 10 phases completed with rc=0, identity MATCH, closure gate PASS, and one result JSON plus one log per process.

## Pre-registered reads

- Read (a): True, outcome POSITION_DEPENDENT. L1A slope_ms_per_rep=0.3057672013613931 slope_se=0.08243492446893551 t=3.709194899264054 first_half_median_ms=140.2563110459596 second_half_median_ms=143.22941901627928 half_median_difference_ms=2.9731079703196883.
- L1B: slope_ms_per_rep=0.15342032556195762 slope_se=0.08588807858689605 t=1.786281962364972 first_half_median_ms=143.95077410154045 second_half_median_ms=144.57034249790013 half_median_difference_ms=0.6195683963596821 position_driver=False.
- Read (b): False, outcome NOT_MET. Leg-2 median span=6.312025710940361 ms; both leg-1 arms flat condition is false because L1A fired read (a).
- Read (c): False, outcome NOT_RECOVERED. Leg-2 medians in band=False; publishing band=131.9404-138.8661 ms.
- Read (d): False, outcome NO_INVALID_ARMS.

## Phase evidence

- L1A: status=COMPLETE rc=0 start=2026-12-23T12:13:18Z done=2026-12-23T12:13:29Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=142.92211807332933 within_arm_spread_ms=16.750671667978168 steady_n=27 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].
- L1B: status=COMPLETE rc=0 start=2026-12-23T12:13:31Z done=2026-12-23T12:13:42Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=144.1750491503626 within_arm_spread_ms=14.281366020441055 steady_n=27 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].
- L2-1: status=COMPLETE rc=0 start=2026-12-23T12:13:44Z done=2026-12-23T12:13:52Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=139.4215098116547 within_arm_spread_ms=12.216717004776001 steady_n=9 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].
- L2-2: status=COMPLETE rc=0 start=2026-12-23T12:16:55Z done=2026-12-23T12:17:03Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=140.07127098739147 within_arm_spread_ms=11.63517590612173 steady_n=9 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].
- L2-3: status=COMPLETE rc=0 start=2026-12-23T12:20:06Z done=2026-12-23T12:20:13Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=140.38779097609222 within_arm_spread_ms=13.50676384754479 steady_n=9 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].
- L2-4: status=COMPLETE rc=0 start=2026-12-23T12:23:16Z done=2026-12-23T12:23:24Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=138.05888406932354 within_arm_spread_ms=13.95426969975233 steady_n=9 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].
- L2-5: status=COMPLETE rc=0 start=2026-12-23T12:26:27Z done=2026-12-23T12:26:34Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=140.16586099751294 within_arm_spread_ms=10.954231955111027 steady_n=9 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].
- L2-6: status=COMPLETE rc=0 start=2026-12-23T12:29:37Z done=2026-12-23T12:29:45Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=144.3709097802639 within_arm_spread_ms=14.532794244587421 steady_n=9 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].
- L2-7: status=COMPLETE rc=0 start=2026-12-23T12:32:48Z done=2026-12-23T12:32:56Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=139.65251995250583 within_arm_spread_ms=12.90897186845541 steady_n=9 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].
- L2-8: status=COMPLETE rc=0 start=2026-12-23T12:35:58Z done=2026-12-23T12:36:06Z wheel_md5=637ff91e27b1ed966bec41335bd6e674 median_ms=139.97458899393678 within_arm_spread_ms=13.021584833040833 steady_n=9 identity=MATCH closure_gate_pass=True algorithm_ids=["54c20100000000000000000000000000"].

## Launch-ordered leg-2 series

- launch_index=1 phase=L2-1 launch_iso=2026-12-23T12:13:42Z median_ms=139.4215098116547.
- launch_index=2 phase=L2-2 launch_iso=2026-12-23T12:16:52Z median_ms=140.07127098739147.
- launch_index=3 phase=L2-3 launch_iso=2026-12-23T12:20:03Z median_ms=140.38779097609222.
- launch_index=4 phase=L2-4 launch_iso=2026-12-23T12:23:14Z median_ms=138.05888406932354.
- launch_index=5 phase=L2-5 launch_iso=2026-12-23T12:26:24Z median_ms=140.16586099751294.
- launch_index=6 phase=L2-6 launch_iso=2026-12-23T12:29:35Z median_ms=144.3709097802639.
- launch_index=7 phase=L2-7 launch_iso=2026-12-23T12:32:45Z median_ms=139.65251995250583.
- launch_index=8 phase=L2-8 launch_iso=2026-12-23T12:35:56Z median_ms=139.97458899393678.

Both leg-1 slopes are positive: L1A=+0.3057672013613931 ms per repetition and L1B=+0.15342032556195762 ms per repetition.

## Dry-run witness

- Dry-run status=PASS; resolved command count=10; process_count=10; control_wheel_md5=637ff91e27b1ed966bec41335bd6e674; control_head=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
- The dry-run bank and the actual driver output both contain per-arm RESOLVED command lines and the launch schedule. Schedule offsets for L2-1 through L2-8 are 0, 180, 360, 540, 720, 900, 1080 and 1260 seconds from the first leg-2 launch.

## Provenance and lock

- Lock: /var/tmp/gpu.lock.1. R253 PID 2825231 appended the session and phase entries; the session window was 2026-12-23T12:13:16Z through 2026-12-23T12:36:06Z.
- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674. Control head: ff7bb2589018cc079e375d65d5d44e89dc19fffc. Window A driver md5: 827fc065c4d507d7549af16a45b98846.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. No candidate arm was run.
