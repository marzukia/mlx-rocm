# R29 launch-attributable idle read

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R29_LAUNCH_ATTRIBUTABLE_READ.

PROVENANCE: wheel 32c6a54a519db2284e904e3bfd73d6d8; source 4dcfe616a825f284390d59f0a571ffb9281fb2ca; steady reps=5; inputs are banked R6 raw rep windows and KERNEL_DISPATCH start/end rows.

METHOD: each rep is selected by the same raw start/end join used by r25_structural_read.py. Positive adjacent inter-row idle is partitioned at the card's named >1 ms boundary. Gaps <=1 ms are dispatch-attributable idle; gaps >1 ms are long-gap mass. The small-op breakdown attributes each gap to the following kernel class. Raw rep edge idle is outside both partitions.

PER-REP RESULTS:

- rep 1: raw_window_ms=145.892780; trace_window_ms=145.292682; rows=1887; dispatch_attributable_idle_ms=8.315824; long_gap_census=2; long_gap_mass_ms=7.204533; edge_idle_ms=0.600098; kernel_sum_ms=129.772325; raw_wall_minus_kernel_ms=16.120455; small_op_dispatch_idle_ms=7.490538; small_op_next_class_attribution_ms={"dequant": 0.00988, "matvec": 0.839406, "other": 6.641252}; reconciliation_error_ms=0.000000000; reconciliation_pass=True; branch=BUILD_CANDIDATE.
- rep 2: raw_window_ms=148.149493; trace_window_ms=147.509140; rows=1888; dispatch_attributable_idle_ms=8.437939; long_gap_census=3; long_gap_mass_ms=8.658800; edge_idle_ms=0.640353; kernel_sum_ms=130.412401; raw_wall_minus_kernel_ms=17.737092; small_op_dispatch_idle_ms=7.557462; small_op_next_class_attribution_ms={"dequant": 0.00992, "matvec": 0.830482, "other": 6.71706}; reconciliation_error_ms=0.000000000; reconciliation_pass=True; branch=BUILD_CANDIDATE.
- rep 3: raw_window_ms=151.568346; trace_window_ms=150.832892; rows=1894; dispatch_attributable_idle_ms=8.164499; long_gap_census=3; long_gap_mass_ms=11.987936; edge_idle_ms=0.735454; kernel_sum_ms=130.680457; raw_wall_minus_kernel_ms=20.887889; small_op_dispatch_idle_ms=7.366663; small_op_next_class_attribution_ms={"dequant": 0.01004, "matvec": 0.829721, "other": 6.526902}; reconciliation_error_ms=0.000000000; reconciliation_pass=True; branch=BUILD_CANDIDATE.
- rep 4: raw_window_ms=153.694912; trace_window_ms=153.118854; rows=1888; dispatch_attributable_idle_ms=8.586193; long_gap_census=3; long_gap_mass_ms=13.361659; edge_idle_ms=0.576058; kernel_sum_ms=131.171002; raw_wall_minus_kernel_ms=22.523910; small_op_dispatch_idle_ms=7.714374; small_op_next_class_attribution_ms={"dequant": 0.01008, "matvec": 0.819332, "other": 6.884962}; reconciliation_error_ms=0.000000000; reconciliation_pass=True; branch=BUILD_CANDIDATE.
- rep 5: raw_window_ms=153.790173; trace_window_ms=153.125554; rows=1894; dispatch_attributable_idle_ms=7.940507; long_gap_census=4; long_gap_mass_ms=13.602875; edge_idle_ms=0.664619; kernel_sum_ms=131.582172; raw_wall_minus_kernel_ms=22.208001; small_op_dispatch_idle_ms=7.143259; small_op_next_class_attribution_ms={"dequant": 0.01, "matvec": 0.820644, "other": 6.312615}; reconciliation_error_ms=0.000000000; reconciliation_pass=True; branch=UNPRICED_BELOW_BUILD_BAND.

READ: dispatch-attributable idle ranges from 7.940507 to 8.586193 ms per rep. Four reps fall in the 8.0-13.567605 ms BUILD_CANDIDATE band; rep 5 is below that band but above the priced-short band. No rep supports PRICED_SHORT closure. The R26 closure is REOPENED_UNPRICED and R28 attempt 4 remains FROZEN_PENDING_CLOUDY_R29_RULING.

RECONCILIATION: all_reconciliation_pass=True; for each rep, raw_wall_minus_kernel equals dispatch idle + long-gap mass + edge idle within 1 us.

CAVEATS: this is a file read, not a new GPU measurement or a device-side phase partition. The <=1 ms and >1 ms partition follows the card's gap-census boundary. Small-op attribution uses the following kernel class and does not prove the host call site. No anchor percentage, build, PR, merge, or attempt 4 is claimed.
