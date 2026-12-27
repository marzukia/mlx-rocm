# R41b combined terminal

Harness commit 70ff5ebf63fc3f860d12f5c9c569b8edd96f700d; probe MD5 028b15d0c7ae70d85161bc50e5701bbb. The non-aborting mode completed all ten quantification reps in both states with runner rc=0. The routed output gate remains FAIL while measurement_complete=true and output_gate_passed=false; speed and equality are separate axes.

Quantification cold state: median all-rep wall 359.1591625 ms, output gate PASS, ten reps. Routed state: median all-rep wall 179.3013505 ms, output gate FAIL, ten reps, hits=125 inserts=0 in measured reps. Direct logits comparison gives max_abs=0.18477249145507812, mean_abs=0.028573789085548727, fraction_abs_gt_1e-3=0.9844949616122841. Cloudy's pre-registered read is SHAPE_ROUTE_CHANGED_MATH, not last-bit reordering. No speed claim is made from the output-gate-failed arm.

The 128-token divergence test completed one rep in each state with rc=0. The streams differ at position 15 (zero-based index 14): cold token 2413, routed token 41881. The result is DIVERGENCE_OBSERVED, not a cosmetic-only result.

The algorithm-by-M read and prediction are in r41-algorithm-read.md. The multi-length board remains held pending Cloudy's ruling. Raw per-rep files, saved logits arrays, session logs, and manifests are in r41b-quant-* and r41b-diverge-* directories.
