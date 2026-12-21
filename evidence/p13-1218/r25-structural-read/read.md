# R25 structural attention-class read — no card

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R25_STRUCTURAL_READ.

PROVENANCE: wheel 32c6a54a519db2284e904e3bfd73d6d8; source 4dcfe616a825f284390d59f0a571ffb9281fb2ca; steady reps=5; measured GEMM M=977; layers=32. Inputs are the banked R6 raw trace and R16 normalized attention work. No new measurement was performed.

METHOD: each rep is selected by its raw start/end timestamps. Dense FLOPs use the banked shape log and actual launch counts. The two N=3072 routes are separated by their measured duration clusters; their K labels are inferred, while aggregate dense FLOPs is independent of that assignment. Rates are FLOPs divided by measured route/class duration, never class-average cost times launch count.

PER-CLASS RESULT:

- attention: launches=95; duration_ms=28.477134000; normalized_work_tflops=0.363606822912; effective_tflops_per_s=12.768378409.
- dense_gemm: launches=125; duration_ms=66.192313000; flops_tflops=6.128312254; effective_tflops_per_s=92.583443254.
- matvec: launches=256; duration_ms=12.837701000; flops_tflops=NOT_BANKED; effective_tflops_per_s=NOT_PRICED.
- dequant: launches=3; duration_ms=0.037120000; flops_tflops=NOT_BANKED; effective_tflops_per_s=NOT_PRICED.
- other: launches=1409; duration_ms=23.015277000; flops_tflops=NOT_BANKED; effective_tflops_per_s=NOT_PRICED.

DENSE ROUTES:

- N=16384,K=3072: launches=31; duration_ms=29.477099000; flops=3048789245952; tflops_per_s=103.429080519.
- N=3072,K=3072: launches=31; duration_ms=6.068548000; flops=571647983616; tflops_per_s=94.198477727.
- N=3072,K=8192: launches=31; duration_ms=20.685055000; flops=1524394622976; tflops_per_s=73.695459015.
- N=5120,K=3072: launches=32; duration_ms=9.957009000; flops=983480401920; tflops_per_s=98.772673794.

ATTENTION ROUTES:

- wmma: launches=31; duration_ms=27.502008000; per_launch_ms=0.887161548.
- decode: launches=64; duration_ms=0.975126000; per_launch_ms=0.015236344.
- logsumexp: launches=2; duration_ms=0.258642000; per_launch_ms=0.129321000.

R22 RE-PRICE: the prior 9.30000124 ms class-average ceiling stays STRUCK. The measured WMMA route has median duration 27.502008000 ms over 31 launches, so per-launch cost is 0.887161548 ms. The original launch reduction of 31 gives a route price of 27.502008000 ms. This is a measured-route ceiling, not a measured candidate saving; build_proposal=PENDING_CLOUDY.

REFERENCE CROSS-CHECK: 9.444851000 ms over 64 reference launches gives 0.147575797 ms/launch; launch reduction times that value is 4.574849703 ms. Cross-implementation context only.

STRUCTURAL READ: attention runs at about 13 TFLOP/s while the same-pass dense GEMM class runs at about 93 TFLOP/s, consistent with Cloudy's approximate 95 TFLOP/s framing. The attention class is therefore the structural target. The DEVICE-side small-op cost remains UNPRICED; this read does not close it.

CAVEATS: attention FLOPs are the banked R16 normalized-work input, not a new trace FLOP count. The K assignment for the two N=3072 routes is inferred from the measured duration clusters; aggregate dense FLOPs does not depend on that assignment. Matvec, dequant, and other classes have no banked FLOP input and remain NOT_PRICED. No anchor percentage, build, PR, merge, or new GPU run is claimed.
