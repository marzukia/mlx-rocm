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

ATTENTION ROUTE DETAIL: logsumexp is OUTSIDE_ATTENTION_CLASS.

- wmma: launches=31; duration_ms=27.502008000; per_launch_ms=0.887161548; membership=IN_ATTENTION_CLASS.
- decode: launches=64; duration_ms=0.975126000; per_launch_ms=0.015236344; membership=IN_ATTENTION_CLASS.
- logsumexp: launches=2; duration_ms=0.258642000; per_launch_ms=0.129321000; membership=OUTSIDE_ATTENTION_CLASS.

CLASS RECONCILIATION: 31 WMMA + 64 decode = 95 launches; 27.502008 + 0.975126 = 28.477134 ms. The 2 logsumexp rows and 0.258642 ms are excluded. Do not price 97 launches or 28.736 ms as the attention class.

R22 RE-PRICE: the prior 9.30000124 ms class-average ceiling stays STRUCK. The measured WMMA route has median duration 27.502008000 ms over 31 launches, so per-launch cost is 0.887161548 ms. The original launch reduction of 31 gives 27.502008000 ms, but this is an IDENTITY (N x total/N = total), not a ceiling. The reference uses 64 launches versus our 31, so the deficit is per-launch DURATION, not launch count. The two-launch reference-shaped form is WEAKENED; build_proposal=WITHDRAWN_REARGUE_INNER_LOOP.

REFERENCE CROSS-CHECK: 9.444851000 ms over 64 reference launches gives 0.147575797 ms/launch; launch reduction times that value is 4.574849703 ms. Cross-implementation context only.

STRUCTURAL READ: attention runs at about 13 TFLOP/s while the same-pass dense GEMM class runs at about 93 TFLOP/s, consistent with Cloudy's approximate 95 TFLOP/s framing. The attention class is therefore the structural target. The DEVICE-side small-op cost remains UNPRICED; this read does not close it.

CLOUDY R25 RULING: ACCEPTED as the lane's structural target. The read-input attention deficit is 18.057157000 ms; the current-build range is 18.275149-19.055149 ms. All exceed the 17.80 ms gate need and are labelled CEILING/context, never a saving. The per-launch ratio is 6.011565x.

BANK CORRECTION: Cloudy corrected the read-input deficit from 18.057149 ms to 18.057157 ms. Use 18.057157 wherever the read-input figure appears; the current-build range is unchanged.

CAVEATS: attention FLOPs are the banked R16 normalized-work input, not a new trace FLOP count. The K assignment for the two N=3072 routes is inferred from the measured duration clusters; aggregate dense FLOPs does not depend on that assignment. Matvec, dequant, and other classes have no banked FLOP input and remain NOT_PRICED. No anchor percentage, build, PR, merge, or new GPU run is claimed.
