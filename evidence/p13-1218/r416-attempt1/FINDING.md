# R416 attempt 1 bank

Session 2026-12-24T16:51:55Z to 2026-12-24T16:52:11Z; elapsed 16 s; hard stop 300 s. Wheel MD5 30e465268d539206082cfb8a48d07702; source head 2614117e101a6b4689c145fd4ba2f52808802af5. The lock-release stamp is 2026-12-24T16:52:11Z. Three runs are preserved as A, A2, and B; A and A2 are profiled repeats and B is the profiler-off wall control.

- A steady wall: 138.093288056552 ms; A2 steady wall: 133.257193025202 ms; B steady wall: 116.389230825007 ms. Each raw JSON excludes one cold repetition and uses one steady repetition.
- A kernel_sdpa_flash_wmma: 31 launches, total 34.945057 ms, mean 1.127259903226 ms, range 1.096602 to 1.170602 ms.
- A kernel_sdpav_1pass: 32 launches, total 0.479443 ms, mean 0.014982593750 ms, range 0.014201 to 0.016760 ms.
- A2 kernel_sdpa_flash_wmma: 31 launches, total 35.001062 ms, mean 1.129066516129 ms, range 1.092762 to 1.233643 ms.
- A2 kernel_sdpav_1pass: 32 launches, total 0.498361 ms, mean 0.015573781250 ms, range 0.014360 to 0.020960 ms.
- Every individual launch duration is retained in analysis.json. The steady trace windows contain 63 attention launches: 31 WMMA plus 32 SDPAV launches.
- The exact [wmma-layout] line is identical in A, A2, and B: [wmma-layout] dynamic_smem=19712 local_shared_bytes=19712 per_workgroup_scratch_bytes=16384 global_scratch_bytes=6291456 state_lds_bytes=0 q_in_reg=1 block_size=128 declared_bound=256 mask_bytes=2304 occupancy_gain=0
- The layout line has dynamic_smem=19712. It does not contain blocks_per_CU or registers fields; no value is invented for either. Trace VGPR fields remain in the raw trace copies.
- FAPHASE is retained as an instrument finding, not a structural verdict. The log contains repeated block-0 records and interleaved output; the phase milliseconds in analysis.json use a derived clock frequency calibrated to the matched traced launch and disclose that method.
- The separate cold-only attempt is retained outside the bank at HOME/r416-raw-20261224/r416-attempt1-cold-only. It has no steady repetition and is not used for the numbers above.

Raw files are pre-scrub and retained outside the bank on persistent storage. Personal paths and host identifiers are replaced in banked copies. RAW-FILE-LIST.json pairs every banked raw copy with its raw MD5 and persistent path.
