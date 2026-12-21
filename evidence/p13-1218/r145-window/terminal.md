# R145 terminal

STATUS: CPU_BRANCH=MIXED; WALL_BAR_FAIL; CLOSURE_CONTEXT_ONLY; MEMBER_STATUS=OPEN-until-R145; CLOSURE_CALL=CLOUDY.
CPU_PROVENANCE: deterministic R123 inputs verified against R142 metadata; target arrays are the banked R139 flag0/flag1 outputs; CPU only, no GPU or build.
CPU_BIT_MISMATCH_COUNTS: d32 shipped=364282 key_blocked=363877; d64 shipped=219785 key_blocked=152; d96 shipped=780078 key_blocked=778826; d128 shipped=444881 key_blocked=314; rows32 shipped=0 key_blocked=0; rows64 shipped=10276 key_blocked=1; rows128 shipped=40829 key_blocked=9; rows512 shipped=233158 key_blocked=110; rows978 shipped=440076 key_blocked=283; heads_single shipped=1727 key_blocked=0; heads_grouped shipped=36988 key_blocked=8
CPU_BRANCH_READ: branch_a_blocked_order_bitwise=false; branch_b_neither_order_bitwise=false; launched_case_count=8. The result is MIXED; no family closure is claimed.
WALL_S1: control_median_ms=150.6451959721744; candidate_median_ms=162.48637507669628; delta_ms=-11.84117910452187; bar_met=false; baseline_gate_pass=false; wheel_md5=113335974b59c6c1855f6881a8114914.
OCCUPANCY_S1: control=[wmma-layout] blocks_per_CU=2 source=hipOccupancyMaxActiveBlocksPerMultiprocessor dynamic_smem=32768 registers=164 shared_size_bytes=0; candidate=[wmma-layout] blocks_per_CU=3 source=hipOccupancyMaxActiveBlocksPerMultiprocessor dynamic_smem=18944 registers=101 shared_size_bytes=0.
ROUTE_COUNTERS_S1: present for all 9 steady reps per arm; hits=125; inserts=0; evictions=0; cache_peak=6272581632.
WALL_S2: control_median_ms=150.4499849397689; candidate_median_ms=161.7832318879664; delta_ms=-11.333246948197484; bar_met=false; baseline_gate_pass=false; wheel_md5=113335974b59c6c1855f6881a8114914.
OCCUPANCY_S2: control=[wmma-layout] blocks_per_CU=2 source=hipOccupancyMaxActiveBlocksPerMultiprocessor dynamic_smem=32768 registers=164 shared_size_bytes=0; candidate=[wmma-layout] blocks_per_CU=3 source=hipOccupancyMaxActiveBlocksPerMultiprocessor dynamic_smem=18944 registers=101 shared_size_bytes=0.
ROUTE_COUNTERS_S2: present for all 9 steady reps per arm; hits=125; inserts=0; evictions=0; cache_peak=6272581632.
WALL_SUMMARY: wall_gate_pass=false; bar_met_both=false; baseline_gate_pass_both=false; closure_context=true; graded_gain=false; percentage_published=false.
MEMBER_STATUS: OPEN-until-R145; the closure call is reserved to Cloudy. No percentage or graded speed gain is published.
