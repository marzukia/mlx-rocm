# R157 source evidence

WHEEL: compiler-resources.json and wheel-build.env bind the analysis to libmlx MD5 e91103079fb250d037b8374f313ea9e0 at source head 890a863b55f08405fe02c1dbb5d37ad337d7edf6. The compiler excerpts come from the existing gfx1201 device objects; object and notes MD5 values are recorded in compiler-resources.json. No rebuild was performed.

RESOURCES: the target records are the exact phi4-mini and llama32-3b WMMA and vector instantiations present in the R156 traces. The WMMA compiler records report group_segment_fixed_size=0; the runtime request is separately taken from occupancy-source.txt because the trace LDS_Block_Size zero is not the dynamic footprint. The vector records report group_segment_fixed_size=4480 and trace LDS_Block_Size=4608, leaving 128 B of dynamic LDS.

OCCUPANCY: occupancy-source.txt preserves the existing hipOccupancyMaxActiveBlocksPerMultiprocessor result of two blocks per CU for both WMMA faces. The grid arithmetic uses the banked device line reported_cus=32 and reported_warp=32. Profiler Grid_Size_X is total threads along X, so actual blocks are (Grid_Size_X / Workgroup_Size_X) * Grid_Size_Y * Grid_Size_Z. Waves per block are workgroup threads divided by the compiler wavefront size.

REFERENCE: reference_ms_per_launch is read from the accepted R154 analysis. For phi4-mini it is 9.444851 / 64 = 0.147575796875 ms. The reference occupancy datum is two blocks per CU. The llama32 reference occupancy is not asserted.

PREDICTION: the inverse-active-blocks model is a prediction, not a measured wall. Doubling from two to four blocks per CU requires local memory at or below 16,384 B and, under the labelled 65,536-register budget, at most 128 VGPR at 128 threads. The local-memory-only case is shown separately so a register co-limit cannot be hidden.

ENUMERATION: launch-enumeration.csv selects rep=1, the first non-cold record, from each preserved profiled raw result. Rows are sorted by Start_Timestamp. It contains exactly 31 phi4-mini and 27 llama32-3b WMMA launches, with no layer identifier invented.

R152_CAVEATS: every llama32 reference figure inherited from R152 carries prompt_n_match=false (1021 versus expected 1022) and regenerated_analysis=true; see evidence/p13-1218/r152-reference/bank-note.md.
