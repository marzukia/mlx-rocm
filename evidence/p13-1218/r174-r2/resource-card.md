# R174 R2 compile-unit read

WHEEL: 32c6a54a519db2284e904e3bfd73d6d8. No rebuild and no new GPU work in this card.

SHIPPED FUSED KERNEL: `qmm_wmma_dense_kernel` on the mechanism route has LDS_Block_Size=57344, Scratch_Size=0, VGPR_Count=248, Accum_VGPR_Count=0, and SGPR_Count=128. The row-reuse kernel has the same resource tuple. Control grid.x=2048 and candidate grid.x=128; the launch ratio is 16 -> 1 per slab.

NON-FUSED CIJK ROUTE: the new wheel and accepted r162/r159 traces have the same resource tuple: LDS_Block_Size=25600, Scratch_Size=0, VGPR_Count=256, Accum_VGPR_Count=0, SGPR_Count=128. These tuples are identical; this is evidence against a compile-unit effect for those fields, not a complete causal verdict.

OCCUPANCY-QUERY ROWS: the new non-fused control prints dynamic_smem=16384, registers=178, blocks_per_CU=4, shared_size_bytes=0. Accepted rows are r162 control 32768/240/2/0, r162 candidate 24576/173/2/0, r168 control 32768/240/2/0, r168 candidate 16384/178/4/0, and the r159 candidate occupancy line 16384/240/4. These are different measurements from the trace tuples and are preserved with their source paths in resource-comparison.json.

READ: TRACE_RESOURCE_TUPLES_IDENTICAL; OCCUPANCY_QUERY_ROWS_DIFFER; CAUSE_II=UNRESOLVED_PENDING_CLOUDY. No percentage and no causal claim is published by this card.
