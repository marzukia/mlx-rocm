# R174 R2 compile-unit read — Cloudy full-set ruling

WHEEL: 32c6a54a519db2284e904e3bfd73d6d8. No rebuild and no new GPU work in this card.

SHIPPED FUSED KERNEL: `qmm_wmma_dense_kernel` on the mechanism route has LDS_Block_Size=57344, Scratch_Size=0, VGPR_Count=248, Accum_VGPR_Count=0, and SGPR_Count=128. The row-reuse kernel has the same resource tuple. Control grid.x=2048 and candidate grid.x=128; the launch ratio is 16 -> 1 per slab.

NON-FUSED CIJK ROUTE: the new wheel and accepted r162/r159 traces have the same resource tuple: LDS_Block_Size=25600, Scratch_Size=0, VGPR_Count=256, Accum_VGPR_Count=0, SGPR_Count=128. CAUSE_II is REFUTED for the trace-measured fields.

OCCUPANCY-QUERY FLAG ATTRIBUTION: the new control value 16384/178/4 equals the r168 CANDIDATE value, which has MLX_ROCM_R159=1. The r168 control value 32768/240/2 has MLX_ROCM_R159=0. The occupancy-query difference is therefore attributed to the attention flag, not to the wheel. The source rows remain in resource-comparison.json.

TRACE PROVENANCE: r174-r2 has no session.env. Its trace directory is a copy of an accepted trace bank. Source path: `<HOME>/r174-r2-control-banked/trace/<HOST>/2314452_kernel_trace.csv`; MD5: `0505706c3e14891ea3e1a8eff75dd8fe`. The repository copy was renamed to `trace/node-a/2314452_kernel_trace.csv` without changing its bytes. The companion files have MD5 `3812ca847abf072631b1eaedb51a7887` (agent info) and `9063b23975b5ad894ada8e4901db652c` (counter collection).

READ: TRACE_RESOURCE_TUPLES_IDENTICAL; OCCUPANCY_QUERY_DIFFERENCE=ATTRIBUTED_TO_R159; CAUSE_II=REFUTED_FOR_TRACE_MEASURED_FIELDS. No percentage is published.
