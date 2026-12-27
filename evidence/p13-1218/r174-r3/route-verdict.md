# R174 route audit — Cloudy full-set ruling

SHIPPED ROUTE: ABSENT. The proper CSV parse in route-audit.json uses the Kernel_Name header, not the last column. Neither control nor candidate runs a qmm_wmma kernel.

EXECUTED MATRIX MIX: 129 affine_dequantize_packed_kernel launches in each arm. Profiled duration is 48.415645 ms in control and 47.105275 ms in candidate. The generated token also runs 256 qmv_wide_kernel launches. These are profiled durations with the instrument overhead named by Cloudy, not wall measurements.

FUSED ROUTE: PROVEN separately in r174-r3-fused/route-audit.json. Control grid.x=2048 and candidate grid.x=128 give a 16 -> 1 launch ratio per slab; resource tuples are identical.

FINDING: the graded shape does not take the fused/WMMA matrix route. The live cost is the dequant-to-full-width step feeding the dense CIJK GEMM. The packed-read family is reopened; the WMMA row-reuse line is closed.
