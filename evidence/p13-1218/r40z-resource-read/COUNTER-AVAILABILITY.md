# Counter availability finding

SOURCE: `evidence/p13-1218/r160-occupancy/metrics.txt`, rocprofv3 1.3.2, ROCm 7.14.0.

OBSERVED: exactly three occupancy counters, `MeanOccupancyPerActiveCU`, `MeanOccupancyPerCU`, and `OccupancyPercent`, plus agent attributes; each occupancy counter is `SPM Not Supported`, and the list has no byte, DRAM, or L2 metric.

DECISION: the counters route is `UNAVAILABLE-ON-THIS-GPU`; the install was denied on that evidence. No host change, third-party code, or card time was spent on the counters route.

NEON_TOOL_GATE: the installed `<HOME>/r94-rocm/core-7.14/bin/rocprofv3` banner reported 1.3.2, but `-L` returned rc=1 with `ModuleNotFoundError: No module named 'rocprofv3'`; no supported-counter names were printed.
