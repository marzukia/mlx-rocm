# R40y accumulator-residency record

Attempt 1 used source `d2923366dd4d5d63960707fc8712b738dd26b16c`; compilation failed with rc=1 because file-scope accumulator templates were outside the file's device-only `ROCM_FA_WMMA` include guard. The guard repair is source `426ad55879be169956f68e8bd7517bbb5199dbf0`.

Attempt 2 built wheel `2b522f6e106cea5048dfedd5ddbd97c8` with 45,658 ROCm symbols. The occupancy admission gate stopped the run before sweep or wall arms: board `num_regs=164`, candidate `num_regs=170`, threshold 128, and both derived values are one block/CU. Status is `R40Y_OCCUPANCY_ADMISSION_FAIL`; bitwise and wall arms are `NOT_RUN`; decode is frozen.

Both sessions were finalized post hoc to add the required `session.env`, terminal, and `DONE` records. `state_finalized_post_hoc=1` marks that repair. Large fatbin and NumPy artifacts remain on Thebox and are intentionally excluded from this record copy. The occupancy records name wheel MD5 and template instantiation for both arms.

Cloudy ruled attempt 1 VOID and attempt 2 `R40Y_OCCUPANCY_ADMISSION_FAIL`; the accumulator-residency member is closed on its own criterion and was never wall-measured. See `RECORD-CORRECTIONS.md` for the artifact-based clocks, post-finalization file counts, launcher dry-start classification, and counter-availability decision.
