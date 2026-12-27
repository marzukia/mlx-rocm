# R433 raw regime

- Raw originals remain on Neon under `/var/tmp/r433-output`; the DRY original is `/var/tmp/r433-dry.log`.
- `RAW-FILE-LIST.json` records each raw path, original MD5, bank MD5, and scrub flag. Bank copies are content-scrubbed; git authorship is unchanged.
- The cross-session reference is the preserved R431 clean bank at record `0db915b7a00b98c52ec9403fb08c7a87d2474c45`, directory `evidence/p13-1218/r431-graded-region/attempt2-clean/`. Its raw originals remain under `/var/tmp/r431-output-attempt3` on Neon. No reference result is overwritten or reused as a new measurement.
- The tracked bank is durable; the Neon originals are provenance sources, not a dependency for reading the bank after reboot.
