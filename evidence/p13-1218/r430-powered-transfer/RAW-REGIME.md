# R430 raw regime

- Raw originals remain on Neon under `/var/tmp/r430-output-attempt1-partial` and `/var/tmp/r430-output`; the DRY original is `/var/tmp/r430-dry.log`.
- `RAW-FILE-LIST.json` records each raw path, original MD5, bank MD5, and scrub flag. Bank copies are content-scrubbed; git authorship is unchanged.
- The count-gate partial and the clean 64-arm launch are separate directories. No partial result is reused in the clean analysis.
- The tracked bank is durable; the Neon `/var/tmp` originals are provenance sources, not a dependency for reading the bank after reboot.
