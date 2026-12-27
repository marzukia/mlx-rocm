# R435 raw regime

- Raw originals remain on Neon under `/var/tmp/r435-output`; the DRY original is `/var/tmp/r435-dry.log`.
- `RAW-FILE-LIST.json` records each raw path, original MD5, bank MD5, and scrub flag. Bank copies are content-scrubbed; git authorship is unchanged.
- The tracked bank is durable; the Neon originals are provenance sources, not a dependency for reading the bank after reboot.
