# R431 raw regime

- Raw originals remain on Neon under `/var/tmp/r431-output-attempt1-partial`, `/var/tmp/r431-output-attempt2-preflight-partial`, and `/var/tmp/r431-output-attempt3`. The clean DRY original is `/var/tmp/r431-dry-attempt3.log`.
- `RAW-FILE-LIST.json` records each raw path, original MD5, bank MD5, and scrub flag. Bank copies are content-scrubbed; git authorship is unchanged.
- Each stopped attempt is preserved separately. The clean analysis uses only `attempt2-clean/`; attempt 1 and the attempt 2 preflight partial do not enter its verdict. The clean bank directory is named to match Cloudy RULING-4487; its raw originals retain the Neon attempt3 path in `RAW-FILE-LIST.json`.
- The tracked bank is durable; the Neon originals are provenance sources, not a dependency for reading the bank after reboot.
