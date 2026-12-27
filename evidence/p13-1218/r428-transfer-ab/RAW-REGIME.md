# R428 raw regime

- Raw originals remain on Neon under `/var/tmp/r428-output-attempt1`, `/var/tmp/r428-output-attempt2-stopped`, `/var/tmp/r428-output-attempt2-tail`, and `/var/tmp/r428-output-attempt3`; the DRY original is `/var/tmp/r428-dry.log`.
- `RAW-FILE-LIST.json` records each raw path, original MD5, bank MD5, and scrub flag. Bank copies are content-scrubbed; git authorship is unchanged.
- Attempts 1 and 2 are burned attempts and remain separate from the clean attempt-3 launch. No partial attempt-1 or attempt-2 result is reused in the attempt-3 analysis.
- The tracked bank is durable; the Neon `/var/tmp` originals are provenance sources, not a dependency for reading the bank after reboot.
