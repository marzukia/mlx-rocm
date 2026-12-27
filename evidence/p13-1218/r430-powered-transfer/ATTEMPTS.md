# R430 attempt history

- Attempt 1: stopped at the ordered-count gate after 49 completed arm summaries (24.5 pairs). The order said 32 timed runs, while eight ON/OFF pairs on four faces require 64 arms. Preserved at `attempt1-partial/`; no final result was produced and no partial was reused.
- Attempt 2: Cloudy RULING-4485 confirmed 32 pairs / 64 arms / 64 processes. The fresh launch completed all 64 arms with rc=0 from `2026-12-24T22:15:21Z` to `2026-12-24T22:22:56Z` (455 seconds). Raw output and analysis are at `attempt2-clean/`; the DRY log is `DRY.log`.
- The computed terminal is FAIL with `PHI4_ONLY_BRANCH_ITEM`. There are no hard arm or output-gate failures and no regression beyond the paired band. See `attempt2-clean/RESULTS.txt` and `attempt2-clean/RESULTS.json` for every face and pair.
