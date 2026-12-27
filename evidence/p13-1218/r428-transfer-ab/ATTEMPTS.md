# R428 attempt history

- Attempt 1: the launcher referenced `r422_probe.py` while the copied probe was named `r428_probe.py`; all 24 launches returned rc=2 before timing. Preserved at `attempt1/`.
- Attempt 2: stopped at Cloudy's hold after phi4 pair-1 OFF/ON completed and pair-2/on was partial. Preserved at `attempt2-stopped/` and `attempt2-tail/`; no partial result was reused.
- Attempt 3: the DRY gate passed for all four faces. The fresh launch ran 24 arms with rc=0, from `2026-12-24T21:52:52Z` to `2026-12-24T21:55:46Z` (174 seconds). Raw output and final analysis are at `attempt3/`; the DRY log is `DRY.log`.
- The computed terminal is FAIL under the pre-registered acceptance formula. No face was behind its control beyond its paired band; the failures are reported face by face in `attempt3/RESULTS.txt` and `attempt3/RESULTS.json`.
