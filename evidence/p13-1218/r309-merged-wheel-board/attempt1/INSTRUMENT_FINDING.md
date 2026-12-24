# R309 attempt 1 instrument finding

STATUS=INSTRUMENT_FINDING. START=2026-12-24T11:39:24Z; DONE=2026-12-24T11:40:15Z; active_card_elapsed_s=50.
The first probe used hardcoded counter offsets from an older wheel. On the merged wheel, raw cache_peak values were implausible; phi4-mini reported cache_peak=126851999843920. The first finalizer also counted pre-scrub raw paths and returned 37 identifier hits.
This attempt is preserved separately and is not a valid R309 speed board. Its wall-time raw data remains in the attempt 1 JSON and logs. No attempt 1 median is quoted as a valid R309 result.
The attempt was re-finalized with the corrected bank finalizer. identifier_hits=0 and the attempt 1 MD5SUMS verify cleanly.
