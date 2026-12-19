# ROUND 22 attempt 2 instrument record

Attempt 2 at a48c55e corrected the inserts offset and matched the atexit counters, but printed only max_bytes_effective as cap. The source shows effective_cap is the runtime cap at 0x7D76B98. The probe was extended at ab8275f to print both cap fields. Attempt 2 raw copies remain on the box; attempt 3 is the final record.
