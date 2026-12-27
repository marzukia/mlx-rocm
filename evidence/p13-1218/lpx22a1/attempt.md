# ROUND 22 attempt 1 instrument record

Attempt 1 at ca6557b used inserts offset 0x7D76A08, which is weak_drop_bytes in the post-boundary layout. Its per-rep inserts field stayed zero while the atexit dump reported inserts=125. The wall, hits, evictions, cache peak, and cap fields were unaffected. The offset was corrected to 0x7D76A10 in a48c55e. Attempt 1 raw copies remain on the box; attempt 2 and attempt 3 are the corrected records.
