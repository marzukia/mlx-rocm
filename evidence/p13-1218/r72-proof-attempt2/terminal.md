# R72 proof attempt 2 terminal

STATUS: R72_G1_G2_PARTIAL_BOARD_DEATH. Session 2026-12-20T05:53:49Z to 05:54:10Z, elapsed 21 s. No wall and no G3 run.

- Phi4 G1+G2: PASS. Board and candidate returned rc=0 with identical tokens, streams, and logits. Both printed steady hits=125, inserts=0, and cache_bytes_peak=6,272,581,632 B over nine steady reps. Phi4 gate elapsed 6 s.
- Mistral board arm: rc=2 after 3 s. It died with `malloc_async` unable to allocate 117,440,512 B, so board output and paired bit-exact comparison are absent.
- Mistral candidate arm: rc=0 after 6 s with nonzero tokens and valid output. Candidate proofs show resident_entries=0, resident_bytes=0, scratch_pool_bytes=117,440,512 B, scratch_bytes_peak=117,440,512 B, tile proof present, packed_model_file_bytes=4,077,395,968 B, packed_read_tiles=18,847,744, and final_buffer_count=3. Historical cache_bytes_peak was 8,489,271,296 B; current resident cache was zero.
- Mistral paired gate: FAIL because the board arm died. Gate elapsed 6 s. The candidate proofs are retained, but no full G1+G2 pass is claimed.

Attempt 1 is preserved separately as INSTRUMENT_FAIL_PROBE_COUNTER_MAP. No PR, answer-key change, precision move, anchor change, vLLM touch, or G3 run.
