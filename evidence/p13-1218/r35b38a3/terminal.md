# ROUND 35B/38 terminal

STATUS: PASS.
R35B: rc=0 requested_n=420 prompt_n=420 wall_ms=51.52 tok_s=8152.173913043478 path_label=REFERENCE counters=not_applicable_reference logits_sha256=not_applicable_reference.
R38 COLD: N=978 prompt_n=978 hits=0 inserts=125 evictions=0 decide_lines=125 path_counts={"pin_first": 4, "pipe": 121} path_label=PATH_COLD token_count=8 stream_sha=adc48af7fc0a03dc logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 error=None.
R38 COLD TOKENS: [976, 88835, 540, 52186, 382, 261, 9800, 3675].
R38 WARM: N=978 prompt_n=978 hits=125 inserts=0 evictions=0 decide_lines=125 path_counts={"pipe": 125} path_label=PATH_WARM token_count=8 stream_sha=adc48af7fc0a03dc logits_sha256=b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1 error=None.
R38 WARM TOKENS: [976, 88835, 540, 52186, 382, 261, 9800, 3675].
COMPARISON: {"cold_logits_sha256": "b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1", "cold_stream_sha": "adc48af7fc0a03dc", "logits_checksum_match": true, "token_stream_match": true, "warm_logits_sha256": "b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1", "warm_stream_sha": "adc48af7fc0a03dc"}.
READ: FAST_PATH_SAME_ARITHMETIC_STRUCTURAL_FIX_CANDIDATE.
No percentages, PR, anchor change, or engine change; actual elapsed time remains in session.log.
