# ROUND 35B/38 terminal

STATUS: GATE_FAIL.
R35B: rc=0 requested_n=420 prompt_n=420 wall_ms=54.14 tok_s=7757.665312153676 path_label=REFERENCE counters=not_applicable_reference logits_sha256=not_applicable_reference.
R38 COLD: N=978 prompt_n=978 hits=0 inserts=128 evictions=0 decide_lines=128 path_counts={"pin_first": 4, "pipe": 124} path_label=PATH_COLD token_count=8 stream_sha=adc48af7fc0a03dc logits_sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 error=None.
R38 COLD TOKENS: [976, 88835, 540, 52186, 382, 261, 9800, 3675].
R38 WARM: N=978 prompt_n=978 hits=0 inserts=128 evictions=253 decide_lines=128 path_counts={"pin_first": 4, "pipe": 124} path_label=PATH_COLD token_count=8 stream_sha=adc48af7fc0a03dc logits_sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 error=None.
R38 WARM TOKENS: [976, 88835, 540, 52186, 382, 261, 9800, 3675].
COMPARISON: {"cold_logits_sha256": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4", "cold_stream_sha": "adc48af7fc0a03dc", "logits_checksum_match": true, "token_stream_match": true, "warm_logits_sha256": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4", "warm_stream_sha": "adc48af7fc0a03dc"}.
READ: FAST_PATH_SAME_ARITHMETIC_STRUCTURAL_FIX_CANDIDATE.
ERRORS: warm path gate failed.
No percentages, PR, anchor change, or engine change; actual elapsed time remains in session.log.
