# ROUND 28 terminal

Provenance: probe_md5=2b6e337ac996c5e938aa54cb6074dff7; analyze_md5=bdcbfa73282bafb633904b1a75121ff5; wheel_so_md5=7f741814096164ab1883328c11882965.
Machine time: start=09:56:12; done=09:56:28; seconds=16.
ARM A status=OK steady_n=9 median_ms=157.83163695596159 spread_ms=20.724660018458962 evictions=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0] pin_env=default.
OUTPUT A generated_token_ids=[976, 88835, 540, 52186, 382, 261, 9800, 3675] count=8 stream_sha=adc48af7fc0a03dc logits_sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 last_logits_shape=[1, 200064].
ARM B status=OK steady_n=9 median_ms=153.33662694320083 spread_ms=14.894583960995078 evictions=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0] pin_env=0.
OUTPUT B generated_token_ids=[976, 88835, 540, 52186, 382, 261, 9800, 3675] count=8 stream_sha=adc48af7fc0a03dc logits_sha256=fa9481807e1b8f01502dd875cc315c7dffeb4a11b4226c46d9aacb1017494089 last_logits_shape=[1, 200064].
ARM C status=OK steady_n=9 median_ms=156.3668418675661 spread_ms=8.956684963777661 evictions=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0] pin_env=default.
OUTPUT C generated_token_ids=[976, 88835, 540, 52186, 382, 261, 9800, 3675] count=8 stream_sha=adc48af7fc0a03dc logits_sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 last_logits_shape=[1, 200064].
CONTROL A_C median_abs_delta_ms=1.4647950883954763 streams_identical=True logits_checksum_match=True.
COMPARE B_A median_delta_ms=-4.495010012760758 B_faster_ms=4.495010012760758 streams_identical=True logits_checksum_match=False.
READ: status=READ_C; read=NO_EFFECT; action=pin is an instrument setting only; return to the quantized-path split.
CONFIGURATION CAVEAT: B output differs from A; the wall comparison is configuration-limited and is not a like-for-like numerical claim.
PRECONDITION: see r28-precondition.md; per-shape fallback numerics are not guaranteed bit-identical.
No anchor percentage, PR, merge, or graded-gain claim is made by this terminal.
