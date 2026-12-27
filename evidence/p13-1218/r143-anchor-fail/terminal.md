# R143 anchor-gate terminal

CORRECTION: Cloudy ruled this run NOT VOID; the gate was mis-specified, the vehicle was proven, and the form is prompt_only_max_tokens_1. The frozen denominator remains unchanged.

STATUS: ANCHOR_GATE_FAIL; PARTITION_PUBLISHED=false; PROFILED_ARMS=NOT_RUN; NO_PRODUCT_CHANGE.
ATTEMPT1: the parent shell held `gpu.lock.1`, so the runner aborted before measurement with elapsed_s=0. The abort record is preserved in `attempt1-lock/`.
ATTEMPT2: the unprofiled reference request completed rc=0. The anchor gate failed with median_prompt_ms=90.545, tok_s=10801.259042465072, expected_tok_s=9609.1, tolerance=0.05, allowed_tok_s=9128.645-10089.555, steady_n=9. The session elapsed_s=7; no profiled arm ran.
PROVENANCE: server_md5=3c1f5c632b780f3ec521526ed8a96f6b; gguf_md5=638ab78d9a60d636c768b0f0dbf9dcf7; profiler_md5=132cb6a860aa84f0457251da97f6aa73; prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da. Exact server and client commands are in `attempt2/command.txt`.
RESULT: no reference class partition, no coverage claim, and no contamination evaluation was published in attempt2. The original anchor gate failed as specified; Cloudy later ruled the gate mis-specified and the vehicle proven. R146 is the ordered follow-up. Build=false; product_change=NONE; vLLM=UNTOUCHED.
