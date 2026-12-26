# Gate 13 fixed-probe terminal

- STATUS: COMPLETE_DIAGNOSTIC_SPEED_ROWS_ONLY
- SESSION: START=2026-12-26T12:26:55Z DONE=2026-12-26T12:46:34Z elapsed_s=1179 rc=0 result_files=35 expected_result_files=35 stop=0 bound_s=1800
- PRE-FLIGHT: digest_match=true wheel=7561f76800808802b65e8e639e4d7b42 harness=d671a0cee1edbd6e3c4f79e594760ac2 engine=d1a645aba96488dc8d6a3e27fb393397 qmm=86c83c51074720d41b086d3c4b5b257d fixed_probe_md5=0a1527fd605583759477e30992147ff4
- COUNT: driver_processes=1 OS_probe_processes=35 samples=35 retained_reps=70 steady_reps=35 cold_records_excluded=35
- STREAM IDENTITY: all 35 processes have matching GRADED and FAST token streams; stream_defect_faces=none
- SPEED ROWS: 7; candidate rows are diagnostic only and are not published
- C13: FAIL_C13 / EXACTNESS_BLOCKED; answer_key_repinned=false; score_pass_claimed=false; logits_digest_change=NOT_MEASURED_IN_GATE13_SPEED_ROUND
- SCOPE: no board row, chart, answer key, anchor, PR, merge, deploy, or vLLM change

## Speed rows

- llama32-3b: n=5 graded_decode_tok_s=114.799992 fast_decode_tok_s=118.105496 prefill_tok_s=7111.650280 graded_spread=0.459247 fast_spread=0.168352 prefill_spread=230.746835 graded_slow_rate=0.000000 fast_slow_rate=0.000000 prefill_slow_rate=0.000000 frozen_decode_pin=190.5 frozen_prefill_pin=8448.6 graded_pct=60.262463 fast_pct=61.997636 prefill_pct=84.175488 prompt_tokens=1022 pin_prompt_n=1021 stream_match=true C13=FAIL_C13 / EXACTNESS_BLOCKED
- phi4-mini: n=5 graded_decode_tok_s=72.115926 fast_decode_tok_s=74.208248 prefill_tok_s=5239.362780 graded_spread=0.354439 fast_spread=0.019089 prefill_spread=73.949326 graded_slow_rate=0.000000 fast_slow_rate=0.000000 prefill_slow_rate=0.000000 frozen_decode_pin=111.7 frozen_prefill_pin=9609.1 graded_pct=64.562154 fast_pct=66.435316 prefill_pct=54.525010 prompt_tokens=978 pin_prompt_n=978 stream_match=true C13=FAIL_C13 / EXACTNESS_BLOCKED
- mistral-7b: n=5 graded_decode_tok_s=86.128093 fast_decode_tok_s=88.481159 prefill_tok_s=4102.045932 graded_spread=0.322406 fast_spread=0.422039 prefill_spread=30.584719 graded_slow_rate=0.000000 fast_slow_rate=0.000000 prefill_slow_rate=0.000000 frozen_decode_pin=109.0 frozen_prefill_pin=4197.9 graded_pct=79.016599 fast_pct=81.175376 prefill_pct=97.716619 prompt_tokens=1079 pin_prompt_n=1077 stream_match=true C13=FAIL_C13 / EXACTNESS_BLOCKED
- llama31-8b: n=5 graded_decode_tok_s=70.671539 fast_decode_tok_s=72.420807 prefill_tok_s=4083.230936 graded_spread=0.299337 fast_spread=0.154365 prefill_spread=23.700961 graded_slow_rate=0.000000 fast_slow_rate=0.000000 prefill_slow_rate=0.000000 frozen_decode_pin=103.9 frozen_prefill_pin=2879.7 graded_pct=68.018805 fast_pct=69.702413 prefill_pct=141.793622 prompt_tokens=1022 pin_prompt_n=1021 stream_match=true C13=FAIL_C13 / EXACTNESS_BLOCKED
- gemma-4-e4b: n=5 graded_decode_tok_s=50.118541 fast_decode_tok_s=49.434354 prefill_tok_s=5171.918167 graded_spread=1.670363 fast_spread=0.068101 prefill_spread=75.043695 graded_slow_rate=0.000000 fast_slow_rate=0.000000 prefill_slow_rate=0.000000 frozen_decode_pin=107.8 frozen_prefill_pin=3907.8 graded_pct=46.492153 fast_pct=45.857471 prefill_pct=132.348589 prompt_tokens=982 pin_prompt_n=982 stream_match=true C13=FAIL_C13 / EXACTNESS_BLOCKED
- qwen35-4b: n=5 graded_decode_tok_s=72.822942 fast_decode_tok_s=70.451104 prefill_tok_s=3764.355341 graded_spread=0.213885 fast_spread=0.063228 prefill_spread=26.479222 graded_slow_rate=0.000000 fast_slow_rate=0.000000 prefill_slow_rate=0.000000 frozen_decode_pin=133.2 frozen_prefill_pin=3968.2 graded_pct=54.671878 fast_pct=52.891219 prefill_pct=94.863045 prompt_tokens=1005 pin_prompt_n=1005 stream_match=true C13=FAIL_C13 / EXACTNESS_BLOCKED
- nemotron-e4b: n=5 graded_decode_tok_s=50.092669 fast_decode_tok_s=49.364008 prefill_tok_s=5191.786773 graded_spread=0.196558 fast_spread=0.359295 prefill_spread=37.231027 graded_slow_rate=0.000000 fast_slow_rate=0.000000 prefill_slow_rate=0.000000 frozen_decode_pin=95.5 frozen_prefill_pin=4534.2 graded_pct=52.453056 fast_pct=51.690060 prefill_pct=114.502818 prompt_tokens=982 pin_prompt_n=982 stream_match=true C13=FAIL_C13 / EXACTNESS_BLOCKED

## Integrity

- MD5SUMS, IDENTIFIER-SCAN.json, LINE-WRAP.json, INTEGRITY.json, RAW-FILE-LIST.json, RAW-SOURCES.json, and PROVENANCE.json are banked beside this card.
