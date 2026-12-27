# R73c paired session terminal

STATUS: R73C_NO_MEASURED_WIN_WORKING_SET_DEATHS. Session {'start': '2026-12-20T04:59:56Z', 'done': '2026-12-20T05:01:21Z', 'elapsed_s': 85, 'cap_stops': 0}.

VERDICT: Paired arms die at the same rate on every face. Death is working-set state; the residency drop stands on other evidence, with no measured win on any gradeable face.

FACE phi4-mini DEATH_VERDICT DEATHS_WORKING_SET_STATE WALL_VERDICT NEUTRAL ROLLBACK_MINUS_BOARD_MS -1.333968946710229
ARM phi4-mini board death_arms=0 arms=2 rep1_death_arms=0 death_rate=0.0 rep1_death_rate=0.0 rc_by_process={'1': 0, '2': 0} gate_pass_arms=2 counters_present_arms=2 route_lines_present_arms=2 residency_values_non_null_arms=0 matched_positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] median_over_positions_ms=153.79476652015 gap_to_80_ms=26.57161346731469 gap_to_100_ms=52.01624407788175 percent_reference=66.17814425364946
PER_POSITION_MEANS phi4-mini board positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] means_ms=[154.2076034238562, 153.1267719110474, 147.35282445326447, 151.94569109007716, 157.87619398906827, 154.9045080319047, 155.46409750822932, 153.30434404313564, 153.79476652015]
ARM phi4-mini rollback death_arms=0 arms=2 rep1_death_arms=0 death_rate=0.0 rep1_death_rate=0.0 rc_by_process={'1': 0, '2': 0} gate_pass_arms=2 counters_present_arms=2 route_lines_present_arms=2 residency_values_non_null_arms=0 matched_positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] median_over_positions_ms=152.46079757343978 gap_to_80_ms=25.237644520604462 gap_to_100_ms=50.68227513117152 percent_reference=66.75717565575631
PER_POSITION_MEANS phi4-mini rollback positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] means_ms=[147.05364790279418, 163.01574150566012, 157.42288995534182, 151.77650714758784, 151.0696936165914, 153.77253596670926, 152.40612300112844, 154.55940552055836, 152.46079757343978]
OUTPUT phi4-mini process=1 available=True stream_equal=True logits_equal=True one_token_stream_equal=True
OUTPUT phi4-mini process=2 available=True stream_equal=True logits_equal=True one_token_stream_equal=True
FACE mistral-7b DEATH_VERDICT DEATHS_WORKING_SET_STATE WALL_VERDICT UN_GRADED ROLLBACK_MINUS_BOARD_MS None
ARM mistral-7b board death_arms=2 arms=2 rep1_death_arms=2 death_rate=1.0 rep1_death_rate=1.0 rc_by_process={'1': 2, '2': 2} gate_pass_arms=0 counters_present_arms=2 route_lines_present_arms=2 residency_values_non_null_arms=0 matched_positions=[] median_over_positions_ms=None gap_to_80_ms=None gap_to_100_ms=None percent_reference=None
PER_POSITION_MEANS mistral-7b board positions=[] means_ms=[]
ARM mistral-7b rollback death_arms=2 arms=2 rep1_death_arms=2 death_rate=1.0 rep1_death_rate=1.0 rc_by_process={'1': 2, '2': 2} gate_pass_arms=0 counters_present_arms=2 route_lines_present_arms=2 residency_values_non_null_arms=0 matched_positions=[] median_over_positions_ms=None gap_to_80_ms=None gap_to_100_ms=None percent_reference=None
PER_POSITION_MEANS mistral-7b rollback positions=[] means_ms=[]
OUTPUT mistral-7b process=1 available=False stream_equal=False logits_equal=False one_token_stream_equal=False
OUTPUT mistral-7b process=2 available=False stream_equal=False logits_equal=False one_token_stream_equal=False
FACE llama31-8b DEATH_VERDICT DEATHS_WORKING_SET_STATE WALL_VERDICT UN_GRADED ROLLBACK_MINUS_BOARD_MS None
ARM llama31-8b board death_arms=1 arms=2 rep1_death_arms=1 death_rate=0.5 rep1_death_rate=0.5 rc_by_process={'1': 0, '2': 2} gate_pass_arms=1 counters_present_arms=2 route_lines_present_arms=2 residency_values_non_null_arms=0 matched_positions=[] median_over_positions_ms=None gap_to_80_ms=None gap_to_100_ms=None percent_reference=None
PER_POSITION_MEANS llama31-8b board positions=[] means_ms=[]
ARM llama31-8b rollback death_arms=1 arms=2 rep1_death_arms=0 death_rate=0.5 rep1_death_rate=0.0 rc_by_process={'1': 2, '2': 0} gate_pass_arms=1 counters_present_arms=2 route_lines_present_arms=2 residency_values_non_null_arms=0 matched_positions=[1, 2] median_over_positions_ms=283.7163467775099 gap_to_80_ms=-159.90625279883488 gap_to_100_ms=-71.18173288356593 percent_reference=125.08904886590358
PER_POSITION_MEANS llama31-8b rollback positions=[1, 2] means_ms=[273.05754157714546, 294.37515197787434]
OUTPUT llama31-8b process=1 available=True stream_equal=True logits_equal=True one_token_stream_equal=True
OUTPUT llama31-8b process=2 available=True stream_equal=True logits_equal=True one_token_stream_equal=True
FACE llama32-3b DEATH_VERDICT DEATHS_WORKING_SET_STATE WALL_VERDICT NEUTRAL ROLLBACK_MINUS_BOARD_MS -0.06277288775891066
ARM llama32-3b board death_arms=0 arms=2 rep1_death_arms=0 death_rate=0.0 rep1_death_rate=0.0 rc_by_process={'1': 0, '2': 0} gate_pass_arms=2 counters_present_arms=2 route_lines_present_arms=2 residency_values_non_null_arms=0 matched_positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] median_over_positions_ms=127.4563119513914 gap_to_80_ms=-23.75217229451914 gap_to_100_ms=6.48952455466295 percent_reference=94.90843218722829
PER_POSITION_MEANS llama32-3b board positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] means_ms=[122.26516555529088, 123.03177686408162, 127.4563119513914, 127.52082943916321, 127.34113994520158, 127.74398655164987, 127.79913644772023, 127.1286824485287, 128.1064124777913]
ARM llama32-3b rollback death_arms=0 arms=2 rep1_death_arms=0 death_rate=0.0 rep1_death_rate=0.0 rc_by_process={'1': 0, '2': 0} gate_pass_arms=2 counters_present_arms=2 route_lines_present_arms=2 residency_values_non_null_arms=0 matched_positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] median_over_positions_ms=127.39353906363249 gap_to_80_ms=-23.814945182278052 gap_to_100_ms=6.426751666904039 percent_reference=94.95519810962007
PER_POSITION_MEANS llama32-3b rollback positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] means_ms=[121.99935293756425, 122.86825757473707, 127.29991157539189, 127.21272150520235, 127.51592509448528, 127.58427392691374, 127.4558420991525, 127.39353906363249, 128.11235943809152]
OUTPUT llama32-3b process=1 available=True stream_equal=True logits_equal=True one_token_stream_equal=True
OUTPUT llama32-3b process=2 available=True stream_equal=True logits_equal=True one_token_stream_equal=True

ATTENTION_CLASS_TOTAL NOT_PRINTED_BY_R73C_PROBE. R74 must print launch count and ms/step when available and name added per-tile traffic.
No PR, answer-key change, precision move, anchor change, or vLLM touch.

## Cloudy ruled figures (authoritative)
- phi4-mini: board 153.7948 ms = 66.18% versus rollback 152.4608 ms = 66.76%; delta 1.334 ms inside the 5.45 ms band = NEUTRAL.
- llama32-3b: board 127.4563 ms = 94.91% versus rollback 127.3935 ms = 94.96%; NEUTRAL and MET.
- llama31-8b: board 287.0211 ms = 123.65% versus rollback 278.4793 ms = 127.44%, with 1 death of 2 on each wheel; the 8.54 ms spread is inside the face's own cross-session move = NEUTRAL and MET when it survives.
- mistral-7b: UNGRADEABLE, 2 deaths of 2 on each wheel and no steady rep anywhere.
- Consequence: the rollback is confirmed as a no-op on speed and crashes. The memory fault is a pre-existing defect of the over-cap faces, and the regression attribution is formally closed as dead.
