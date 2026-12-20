# R94 paired phi4-mini terminal

STATUS: R94_CONTROL_GATE_ABSENT.
SESSION: {'start_iso': '2026-12-20T11:46:39Z', 'start_epoch': '1797767199', 'done_iso': '2026-12-20T11:47:02Z', 'done_epoch': '1797767222', 'elapsed_s': '23', 'os_elapsed_s': '23', 'shell_elapsed_s': '23', 'machine_time_s': '23', 'conflict': '0', 'cap_s': '300', 'failed': '0', 'initial_analyze_rc': '1', 'analyze_rc': '0'}
IDENTITY_BASIS=unprofiled control gate; profiled digests are context
CONTROL_RULE={'status': 'NOT_EVALUABLE_CONTROL_GATE_ABSENT', 'unchanged_code_arm': 'current', 'same_session': True, 'gate': 'unprofiled', 'profiled_digests': 'context'}
BUILD={'status': 'UNKNOWN', 'reason': 'R94 bank has no BUILD START/DONE stamp; duration is unknown, not zero'}
PROFILER_GATE_PASS=True DIGEST_MOVED=None BIT_EXACT_LOGITS=None
OCCUPANCY=[{'config': 'current', 'smem_bytes': '60420', 'blocks': '1', 'hip_error': '0', 'message': 'no'}, {'config': 'new', 'smem_bytes': '60420', 'blocks': '1', 'hip_error': '0', 'message': 'no'}, {'config': 'current', 'smem_bytes': '60420', 'blocks': '1', 'hip_error': '0', 'message': 'no'}, {'config': 'new', 'smem_bytes': '32768', 'blocks': '2', 'hip_error': '0', 'message': 'no'}]
KERNEL_ATTRIBUTES=[{'num_regs': '159', 'shared_size_bytes': '0', 'local_size_bytes': '288', 'max_threads_per_block': '256', 'max_dynamic_shared_size_bytes': '65536', 'hip_error': '0', 'message': 'no'}, {'num_regs': '164', 'shared_size_bytes': '0', 'local_size_bytes': '288', 'max_threads_per_block': '256', 'max_dynamic_shared_size_bytes': '65536', 'hip_error': '0', 'message': 'no'}]
LAUNCHER_LAYOUT=['[wmma-layout] dynamic_smem=32768 local_shared_bytes=32768 per_workgroup_scratch_bytes=16384 global_scratch_bytes=6291456 state_lds_bytes=0']
PROFILED_DIGEST_SHARING=True
ARM run=current-a wheel_md5=6552c32444b5a7a4edced958511af1e9 wheel_version=0.32.3.dev20261220+8f686719 flag_presence=False flag_value=<absent> identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': '4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7'} identity_matches_banked=False
PROFILER run=current-a gate={'status': 'PASS', 'checks': {'support_banner': True, 'resolved_profiler_path': True, 'profiler_md5': True, 'nonzero_kernel_rows': True, 'coverage_ok': True}, 'coverage_ratio_median': 0.8699800691634584, 'raw_kernel_rows': 19267, 'trace_csv': 'trace-current-a/gpu/2110049_kernel_trace.csv', 'errors': []} attention={'launches': 485, 'gpu_ms_total': 196.693915, 'passes': 5, 'gpu_ms_per_pass': 39.338783, 'median_gpu_ms_per_pass': 39.452254}
ARM run=candidate-a wheel_md5=23039c8fa8777db8ec83763fef442fc0 wheel_version=0.32.3.dev20261220+d4428f7d flag_presence=False flag_value=<absent> identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': '4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7'} identity_matches_banked=False
PROFILER run=candidate-a gate={'status': 'PASS', 'checks': {'support_banner': True, 'resolved_profiler_path': True, 'profiler_md5': True, 'nonzero_kernel_rows': True, 'coverage_ok': True}, 'coverage_ratio_median': 0.874424658813567, 'raw_kernel_rows': 19260, 'trace_csv': 'trace-candidate-a/gpu/2110146_kernel_trace.csv', 'errors': []} attention={'launches': 485, 'gpu_ms_total': 182.526619, 'passes': 5, 'gpu_ms_per_pass': 36.5053238, 'median_gpu_ms_per_pass': 35.147356}
ARM run=current-b wheel_md5=6552c32444b5a7a4edced958511af1e9 wheel_version=0.32.3.dev20261220+8f686719 flag_presence=False flag_value=<absent> identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': '4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7'} identity_matches_banked=False
PROFILER run=current-b gate={'status': 'PASS', 'checks': {'support_banner': True, 'resolved_profiler_path': True, 'profiler_md5': True, 'nonzero_kernel_rows': True, 'coverage_ok': True}, 'coverage_ratio_median': 0.8791553599249602, 'raw_kernel_rows': 19283, 'trace_csv': 'trace-current-b/gpu/2110243_kernel_trace.csv', 'errors': []} attention={'launches': 485, 'gpu_ms_total': 203.097194, 'passes': 5, 'gpu_ms_per_pass': 40.6194388, 'median_gpu_ms_per_pass': 39.50075}
ARM run=candidate-b wheel_md5=23039c8fa8777db8ec83763fef442fc0 wheel_version=0.32.3.dev20261220+d4428f7d flag_presence=False flag_value=<absent> identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': '4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7'} identity_matches_banked=False
PROFILER run=candidate-b gate={'status': 'PASS', 'checks': {'support_banner': True, 'resolved_profiler_path': True, 'profiler_md5': True, 'nonzero_kernel_rows': True, 'coverage_ok': True}, 'coverage_ratio_median': 0.8747950793279069, 'raw_kernel_rows': 19277, 'trace_csv': 'trace-candidate-b/gpu/2110339_kernel_trace.csv', 'errors': []} attention={'launches': 485, 'gpu_ms_total': 185.215895, 'passes': 5, 'gpu_ms_per_pass': 37.043178999999995, 'median_gpu_ms_per_pass': 35.447738}
ARM_TOTAL arm=current attention_steady_n=10 attention_median_gpu_ms_per_pass=39.4585365 attention_mean_gpu_ms_per_pass=39.9791109
ARM_TOTAL arm=candidate attention_steady_n=10 attention_median_gpu_ms_per_pass=35.297547 attention_mean_gpu_ms_per_pass=36.7742514

READ_OCCUPANCY_BINDING=NOT_EVALUABLE_CONTROL_RULE
READ_OCCUPANCY_NOT_BINDING=NOT_EVALUABLE_CONTROL_RULE
READ_CURRENT_OCCUPANCY=NOT_FIRED
READ_ANY_LOGITS_DIGEST_MOVE=NOT_FIRED_CONTROL_RULE
SEMANTICS_QUESTION_FOR_OPERATOR=False SPEED_CLAIM=NONE PERCENTAGE=NONE WALL_SENTENCE=NONE
ERRORS=[]
No PR merge, decode, answer-key, precision, anchor, or vLLM claim.
