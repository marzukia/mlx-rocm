R169-BUILD-START iso=2026-12-21T05:48:23Z head=728c64d306b1d0fdf1c3052c3ab93b49f74070a2
R169-WHEEL-MD5 md5=6d62ff1530780f4c4282474c770036a9
R169W-START iso=2026-12-21T05:50:44Z cap_s=90 wheel_md5=6d62ff1530780f4c4282474c770036a9 head=728c64d306b1d0fdf1c3052c3ab93b49f74070a2 reps=10 cold_excluded=1
R169W-ARM-START label=gate-control face=phi4-mini venv=<HOME>/r169-build-final/venv wheel_md5=6d62ff1530780f4c4282474c770036a9 flag=MLX_ROCM_R159 value=0 dynamic_smem_required=true reps=1 output_gate=1 timeout_s=90
R169W-ARM-DONE label=gate-control rc=0
R169W-ARM-START label=gate-candidate face=phi4-mini venv=<HOME>/r169-build-final/venv wheel_md5=6d62ff1530780f4c4282474c770036a9 flag=MLX_ROCM_R159 value=1 dynamic_smem_required=true reps=1 output_gate=1 timeout_s=85
R169W-ARM-DONE label=gate-candidate rc=0
R169W-GATE1-PASS dynamic_smem=16384 blocks_per_CU=4
R169W-GATE2-FAIL control_stream=3cb65cad26f0a517 candidate_stream=3cb65cad26f0a517 control_logits=a4610e96484f84e87df6496c490e4719617e9577949d53b6532dc0a827bdb6ee candidate_logits=a4610e96484f84e87df6496c490e4719617e9577949d53b6532dc0a827bdb6ee
R169W-SESSION-DONE iso=2026-12-21T05:50:54Z elapsed_s=10 rc=1 failed=1 cap_stopped=0 gate1=PASS gate2=FAIL gate3=NOT_RUN
