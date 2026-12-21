R168-BUILD-START iso=2026-12-21T05:28:58Z head=302af976edfd968fb74879b793f2ef7651f8d93a
R168-WHEEL-MD5 md5=d673edeaeae294fa9144e516dd30063d
R168-START iso=2026-12-21T05:30:37Z cap_s=480 wheel_md5=d673edeaeae294fa9144e516dd30063d head=302af976edfd968fb74879b793f2ef7651f8d93a reps=10 cold_excluded=1
R168-ARM-START label=gate-control face=phi4-mini venv=<HOME>/r168-build/venv wheel_md5=d673edeaeae294fa9144e516dd30063d flag=MLX_ROCM_R159 value=0 dynamic_smem_required=true reps=1 output_gate=1 timeout_s=90
R168-ARM-DONE label=gate-control rc=0
R168-ARM-START label=gate-candidate face=phi4-mini venv=<HOME>/r168-build/venv wheel_md5=d673edeaeae294fa9144e516dd30063d flag=MLX_ROCM_R159 value=1 dynamic_smem_required=true reps=1 output_gate=1 timeout_s=90
R168-ARM-DONE label=gate-candidate rc=0
R168-GATE1-PASS dynamic_smem=16384 blocks_per_CU=4
R168-GATE2-PASS stream=3cb65cad26f0a517 logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4
R168-ARM-START label=round1-control face=phi4-mini venv=<HOME>/r168-build/venv wheel_md5=d673edeaeae294fa9144e516dd30063d flag=MLX_ROCM_R159 value=0 dynamic_smem_required=true reps=10 output_gate=0 timeout_s=90
R168-ARM-DONE label=round1-control rc=0
R168-ARM-START label=round1-candidate face=phi4-mini venv=<HOME>/r168-build/venv wheel_md5=d673edeaeae294fa9144e516dd30063d flag=MLX_ROCM_R159 value=1 dynamic_smem_required=true reps=10 output_gate=0 timeout_s=90
R168-ARM-DONE label=round1-candidate rc=0
R168-ARM-START label=round2-candidate face=phi4-mini venv=<HOME>/r168-build/venv wheel_md5=d673edeaeae294fa9144e516dd30063d flag=MLX_ROCM_R159 value=1 dynamic_smem_required=true reps=10 output_gate=0 timeout_s=90
R168-ARM-DONE label=round2-candidate rc=0
R168-ARM-START label=round2-control face=phi4-mini venv=<HOME>/r168-build/venv wheel_md5=d673edeaeae294fa9144e516dd30063d flag=MLX_ROCM_R159 value=0 dynamic_smem_required=true reps=10 output_gate=0 timeout_s=90
R168-ARM-DONE label=round2-control rc=0
R168-SESSION-DONE iso=2026-12-21T05:31:06Z elapsed_s=29 rc=0 failed=0 cap_stopped=0 gate1=PASS gate2=PASS gate3=RUN
