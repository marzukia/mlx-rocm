STATUS: R124_SWEEP_FAIL; IDENTITY_NOT_RUN; WALL_NOT_RUN.
CODE_HEAD=be75e0a26fa0d036a5c188467ae22f17a36f58e7
WHEEL_MD5=92d30c5aa731f1cd54611553350c25b8
BUILD_ELAPSED_S=19 BUILD_RC=0 LOAD_SMOKE_RC=0
SWEEP_ELAPSED_S=3 SWEEP_ARM_RC=0,0 CASES=11 BITWISE_PASS=3 BITWISE_FAIL=8
GATE: all 11 cases must be bitwise equal; identity and both paired wall sessions were not run.
CASE d128 bitwise_equal=false max_abs=0.425537109375 row=42 head=3 head_dim=113
CASE d32 bitwise_equal=true max_abs=0.0 row=0 head=0 head_dim=0
CASE d64 bitwise_equal=false max_abs=0.2998046875 row=54 head=11 head_dim=58
CASE d96 bitwise_equal=true max_abs=0.0 row=0 head=0 head_dim=0
CASE heads_grouped bitwise_equal=false max_abs=0.41064453125 row=48 head=3 head_dim=87
CASE heads_single bitwise_equal=false max_abs=0.34619140625 row=42 head=0 head_dim=116
CASE rows128 bitwise_equal=false max_abs=0.408203125 row=48 head=20 head_dim=2
CASE rows32 bitwise_equal=true max_abs=0.0 row=0 head=0 head_dim=0
CASE rows512 bitwise_equal=false max_abs=0.38623046875 row=42 head=22 head_dim=123
CASE rows64 bitwise_equal=false max_abs=0.4033203125 row=42 head=0 head_dim=113
CASE rows978 bitwise_equal=false max_abs=0.367431640625 row=48 head=18 head_dim=7
R124-SESSION-DONE failed=1 rc=1 reason=R124_SWEEP_BITWISE_GATE_FAIL card_minutes=0
