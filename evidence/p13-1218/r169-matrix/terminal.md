# R169 terminal

STATUS: R169_GATE2_EXACTNESS_FAIL; PROFILE_RC=0; WALL_RC=1; WALL_GATE3=NOT_RUN.
PROVENANCE: final_wheel=6d62ff1530780f4c4282474c770036a9; source_head=728c64d306b1d0fdf1c3052c3ab93b49f74070a2; no percentages published here.
BUILD ATTEMPT 1: status=BUILD_FAILED build_rc=1 elapsed_s=12 wheel_md5=None first_compiler_error=         <HOME>/r162-window/mlx/backend/rocm/quantized/qmm.hip:4220:13: error: no matching constructor for initialization of 'array'
BUILD ATTEMPT 2: status=BUILD_DONE build_rc=0 elapsed_s=57 wheel_md5=6d62ff1530780f4c4282474c770036a9 first_compiler_error=None
BUILD ATTEMPT 3: status=BUILD_DONE build_rc=0 elapsed_s=27 wheel_md5=6d62ff1530780f4c4282474c770036a9 first_compiler_error=None
PROFILE: elapsed_s=88 trace_csv_count=0 mechanism=NOT_PROVEN staging=NOT_MEASURED dense_Cijk=NOT_MEASURED
EXACTNESS FAIL: expected_stream=3cb65cad26f0a517 control_stream=3cb65cad26f0a517 candidate_stream=3cb65cad26f0a517 expected_logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 control_logits=a4610e96484f84e87df6496c490e4719617e9577949d53b6532dc0a827bdb6ee candidate_logits=a4610e96484f84e87df6496c490e4719617e9577949d53b6532dc0a827bdb6ee
WALL: elapsed_s=10 gate1=PASS gate2=FAIL gate3=NOT_RUN
READ: stopped at the first measured failure; no paired wall run and no funding verdict; output-dir refusal enforced by the launchers.
