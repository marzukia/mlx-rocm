# R79 register-state attention terminal

STATUS: R79_GATE_PASS.
SHAPE: status=SHAPE_PASS matched_median_ms=199.16664448101074 pooled_median_ms=155.35797248594463 band_ms=152.4-157.8
SESSION_CONFLICT: R79-SESSION-DONE 2026-12-20T07:38:24Z gate_stop=1 reason=SHAPE_NON_GRADED elapsed_s=220; candidate-only resume at 2026-12-20T07:38:49Z; final R79_GATE_PASS wall_scored=True does not erase the stop line.
SHAPE_TWO_STATISTICS: pooled_median_ms=155.35797248594463 is inside 152.4-157.8; matched_median_ms=199.16664448101074 is outside the band; spread_ms=120.36566704045981.
ARM board_process1 rc=0 wheel_md5=7f741814096164ab1883328c11882965 repo_head=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5 identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': 'db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4'} errors=[]
ARM board_process2 rc=0 wheel_md5=7f741814096164ab1883328c11882965 repo_head=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5 identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': 'db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4'} errors=[]
ARM candidate_process1 rc=0 wheel_md5=6f67866e9dd1345dddc0412b82afd469 repo_head=ad68af9ff436161a419f2438e5823c3e5a9dc344 identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': 'db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4'} errors=[]
ARM candidate_process2 rc=0 wheel_md5=6f67866e9dd1345dddc0412b82afd469 repo_head=ad68af9ff436161a419f2438e5823c3e5a9dc344 identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': 'db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4'} errors=[]
WALL board matched_positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] position_means_ms=[155.80981760285795, 150.11577843688428, 236.73073016107082, 151.42213157378137, 227.21957857720554, 268.4325559530407, 199.16664448101074, 212.2596319532022, 148.0668889125809] matched_median_ms=199.16664448101074 pooled_median_ms=155.35797248594463 spread_ms=120.36566704045981 steady_n=18
WALL candidate matched_positions=[1, 2, 3, 4, 5, 6, 7, 8, 9] position_means_ms=[150.0440879026428, 152.2757769562304, 144.5923715364188, 146.54684637207538, 149.4378849165514, 181.15304096136242, 150.57942597195506, 148.72013637796044, 149.55748710781336] matched_median_ms=149.55748710781336 pooled_median_ms=149.16920044925064 spread_ms=36.560669424943626 steady_n=18
LAYOUT process1 {'dynamic_smem': 32768, 'local_shared_bytes': 32768, 'per_workgroup_scratch_bytes': 16384, 'global_scratch_bytes': 6291456, 'state_lds_bytes': 0}
LAYOUT process2 {'dynamic_smem': 32768, 'local_shared_bytes': 32768, 'per_workgroup_scratch_bytes': 16384, 'global_scratch_bytes': 6291456, 'state_lds_bytes': 0}

WALL_SCORED=True
No percentage. No decode, PR, merge, answer-key, precision, anchor, or vLLM claim.
