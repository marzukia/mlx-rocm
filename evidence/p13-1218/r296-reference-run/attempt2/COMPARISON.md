# R296 authorized-retry comparison

command=<HOME>/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python comparison-inputs/r296_compare.py result.json comparison-inputs/candidate_qwen35.json comparison-inputs/stored_answer.json <HOME>/models/Qwen3.5-4B-4bit comparison.json
output=comparison.json

READ=REFERENCE_MATCHES_OURS; operator_anchor_act=REQUIRED; token_count_basis=AGREE_1005.
The reference, candidate, and stored-answer prompt counts are all 1005. The reference first eight token IDs and decoded prefix match the candidate output; they do not match the stored answer. The candidate bank contains the first eight tokens, so this is a first-eight/decoded-prefix identity result, not a claim about an unbanked full candidate stream.

reference_first8=[90700, 8340, 25, 271, 16, 13, 220, 2972]
candidate_first8=[90700, 8340, 25, 271, 16, 13, 220, 2972]
stored_first8=[8160, 579, 264, 7047, 1817, 421, 11177, 310]
reference_decoded_prefix="Thinking Process:\n\n1.  **"
stored_decoded_prefix="Here's a thinking process that leads to"
