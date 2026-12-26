# FIXBRIEF deviant-output terminal

START engine_diff=5708a002..a6840962 scoped_code_lines=0 changed_files=allocator.cpp,event.hip,flash_attention_wmma.hip,qmm.hip all_changed_lines=comments harness_diff=false working_tree=5708a002 clean board_wheel=7561f76800808802b65e8e639e4d7b42 rejected_engine_candidate=9aa69f67 candidate_file=scaled_dot_product_attention.cpp candidate_wheel=028a96645b60473f39b26f1cbbaf6aeb accepted_fix_files=r454_g10_probe.py+r454_g11_probe.py bound_s=900 build_rc=0 probe_rc=0

## Engine proof

- The scoped main diff changes four ROCm files by 10 insertions and 10 deletions; every changed line is a comment and harness has no diff.
- The measured board working tree is clean at 5708a002 and its wheel is 7561f76800808802b65e8e639e4d7b42, matching the published generation wheel.
- No engine code line changed on main after the board wheel in the requested mlx/ or harness/ scope; the deviation exists on the board wheel.
- The rejected engine candidate 9aa69f67 changes scaled_dot_product_attention.cpp and builds wheel 028a96645b60473f39b26f1cbbaf6aeb; that wheel contains the candidate and the board wheel does not.

## Accepted minimal fix

- FAST prefill in evidence/p13-1218/r454-g10/scripts/r454_g10_probe.py and evidence/p13-1218/r454-g11/scripts/r454_g11_probe.py now processes ids[:-1], evaluates the cache, and processes the final token separately, matching generate_step.
- The decode loops, engine wheel, answer key, board rows, chart, anchors, PRs, merges, deploys, and vLLM are unchanged; this is not a shared per-step path change.

## Measured acceptance

- gemma-4-e4b: repeats=2 stream_match=true bit_identical=true graded_pin=True original_fast_logits=0b3fb140d5bd14856cf25535a8628a582214a3d64f522be8537fc6a545bc030e fixed_fast_logits=5a107b789bb1e6e8b670d0a0fcc6b126dac5414e9bcc86b1b6532db3ee5f6e73 digest_changed=true
- nemotron-e4b: repeats=2 stream_match=true bit_identical=true graded_pin=True original_fast_logits=46684db5a98c0ee8682a6d13dfe62c95bb149be063afd14942607a470b1666ab fixed_fast_logits=2f8936fee9b730627eec465b79e415be17d459476b380ff365402e4e292f7660 digest_changed=true
- qwen35-4b: repeats=2 stream_match=true bit_identical=true graded_pin=True original_fast_logits=055631c0e997a325400b12a062f39fc80938c185d570bd7a6341d10d46bb3e2d fixed_fast_logits=afc7059c55aee53c1eddc150b5171b866151c248e56740ce7c4ecfc6bb3e9582 digest_changed=true
- llama32-3b: repeats=2 stream_match=true bit_identical=true graded_pin=True original_fast_logits=c6a1687c240b3209fea36d743e8d0235103fb8594e3224b3669cc1e8a9e4a428 fixed_fast_logits=520d9c34bf3ca33ddf85757eaf4dfe49b9d64e1ae68cc776111aa2e466eef2c7 digest_changed=true
- phi4-mini: graded_pin=true original_fast_pin=true fixed_fast_pin=true paths_match=true original_fast_logits=cac5152905424ee85bda1d39af1309bbf0fcc3cb39ff763d8f3b9d6dfa2b40b7 fixed_fast_logits=882c8af80a3a12b9f88bbf3c733961b92524b91baa2f63f0e49ee0d3f5517274 digest_changed=true
- mistral-7b: graded_pin=true original_fast_pin=true fixed_fast_pin=true paths_match=true original_fast_logits=c2d87c6200aa2403adcb3677e0fceb06d69b1c947138011d0188c8dbc0cecf0a fixed_fast_logits=d6465694d673ba5ea99602fa2346eb4f3463600d2d952302428c4929e9ca671b digest_changed=true
- llama31-8b: graded_pin=true original_fast_pin=true fixed_fast_pin=true paths_match=true original_fast_logits=ad8ac0896136c938caefbcb8255b6fe165c16990ea88b92de6cf02cd31a1794c fixed_fast_logits=97625d166ce74b239734bb1cd617be5fb97c7571c6048468e3a7ebf8cc28c169 digest_changed=true
- Gate 10 integration smoke: face=gemma-4-e4b tokens=128 direct_tokens=128 stream_match=true wheel=7561f76800808802b65e8e639e4d7b42
- Both edited probe files compile; the Gate 11 probe passes ruff format check. The Gate 10 file retains its pre-existing ruff format findings outside the edited hunk.

## C13 and disposition

- FAIL_C13 / EXACTNESS_BLOCKED: every face has a fast-path logits digest change; the answer key was not re-staged.
- The probe's NEAR_TIE_REFUTED label is retained as the cause-probe verdict; the FIXBRIEF acceptance result is the measured stream identity reported above.
- The rejected engine candidate is preserved separately and is not claimed as the fix.
