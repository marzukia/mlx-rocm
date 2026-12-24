# R305 pin-prompt reference — attempt 1

RULING-4447 zero-card digest check

START=2026-12-24T11:24:06Z

Command: `sha256sum harness/battery/identity_prompt.txt`
Output: `d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc  harness/battery/identity_prompt.txt`

Command: Python comparison of the prompt-file SHA-256 with `evidence/p13-1218/r296-reference-run/attempt2/comparison-inputs/stored_answer.json` field `prompt_sha`.
Output:
```
prompt_file_sha256=d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc
stored_prompt_sha=d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc
digest_match=True
stored_answer_file_sha256=f6e9dc396bbce3bf01bb1808183c06350630dac4f2ded85b2538afad2258b8d2
stored_tokens_field_count=512
stored_prompt_tokens_metadata=1005
```

RULING-4447 result: PASS. The repo identity prompt file and the stored prompt SHA are identical. The stored-answer file itself has SHA-256 `f6e9dc396bbce3bf01bb1808183c06350630dac4f2ded85b2538afad2258b8d2`; its `tokens` field is the 512-token generated answer, not the 1005 prompt ids. The 1005 raw ids were preserved from the R296 dry prompt as `prompt-ids.json`; their graded prompt digest is `c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6`.

DONE=2026-12-24T11:24:06Z
GPU=NOT_STARTED_PENDING_LOCK
