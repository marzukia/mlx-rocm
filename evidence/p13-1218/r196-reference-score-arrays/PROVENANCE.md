# R196 provenance

RECORD_BRANCH=candidate/r116-retile
BASE_RECORD=08c33163e625dcc743c2398402509dedce91e480
RULING=evidence/p13-1218/r195-dtype-exactness/RULING-4272.md
VEHICLE=reference_llama_server
SERVER_MD5=3c1f5c632b780f3ec521526ed8a96f6b
GGUF_MD5=638ab78d9a60d636c768b0f0dbf9dcf7
PROMPT_ID_SEQUENCE_SHA256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da
PROMPT_TOKENS=978
RUN_ORDER=A1,B1,A2,B2
REQUEST_SHAPE=max_tokens=1; stream=false; ignore_eos=true; temperature=0; cache_prompt=false; n_probs=200064; post_sampling_probs=false; endpoint=/completions
ARRAY_DERIVATION=raw response JSON numeric lexemes aligned by ascending token id; float64 arrays independently re-extracted and checked against scores.npy
RAW_RESPONSE_RULE=response.json bytes copied unchanged; metadata and server logs scrubbed with original digests in scrub-manifest.json
ATTEMPT_1=status=INCOMPLETE; error=score count 1 != 200064; elapsed_s=7.434157371520996
ATTEMPT_2=status=INCOMPLETE; error=score count 1 != 200064; elapsed_s_including_prior=14.895692110061646
ATTEMPT_3=status=COMPLETE; runs=4/4; attempt_elapsed_s=11.9434974193573; total_elapsed_s=26.839189529418945
BUILD=NOT_RUN
GPU_RUN=REFERENCE_ONLY
DECODE=FROZEN
PR=NONE
MERGE=NONE
ANCHOR=UNCHANGED
VLLM=UNTOUCHED
SPEED_SENTENCE=NONE

Git authorship is not rewritten. The analyzer reads only the banked raw responses, requests, metadata, logs, and arrays.
