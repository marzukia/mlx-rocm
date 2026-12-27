# R143 reference-vehicle terminal

ANCHOR_GATE status=FAIL prompt_n=978 steady_n=9 median_prompt_ms=90.545 tok_s=10801.259042465072 expected_tok_s=9609.1 tolerance=0.05
STATUS: ANCHOR_GATE_FAIL; PARTITION_PUBLISHED=false.
CONTAMINATION label=NOT_EVALUATED threshold_movement_ratio=0.03
UNTOUCHED_KERNEL_ROWS=0 CONTAMINATED_ROWS=0
DIGEST anchor_expected_tok_s=9609.1 anchor_json_md5=45629493515e0d0be94311dddce3e37f anchor_tolerance=0.05 command_txt_md5=519c8a749397992bfe4a72f2e8654f56 gguf_md5=638ab78d9a60d636c768b0f0dbf9dcf7 profiler_md5=132cb6a860aa84f0457251da97f6aa73 prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da provenance_env_md5=3e455fb6e62bb0a56bb18f74437bcab0 reference_unprofiled_json_md5=a4c3931240a46ada17e1d726e76a04f9 request_form=prompt_only_max_tokens_1 server_md5=3c1f5c632b780f3ec521526ed8a96f6b
COMMAND mode=unprofiled command=<HOME>/llama.cpp/build-rocm/bin/llama-server -m <HOME>/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf -ngl 99 -t 8 --port 59993 -v
COMMAND mode=unprofiled command=/usr/bin/python3 <HOME>/r143-window/evidence/p13-1218/r143-reference/scripts/r143_client.py http://127.0.0.1:59993 <HOME>/r143-reference-attempt2/raw/reference-unprofiled.json 10 <HOME>/r143-reference-attempt2/phi4-prompt.json
SCOPE build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE.
