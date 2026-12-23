# R246 provenance

- Bank branch: `candidate/r242-repeat-control`; base tip `b77020d21d18cdaecc21b89a0de435e5f7dad264`.
- Brief and ruling source commit: `e00a63f7f93aebb1ac8513ab4c6f661ee12b2095`.
- Reference server: `<HOME>/llama.cpp/build-rocm/bin/llama-server`; md5 `3c1f5c632b780f3ec521526ed8a96f6b`.
- Reference GGUF: `<HOME>/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf`; md5 `638ab78d9a60d636c768b0f0dbf9dcf7`.
- Control source: `<HOME>/r72-pr-control-20261222`; head `ff7bb2589018cc079e375d65d5d44e89dc19fffc`; clean before the dry run.
- Control library: `<HOME>/r72-pr-target-20261221/mlx/lib/libmlx.so`; md5 `637ff91e27b1ed966bec41335bd6e674`.
- Window A driver: `<HOME>/r40r-denominator-board-20261222-attempt3/scripts/r115_probe.py`; md5 `827fc065c4d507d7549af16a45b98846`.
- Attempt 1 stopped at O after an allocation error at rep 13; its artifacts are preserved under `attempt1/`.
- Attempt 2 used the one allowed correction round and preserved artifacts under `attempt2/`.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.
