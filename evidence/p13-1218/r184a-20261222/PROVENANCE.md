# R184a provenance

REQUESTED_BASE=eefc61b38de374eacc27fd149ab2b2ead58bbd0a
EXECUTION_BASE=438fcf24eadeacc5a7970e92e9e08f02e6ded252
WHEEL_MD5=a88cdbbfe172c16a45470531e94c22ef
GGUF_SHA256=26188c6050d525376a88b04514c236c5e28a36730f1e936f2a00314212b7ba42
GGUF_MD5=638ab78d9a60d636c768b0f0dbf9dcf7
PROMPT_SHA256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da
PROFILER_PATH=<MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3
PROFILER_MD5=132cb6a860aa84f0457251da97f6aa73
GPU_LOCK=<HOME>/gpu.lock.1 LOCK_ACQUIRED=true
ENV HOME=/var/tmp TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp PYTHONDONTWRITEBYTECODE=1

The reference vehicle is llama.cpp build-rocm. The reference server uses parallel=1, batch-size=1024, and ubatch-size=1024 so the 978-token prompt is one physical batch. Our timed probe evaluates the same 978 ids with a prompt cache and does not evaluate the output logits in the timed region. The untimed output gate remains separate.

Personal identifiers are scrubbed in file content and evidence paths only. Git authorship is not rewritten. No vLLM operation is performed.
