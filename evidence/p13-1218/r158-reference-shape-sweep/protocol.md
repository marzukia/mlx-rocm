# R158 protocol

PROMPTS: the 978-token banked ID list is the source. The 489-token prompt is its prefix. The 1467-token prompt is the 978-token list followed by its first 489 tokens. Every prompt JSON records its exact length and SHA-256 of the space-joined IDs. The server receives IDs directly with max_tokens=1, cache_prompt=false, ignore_eos=true, temperature=0, and stream=false.

PROVENANCE: use the banked llama-server and Phi-4-mini Q8_0 GGUF with -ngl 99 -t 8. The expected server MD5 is 3c1f5c632b780f3ec521526ed8a96f6b and the expected GGUF MD5 is 638ab78d9a60d636c768b0f0dbf9dcf7. The profiler is the banked rocprofv3 with MD5 132cb6a860aa84f0457251da97f6aa73.

GATES: each run has ten records, with the first record warmup and nine steady records. A run has exactly one kernel trace CSV. Coverage is summed kernel duration divided by HTTP wall time. Both aggregate coverage and every steady-rep coverage must be in 0.85-1.0. A failed gate stops the sweep before the next length.

RATE_MODEL: the banked Cloudy arithmetic uses 31 launches, 24 heads, and head_dim 128. Attention work is 2 * 24 * 128 * prompt_n^2 * 31 FLOPs. TFLOP/s is that work divided by the measured attention kernel milliseconds per pass. This is a model normalization, not a new FLOP counter.

READS: for rates r489, r978, and r1467, compute the median rate and the maximum absolute relative deviation from that median. Read (a) passes when that deviation is at most 0.20. Compute max_rate/min_rate for read (b); it passes when the ratio is greater than 2.0. Read (c) is an instrument finding whenever any coverage gate fails. No shape sentence is published when read (c) fires.

SCOPE: no build, no product-source change, no PR, no merge, no vLLM operation, and no anchor change. Each length has a distinct non-empty-output guard and prints its output directory before starting.
