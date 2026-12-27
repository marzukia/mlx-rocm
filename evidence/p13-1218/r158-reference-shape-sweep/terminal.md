# R158 reference shape sweep

STATUS: PARTITION; CLOUDY_RULING_ACCEPTED_THE_SHAPE_UNIFORM_READING. BUILD=false. PRODUCT_CHANGE=NONE. VLLM=UNTOUCHED. PR=NONE. MERGE=NONE.
PRIMARY_EVIDENCE: attempt2/terminal.md and attempt2/analysis.json contain the preserved per-length measurements and all three passing coverage gates.
CLOUDY_RULING: the reference attention rate rises with prompt length, so the campaign does not split by length. The funding basis is ordinary causal-attention scaling, not a shape cliff.
LENGTH 489: reference_attention_tflop_per_s=12.95549519587303; Cloudy rounded=12.96; coverage=0.9132241265263794.
LENGTH 978: reference_attention_tflop_per_s=19.404344635044886; Cloudy rounded=19.40; coverage=0.9201714774596759.
LENGTH 1467: reference_attention_tflop_per_s=23.550502267601114; Cloudy rounded=23.55; coverage=0.9284424253762251.
RATE_SPREAD max_min_rate_ratio=1.8178002393226251; Cloudy rounded=1.82. The graded-length target is 19.40 TFLOP/s against Cloudy’s supplied measured 5.38 TFLOP/s.
R152_DENOMINATOR_CAVEATS: every llama32 figure taken from R152 carries prompt_n_match=false (1021 versus expected 1022) and regenerated_analysis=true; see evidence/p13-1218/r152-reference/bank-note.md.
RECORD_ITEMS: the R154, R155, and R156 changelog rows are added with their attempt stamps; the two quoted reference headers are vendored with digests under evidence/p13-1218/reference-source/; this top-level terminal is the required R158 pointer; the R152 caveats are carried beside the affected figures.
SCOPE: no build, no product-source change, no PR, no merge, no vLLM operation, and no anchor change.
