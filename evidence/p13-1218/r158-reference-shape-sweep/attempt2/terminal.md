# R158 reference shape sweep

STATUS: PARTITION; PARTITION_PUBLISHED=true; BUILD=false; PRODUCT_CHANGE=NONE; VLLM=UNTOUCHED; PR=NONE; MERGE=NONE.
ACTUAL_ELAPSED_S=27
LENGTH 489: coverage=0.9132241265263794 attention_ms_per_pass=3.5154150000000004 attention_launches_per_pass=32 attention_ms_per_launch=0.10985671875000001 attention_ms_per_layer=0.10985671875000001 attention_tflop_per_s=12.95549519587303 prompt_tok_s=10531.8552176518
LENGTH 978: coverage=0.9201714774596759 attention_ms_per_pass=9.388400999999998 attention_launches_per_pass=64 attention_ms_per_launch=0.14669376562499997 attention_ms_per_layer=0.29338753124999994 attention_tflop_per_s=19.404344635044886 prompt_tok_s=10467.423310510783
LENGTH 1467: coverage=0.9284424253762251 attention_ms_per_pass=17.404957000000007 attention_launches_per_pass=96 attention_ms_per_launch=0.18130163541666675 attention_ms_per_layer=0.5439049062500002 attention_tflop_per_s=23.550502267601114 prompt_tok_s=10490.106052512949
READ_A {"max_relative_deviation_from_median": 0.3323404918053775, "met": false, "threshold": 0.2}
READ_B {"max_min_rate_ratio": 1.8178002393226251, "met": false, "threshold": 2.0}
READ_C {"arms": [], "reason": "all_coverage_gates_passed", "status": "PASS"}
OUTCOME {"build_funded": false, "label": "INDETERMINATE"}
SCOPE: no build, no product-source change, no PR, no merge, no vLLM operation, and no anchor change.
