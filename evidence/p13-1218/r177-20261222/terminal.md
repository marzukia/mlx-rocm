R177-STATUS=INSTRUMENT_FINDING
PARTITION_PUBLISHED=false
WIN_CLAIM=NONE
READ_C=RESTORED CARD=FROZEN CARD_RUN=NOT_RUN DECODE=FROZEN BUILD=NOT_RUN
REFERENCE_ANALYZER rc=2 status=INSTRUMENT_FINDING unchanged_trace=true unchanged_raw=true
RESCALE_FACTOR=0.6536
BUCKET function=matrix after_reference_ms=62.203942 after_ours_ms=89.821414 after_excess_ms=27.617472 rescale_factor=0.6536 graded_ruler_excess_ms=18.050780
BUCKET function=attention after_reference_ms=9.433537 after_ours_ms=34.871986 after_excess_ms=25.438449 rescale_factor=0.6536 graded_ruler_excess_ms=16.626570
BUCKET function=small-op after_reference_ms=15.020248 after_ours_ms=15.036860 after_excess_ms=0.016612 rescale_factor=0.6536 graded_ruler_excess_ms=0.010858
BUCKET function=total after_reference_ms=86.657727 after_ours_ms=139.730260 after_excess_ms=53.072533 rescale_factor=0.6536 graded_ruler_excess_ms=34.688208
ATTENTION model_layers=32 fused_per_steady_pass=31 vector_per_steady_pass=64 reps=1,2,3,4,5,6,7,8,9
MISSING_LAYER layer=31 status=NOT_RUN_CACHE_ONLY_PRUNED cost_s=0.0 file_line=/tmp/r177-model/mlx_lm_generate.py:452-461
PACKAGE version=0.32.2 installed_path=<HOME>/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx_lm/generate.py generate_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 modeling_phi3_md5=9a7b2286e751066858ac8562458f14c1 tree_match=NONE_AT_BASE
NO_WIN_CLAIM=true
