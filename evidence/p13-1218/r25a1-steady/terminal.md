# ROUND 25 terminal

Provenance: tool_md5=089d2d9796790ffe35c9996b1dce3b2a; analyze_md5=76747093f2e0f1947fcc90a549935e2a; flagfile_md5=d671a0cee1edbd6e3c4f79e594760ac2; wheel_so_md5=7f741814096164ab1883328c11882965; prompt_md5=ebcf931fa66a1a86b4c1e444d4fd968c. Configuration overrides=none.
Machine time: start=08:37:03; done=08:37:18; seconds=15.
ARM L=32 median_ms=154.413 steady_median_ms=151.242 spread_ms=616.776 readback_layers=32 loaded_config_layers=32 parameter_count=1079024640 evictions=[0, 0, 0, 0, 0] stream_stable=True gate_match=True valid=True.
ARM_REPS L=32 walls_ms=[764.2116870265454, 157.29764685966074, 148.07171397842467, 147.43518992327154, 154.4127450324595].
ARM L=16 median_ms=78.542 steady_median_ms=78.279 spread_ms=707.812 readback_layers=16 loaded_config_layers=16 parameter_count=625941504 evictions=[0, 0, 0, 0, 0] stream_stable=True gate_match=None valid=True.
ARM_REPS L=16 walls_ms=[785.5403639841825, 78.01702595315874, 77.7285611256957, 78.54194100946188, 79.86484305001795].
ARM L=8 median_ms=42.144 steady_median_ms=42.071 spread_ms=746.380 readback_layers=8 loaded_config_layers=8 parameter_count=399399936 evictions=[0, 0, 0, 0, 0] stream_stable=True gate_match=None valid=True.
ARM_REPS L=8 walls_ms=[788.3607218973339, 42.143842205405235, 43.189160991460085, 41.99761711061001, 41.98058298788965].
ARM L=1 median_ms=11.203 steady_median_ms=10.508 spread_ms=778.885 readback_layers=1 loaded_config_layers=1 parameter_count=201176064 evictions=[0, 0, 0, 0, 0] stream_stable=True gate_match=None valid=True.
ARM_REPS L=1 walls_ms=[784.4202138949186, 15.812706900760531, 11.20254211127758, 5.535386968404055, 9.812662145122886].
L32_REPRODUCTION: accepted_ms=154.119 floor_ms=20.26 reproduction=True.
FIT: status=FIT; a_ms=5.811665; b_ms_per_layer=4.541287; slope_se=0.008562; relative_se=0.001885; monotonic=True; read=PER_LAYER_TARGET; depth_32_work_ms=145.321198; eighty_line_gap_ms=26.9; uncertainty_method=OLS on arm medians; centered denominator; df=n-2.
ALL_FIVE_CROSSCHECK: status=REJECTED; a_ms=5.602865; b_ms_per_layer=4.629642; slope_se=4.091598; relative_se=0.883783; accepted=False; reason=SLOPE_UNCERTAINTY_GT_5_PERCENT; uncertainty_method=20 raw walls around the all-rep median-fit line; uncentered sum(x^2); df=18.
No percentage against the anchor is reported. No PR, no battery, no mistral re-run, and no answer-key rows.
