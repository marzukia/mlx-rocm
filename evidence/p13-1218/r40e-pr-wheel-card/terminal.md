# R40e PR-wheel terminal

STATUS: R40E_TERMINAL_BANKED_WITH_TWO_BOARD_WHEEL_MISMATCHES_AND_DRIVER_LOG_GAP.
SESSION: start=2026-12-21T15:17:23Z done=2026-12-21T15:23:39Z elapsed_s=376 cap_s=600 cap_stopped=0 rc=2 failed_field=3.
PROVENANCE: source_head=ff7bb2589018cc079e375d65d5d44e89dc19fffc wheel=637ff91e27b1ed966bec41335bd6e674 build_rc=0 rocm_symbol_count=45634.
METHOD: one fresh process per face per arm; MLX_ROCM_R159=1 for battery, clean-cache, and identity; FA_PROFILE absent for R40 arms; decode FROZEN; no percentages in this terminal.
LOGGING: driver_log_complete=False last_line=R40E-BATTERY-START round=2 face=phi4-mini elapsed_s=243 flag=MLX_ROCM_R159 value=1; per-stage artifacts remain authoritative.
RC_SUMMARY: nonzero=["results/r40e-a1-board.rc", "results/r40e-a4-board.rc"]; the two board arms failed wheel md5 mismatch; candidate and battery, clean-cache, and identity RCs are zero.
PHI4_CONTROL: {"board_arms": ["r40e-a1-board", "r40e-a4-board"], "candidate_arms": ["r40e-a2-candidate", "r40e-a3-candidate"], "note": "The paired phi4 control leg is void and must be re-run; candidate arms are not silently promoted to a control.", "required_action": "RERUN_CONTROL_LEG_IN_R40F", "status": "VOID_BOARD_WHEEL_MISMATCH"}
RECORD_CORRECTION: flat 200 ms screen replaced by per-arm steady median plus three times steady population standard deviation; cold reps are separate; DONE line is mandatory on every exit path.

## Battery and clean-cache arms

ARM battery-1:gemma-4-e4b: rc=0 valid=True complete=True steady_n=9 median_ms=183.78832703456283 spread_ms=2.0745990332216024 prompt_tokens=982 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-1:gemma-4-e4b: 0:1050.0743559096009:0/0/0:CHURNED,1:185.29796693474054:0/0/0:CHURNED,2:184.3491499312222:0/0/0:CHURNED,3:185.1677899248898:0/0/0:CHURNED,4:184.18671190738678:0/0/0:CHURNED,5:183.54646093212068:0/0/0:CHURNED,6:183.38148901239038:0/0/0:CHURNED,7:183.78832703456283:0/0/0:CHURNED,8:183.22336790151894:0/0/0:CHURNED,9:183.71869693510234:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-1:gemma-4-e4b: threshold_ms=185.9030781019933 scatter_ms=0.7049170224768215 values=NONE
COLD_REPS battery-1:gemma-4-e4b: rep=0:position=1:wall_ms=1050.0743559096009
PINS battery-1:gemma-4-e4b: observed_8token=[100, 45518, 107, 8291, 236789, 236751, 496, 2731] accepted_idfull_match=True accepted_id128_match=True prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=983936ba9bae06ec logits=60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe
FINAL_COUNTERS battery-1:gemma-4-e4b: qmm=null allocator={"active_cache_peak": "14515649576", "cache_reclaimed_bytes": "13084160", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-1:llama31-8b: rc=0 valid=True complete=True steady_n=9 median_ms=243.4881068766117 spread_ms=13.219210784882307 prompt_tokens=1022 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-1:llama31-8b: 0:1071.425594156608:0/138/138:CHURNED,1:252.49938177876174:0/0/0:CHURNED,2:246.0243790410459:0/0/0:CHURNED,3:239.28017099387944:0/0/0:CHURNED,4:243.4881068766117:0/0/0:CHURNED,5:243.0027991067618:0/0/0:CHURNED,6:244.3656490650028:0/0/0:CHURNED,7:242.9200541228056:0/0/0:CHURNED,8:243.34551580250263:0/0/0:CHURNED,9:243.5089370701462:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-1:llama31-8b: threshold_ms=253.54700872569433 scatter_ms=3.3529672830275397 values=NONE
COLD_REPS battery-1:llama31-8b: rep=0:position=1:wall_ms=1071.425594156608
PINS battery-1:llama31-8b: observed_8token=[2028, 21765, 374, 264, 76534, 323, 53944, 75033] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=96a3c4857b25f1d2 logits=61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5
FINAL_COUNTERS battery-1:llama31-8b: qmm={"cache_bytes_peak": "8489271296", "effective_cap": "8489271296", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "0", "insert_bytes": "8489271296", "inserts": "138", "lru_evict_bytes": "8489271296", "lru_evictions": "138", "max_bytes_effective": "3052404736", "packed_read_tiles": "18847744", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "117440512", "scratch_pool_bytes": "117440512", "scratch_uses": "2495", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "14530352576", "cache_reclaimed_bytes": "900107160", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-1:llama32-3b: rc=0 valid=True complete=True steady_n=9 median_ms=123.18112002685666 spread_ms=8.170591201633215 prompt_tokens=1021 pin=PROMPT_IDENTITY_DEFECT_RETRY
ROUTES battery-1:llama32-3b: 0:878.1069919932634:0/191/0:CHURNED,1:115.98993395455182:191/0/0:CHURNED,2:117.10634687915444:191/0/0:CHURNED,3:120.7174260634929:191/0/0:CHURNED,4:122.781652957201:191/0/0:CHURNED,5:123.69449203833938:191/0/0:CHURNED,6:124.16052515618503:191/0/0:CHURNED,7:123.18112002685666:191/0/0:CHURNED,8:123.23601404204965:191/0/0:CHURNED,9:124.01334592141211:191/0/0:CHURNED
RELATIVE_OUTLIERS battery-1:llama32-3b: threshold_ms=131.88509701246144 scatter_ms=2.9013256618682606 values=NONE
COLD_REPS battery-1:llama32-3b: rep=0:position=1:wall_ms=878.1069919932634
PINS battery-1:llama32-3b: observed_8token=[2028, 21765, 374, 264, 6366, 323, 3721, 511] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=False regression_label=PROMPT_IDENTITY_DEFECT_RETRY output_count=8 stream=203d43225919e3bd logits=11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369
FINAL_COUNTERS battery-1:llama32-3b: qmm={"cache_bytes_peak": "7411335168", "effective_cap": "7411335168", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "1910", "insert_bytes": "8669626368", "inserts": "303", "lru_evict_bytes": "8669626368", "lru_evictions": "303", "max_bytes_effective": "3710910464", "packed_read_tiles": "294912", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "50331648", "scratch_pool_bytes": "50331648", "scratch_uses": "84", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "13392373600", "cache_reclaimed_bytes": "0", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-1:mistral-7b: rc=0 valid=True complete=True steady_n=9 median_ms=259.6080710645765 spread_ms=8.990494068711996 prompt_tokens=1079 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-1:mistral-7b: 0:1065.1927629951388:0/138/138:CHURNED,1:267.64977793209255:0/0/0:CHURNED,2:261.14856684580445:0/0/0:CHURNED,3:259.40366298891604:0/0/0:CHURNED,4:259.8176980391145:0/0/0:CHURNED,5:259.7197010181844:0/0/0:CHURNED,6:259.6080710645765:0/0/0:CHURNED,7:259.0268098283559:0/0/0:CHURNED,8:258.65928386338055:0/0/0:CHURNED,9:258.9385930914432:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-1:mistral-7b: threshold_ms=267.518660043679 scatter_ms=2.6368629930341747 values=rep=1:position=2:wall_ms=267.64977793209255:cold=False
COLD_REPS battery-1:mistral-7b: rep=0:position=1:wall_ms=1065.1927629951388
PINS battery-1:mistral-7b: observed_8token=[1619, 13048, 27856, 5054, 2006, 1040, 20602, 1072] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=1f9c64a3064d39df logits=99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64
FINAL_COUNTERS battery-1:mistral-7b: qmm={"cache_bytes_peak": "8489271296", "effective_cap": "8489271296", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "0", "insert_bytes": "8489271296", "inserts": "138", "lru_evict_bytes": "8489271296", "lru_evictions": "138", "max_bytes_effective": "3165126656", "packed_read_tiles": "18847744", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "117440512", "scratch_pool_bytes": "117440512", "scratch_uses": "2495", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "14528201472", "cache_reclaimed_bytes": "744866368", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-1:nemotron-e4b: rc=0 valid=True complete=True steady_n=9 median_ms=184.0941070113331 spread_ms=1.918673049658537 prompt_tokens=982 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-1:nemotron-e4b: 0:963.5924668982625:0/0/0:CHURNED,1:185.39210502058268:0/0/0:CHURNED,2:184.87215205095708:0/0/0:CHURNED,3:184.34171401895583:0/0/0:CHURNED,4:184.57911512814462:0/0/0:CHURNED,5:183.9415580034256:0/0/0:CHURNED,6:184.0941070113331:0/0/0:CHURNED,7:183.47343197092414:0/0/0:CHURNED,8:183.48878994584084:0/0/0:CHURNED,9:183.52903705090284:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-1:nemotron-e4b: threshold_ms=185.99088622094294 scatter_ms=0.6322597365366079 values=NONE
COLD_REPS battery-1:nemotron-e4b: rep=0:position=1:wall_ms=963.5924668982625
PINS battery-1:nemotron-e4b: observed_8token=[100, 45518, 107, 8291, 236789, 236751, 496, 2731] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=983936ba9bae06ec logits=c5d04a6cbd603b16c84a72487ccb94503f43eaacbd262d7e972e3c7b7b840ecd
FINAL_COUNTERS battery-1:nemotron-e4b: qmm=null allocator={"active_cache_peak": "14517752872", "cache_reclaimed_bytes": "15187456", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-1:phi4-mini: rc=0 valid=True complete=True steady_n=9 median_ms=151.1261931154877 spread_ms=21.680471021682024 prompt_tokens=978 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-1:phi4-mini: 0:794.4859070703387:0/125/0:CHURNED,1:139.8592700716108:125/0/0:CHURNED,2:161.53974109329283:125/0/0:CHURNED,3:154.90703308023512:125/0/0:CHURNED,4:148.91171106137335:125/0/0:CHURNED,5:149.7842208482325:125/0/0:CHURNED,6:152.10440498776734:125/0/0:CHURNED,7:151.1261931154877:125/0/0:CHURNED,8:150.46731615439057:125/0/0:CHURNED,9:151.8902499228716:125/0/0:CHURNED
RELATIVE_OUTLIERS battery-1:phi4-mini: threshold_ms=167.19905736784486 scatter_ms=5.3576214174523855 values=NONE
COLD_REPS battery-1:phi4-mini: rep=0:position=1:wall_ms=794.4859070703387
PINS battery-1:phi4-mini: observed_8token=[976, 88835, 540, 52186, 382, 261, 9800, 3675] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4
FINAL_COUNTERS battery-1:phi4-mini: qmm={"cache_bytes_peak": "8638169088", "effective_cap": "8589934592", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "1250", "insert_bytes": "12715032576", "inserts": "253", "lru_evict_bytes": "12715032576", "lru_evictions": "253", "max_bytes_effective": "3147825152", "packed_read_tiles": "0", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "0", "scratch_pool_bytes": "0", "scratch_uses": "0", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "16141006328", "cache_reclaimed_bytes": "17427079576", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-1:qwen35-4b: rc=0 valid=True complete=True steady_n=9 median_ms=261.2694769632071 spread_ms=4.588858922943473 prompt_tokens=1005 pin=CORRECTNESS_REGRESSION_STREAM_MOVE
ROUTES battery-1:qwen35-4b: 0:1356.7423331551254:0/0/0:CHURNED,1:261.41070295125246:0/0/0:CHURNED,2:258.91264411620796:0/0/0:CHURNED,3:263.21911811828613:0/0/0:CHURNED,4:263.50150303915143:0/0/0:CHURNED,5:262.75468920357525:0/0/0:CHURNED,6:261.2694769632071:0/0/0:CHURNED,7:261.2065870780498:0/0/0:CHURNED,8:261.0932230018079:0/0/0:CHURNED,9:260.487554827705:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-1:qwen35-4b: threshold_ms=265.3381024709197 scatter_ms=1.3562085025708646 values=NONE
COLD_REPS battery-1:qwen35-4b: rep=0:position=1:wall_ms=1356.7423331551254
PINS battery-1:qwen35-4b: observed_8token=[90700, 8340, 25, 271, 16, 13, 220, 2972] accepted_idfull_match=False accepted_id128_match=True prompt_identity_match=True regression_label=CORRECTNESS_REGRESSION_STREAM_MOVE output_count=8 stream=692de18e769cf318 logits=64507d17e818d1e05ece675e2e32131e77a2b95d5fa235f70d904b8ba7bcf02c
FINAL_COUNTERS battery-1:qwen35-4b: qmm=null allocator={"active_cache_peak": "14512240504", "cache_reclaimed_bytes": "5206272", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-2:gemma-4-e4b: rc=0 valid=True complete=True steady_n=9 median_ms=184.9834811873734 spread_ms=1.616280060261488 prompt_tokens=982 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-2:gemma-4-e4b: 0:969.1998821217567:0/0/0:CHURNED,1:186.01088598370552:0/0/0:CHURNED,2:185.21953001618385:0/0/0:CHURNED,3:185.1564368698746:0/0/0:CHURNED,4:185.89220196008682:0/0/0:CHURNED,5:184.9834811873734:0/0/0:CHURNED,6:184.81146590784192:0/0/0:CHURNED,7:184.81065286323428:0/0/0:CHURNED,8:184.70825906842947:0/0/0:CHURNED,9:184.39460592344403:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-2:gemma-4-e4b: threshold_ms=186.50187203597605 scatter_ms=0.5061302828675454 values=NONE
COLD_REPS battery-2:gemma-4-e4b: rep=0:position=1:wall_ms=969.1998821217567
PINS battery-2:gemma-4-e4b: observed_8token=[100, 45518, 107, 8291, 236789, 236751, 496, 2731] accepted_idfull_match=True accepted_id128_match=True prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=983936ba9bae06ec logits=60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe
FINAL_COUNTERS battery-2:gemma-4-e4b: qmm=null allocator={"active_cache_peak": "14515649576", "cache_reclaimed_bytes": "13084160", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-2:llama31-8b: rc=0 valid=True complete=True steady_n=9 median_ms=248.1664060615003 spread_ms=7.04176421277225 prompt_tokens=1022 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-2:llama31-8b: 0:1002.9608581680804:0/138/138:CHURNED,1:248.1664060615003:0/0/0:CHURNED,2:246.13529001362622:0/0/0:CHURNED,3:242.4319579731673:0/0/0:CHURNED,4:247.17338616028428:0/0/0:CHURNED,5:248.20563080720603:0/0/0:CHURNED,6:248.1584509368986:0/0/0:CHURNED,7:248.24723904021084:0/0/0:CHURNED,8:248.92509309574962:0/0/0:CHURNED,9:249.47372218593955:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-2:llama31-8b: threshold_ms=254.12264838494744 scatter_ms=1.9854141078157101 values=NONE
COLD_REPS battery-2:llama31-8b: rep=0:position=1:wall_ms=1002.9608581680804
PINS battery-2:llama31-8b: observed_8token=[2028, 21765, 374, 264, 76534, 323, 53944, 75033] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=96a3c4857b25f1d2 logits=61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5
FINAL_COUNTERS battery-2:llama31-8b: qmm={"cache_bytes_peak": "8489271296", "effective_cap": "8489271296", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "0", "insert_bytes": "8489271296", "inserts": "138", "lru_evict_bytes": "8489271296", "lru_evictions": "138", "max_bytes_effective": "3052404736", "packed_read_tiles": "18847744", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "117440512", "scratch_pool_bytes": "117440512", "scratch_uses": "2495", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "14530352576", "cache_reclaimed_bytes": "900107160", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-2:llama32-3b: rc=0 valid=True complete=True steady_n=9 median_ms=124.16207790374756 spread_ms=7.668200880289078 prompt_tokens=1021 pin=PROMPT_IDENTITY_DEFECT_RETRY
ROUTES battery-2:llama32-3b: 0:806.9828699808568:0/191/0:CHURNED,1:117.07735108211637:191/0/0:CHURNED,2:117.86634684540331:191/0/0:CHURNED,3:121.85219395905733:191/0/0:CHURNED,4:121.99768796563148:191/0/0:CHURNED,5:124.16207790374756:191/0/0:CHURNED,6:124.53705701045692:191/0/0:CHURNED,7:124.64978010393679:191/0/0:CHURNED,8:124.74555196240544:191/0/0:CHURNED,9:124.43050602450967:191/0/0:CHURNED
RELATIVE_OUTLIERS battery-2:llama32-3b: threshold_ms=132.62941266253006 scatter_ms=2.8224449195941688 values=NONE
COLD_REPS battery-2:llama32-3b: rep=0:position=1:wall_ms=806.9828699808568
PINS battery-2:llama32-3b: observed_8token=[2028, 21765, 374, 264, 6366, 323, 3721, 511] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=False regression_label=PROMPT_IDENTITY_DEFECT_RETRY output_count=8 stream=203d43225919e3bd logits=11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369
FINAL_COUNTERS battery-2:llama32-3b: qmm={"cache_bytes_peak": "7411335168", "effective_cap": "7411335168", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "1910", "insert_bytes": "8669626368", "inserts": "303", "lru_evict_bytes": "8669626368", "lru_evictions": "303", "max_bytes_effective": "3710910464", "packed_read_tiles": "294912", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "50331648", "scratch_pool_bytes": "50331648", "scratch_uses": "84", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "13932029792", "cache_reclaimed_bytes": "0", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-2:mistral-7b: rc=0 valid=True complete=True steady_n=9 median_ms=263.8111189007759 spread_ms=8.915069978684187 prompt_tokens=1079 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-2:mistral-7b: 0:1016.605082899332:0/138/138:CHURNED,1:271.6521960683167:0/0/0:CHURNED,2:268.5251450166106:0/0/0:CHURNED,3:262.8953349776566:0/0/0:CHURNED,4:263.44692008569837:0/0/0:CHURNED,5:264.37216089107096:0/0/0:CHURNED,6:263.8111189007759:0/0/0:CHURNED,7:262.7371260896325:0/0/0:CHURNED,8:263.75325908884406:0/0/0:CHURNED,9:263.9883840456605:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-2:mistral-7b: threshold_ms=272.35642838471415 scatter_ms=2.8484364946460774 values=NONE
COLD_REPS battery-2:mistral-7b: rep=0:position=1:wall_ms=1016.605082899332
PINS battery-2:mistral-7b: observed_8token=[1619, 13048, 27856, 5054, 2006, 1040, 20602, 1072] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=1f9c64a3064d39df logits=99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64
FINAL_COUNTERS battery-2:mistral-7b: qmm={"cache_bytes_peak": "8489271296", "effective_cap": "8489271296", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "0", "insert_bytes": "8489271296", "inserts": "138", "lru_evict_bytes": "8489271296", "lru_evictions": "138", "max_bytes_effective": "3165126656", "packed_read_tiles": "18847744", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "117440512", "scratch_pool_bytes": "117440512", "scratch_uses": "2495", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "14528201472", "cache_reclaimed_bytes": "716161600", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-2:nemotron-e4b: rc=0 valid=True complete=True steady_n=9 median_ms=187.73774593137205 spread_ms=118.10759315267205 prompt_tokens=982 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-2:nemotron-e4b: 0:996.4290300849825:0/0/0:CHURNED,1:274.25901079550385:0/0/0:CHURNED,2:185.9468761831522:0/0/0:CHURNED,3:303.2792911399156:0/0/0:CHURNED,4:186.40257907100022:0/0/0:CHURNED,5:269.6601839270443:0/0/0:CHURNED,6:187.73774593137205:0/0/0:CHURNED,7:185.3011508937925:0/0/0:CHURNED,8:261.2038031220436:0/0/0:CHURNED,9:185.17169798724353:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-2:nemotron-e4b: threshold_ms=327.0336877563847 scatter_ms=46.43198060833756 values=NONE
COLD_REPS battery-2:nemotron-e4b: rep=0:position=1:wall_ms=996.4290300849825
PINS battery-2:nemotron-e4b: observed_8token=[100, 45518, 107, 8291, 236789, 236751, 496, 2731] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=983936ba9bae06ec logits=c5d04a6cbd603b16c84a72487ccb94503f43eaacbd262d7e972e3c7b7b840ecd
FINAL_COUNTERS battery-2:nemotron-e4b: qmm=null allocator={"active_cache_peak": "14515651624", "cache_reclaimed_bytes": "13086208", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-2:phi4-mini: rc=0 valid=True complete=True steady_n=9 median_ms=147.73212699219584 spread_ms=214.97488697059453 prompt_tokens=978 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES battery-2:phi4-mini: 0:756.4260421786457:0/125/0:CHURNED,1:141.49199309758842:125/0/0:CHURNED,2:144.53174592927098:125/0/0:CHURNED,3:156.81194886565208:125/0/0:CHURNED,4:356.46688006818295:125/0/0:CHURNED,5:146.19966386817396:125/0/0:CHURNED,6:209.07042897306383:125/0/0:CHURNED,7:147.89053704589605:125/0/0:CHURNED,8:144.88761988468468:125/0/0:CHURNED,9:147.73212699219584:125/0/0:CHURNED
RELATIVE_OUTLIERS battery-2:phi4-mini: threshold_ms=346.83709868878486 scatter_ms=66.36832389886301 values=rep=4:position=5:wall_ms=356.46688006818295:cold=False
COLD_REPS battery-2:phi4-mini: rep=0:position=1:wall_ms=756.4260421786457
PINS battery-2:phi4-mini: observed_8token=[976, 88835, 540, 52186, 382, 261, 9800, 3675] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4
FINAL_COUNTERS battery-2:phi4-mini: qmm={"cache_bytes_peak": "8638169088", "effective_cap": "8589934592", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "1250", "insert_bytes": "12715032576", "inserts": "253", "lru_evict_bytes": "12715032576", "lru_evictions": "253", "max_bytes_effective": "3147825152", "packed_read_tiles": "0", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "0", "scratch_pool_bytes": "0", "scratch_uses": "0", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "16327800312", "cache_reclaimed_bytes": "15521816328", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM battery-2:qwen35-4b: rc=0 valid=True complete=True steady_n=9 median_ms=263.0819589830935 spread_ms=4.450957756489515 prompt_tokens=1005 pin=CORRECTNESS_REGRESSION_STREAM_MOVE
ROUTES battery-2:qwen35-4b: 0:1265.847136033699:0/0/0:CHURNED,1:260.53548720665276:0/0/0:CHURNED,2:262.6262749545276:0/0/0:CHURNED,3:264.9864449631423:0/0/0:CHURNED,4:264.4086801446974:0/0/0:CHURNED,5:263.0819589830935:0/0/0:CHURNED,6:264.02868004515767:0/0/0:CHURNED,7:263.1761769298464:0/0/0:CHURNED,8:262.6587769482285:0/0/0:CHURNED,9:262.7254440449178:0/0/0:CHURNED
RELATIVE_OUTLIERS battery-2:qwen35-4b: threshold_ms=266.72394420069566 scatter_ms=1.2139950725340478 values=NONE
COLD_REPS battery-2:qwen35-4b: rep=0:position=1:wall_ms=1265.847136033699
PINS battery-2:qwen35-4b: observed_8token=[90700, 8340, 25, 271, 16, 13, 220, 2972] accepted_idfull_match=False accepted_id128_match=True prompt_identity_match=True regression_label=CORRECTNESS_REGRESSION_STREAM_MOVE output_count=8 stream=692de18e769cf318 logits=64507d17e818d1e05ece675e2e32131e77a2b95d5fa235f70d904b8ba7bcf02c
FINAL_COUNTERS battery-2:qwen35-4b: qmm=null allocator={"active_cache_peak": "14512273272", "cache_reclaimed_bytes": "4256000", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM clean-cache:llama31-8b: rc=0 valid=True complete=True steady_n=9 median_ms=250.91444002464414 spread_ms=6.3674370758235455 prompt_tokens=1022 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES clean-cache:llama31-8b: 0:1000.1704439055175:0/138/138:CHURNED,1:251.64070492610335:0/0/0:CHURNED,2:251.59247289411724:0/0/0:CHURNED,3:245.77368493191898:0/0/0:CHURNED,4:250.69929216988385:0/0/0:CHURNED,5:250.91444002464414:0/0/0:CHURNED,6:250.66737085580826:0/0/0:CHURNED,7:249.2624910082668:0/0/0:CHURNED,8:251.0875379666686:0/0/0:CHURNED,9:252.14112200774252:0/0/0:CHURNED
RELATIVE_OUTLIERS clean-cache:llama31-8b: threshold_ms=256.3535961349346 scatter_ms=1.8130520367634808 values=NONE
COLD_REPS clean-cache:llama31-8b: rep=0:position=1:wall_ms=1000.1704439055175
PINS clean-cache:llama31-8b: observed_8token=[2028, 21765, 374, 264, 76534, 323, 53944, 75033] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=96a3c4857b25f1d2 logits=61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5
FINAL_COUNTERS clean-cache:llama31-8b: qmm={"cache_bytes_peak": "8489271296", "effective_cap": "8489271296", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "0", "insert_bytes": "8489271296", "inserts": "138", "lru_evict_bytes": "8489271296", "lru_evictions": "138", "max_bytes_effective": "3052404736", "packed_read_tiles": "18847744", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "117440512", "scratch_pool_bytes": "117440512", "scratch_uses": "2495", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "14530352576", "cache_reclaimed_bytes": "900107160", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM clean-cache:mistral-7b: rc=0 valid=True complete=True steady_n=9 median_ms=267.74187199771404 spread_ms=11.654837988317013 prompt_tokens=1079 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES clean-cache:mistral-7b: 0:1026.9193730782717:0/138/138:CHURNED,1:278.07541796937585:0/0/0:CHURNED,2:271.80649782530963:0/0/0:CHURNED,3:266.8142458423972:0/0/0:CHURNED,4:266.7800998315215:0/0/0:CHURNED,5:266.7072231415659:0/0/0:CHURNED,6:266.42057998105884:0/0/0:CHURNED,7:267.74187199771404:0/0/0:CHURNED,8:267.9211909417063:0/0/0:CHURNED,9:268.0602050386369:0/0/0:CHURNED
RELATIVE_OUTLIERS clean-cache:mistral-7b: threshold_ms=278.48594043658574 scatter_ms=3.58135614629056 values=NONE
COLD_REPS clean-cache:mistral-7b: rep=0:position=1:wall_ms=1026.9193730782717
PINS clean-cache:mistral-7b: observed_8token=[1619, 13048, 27856, 5054, 2006, 1040, 20602, 1072] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=1f9c64a3064d39df logits=99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64
FINAL_COUNTERS clean-cache:mistral-7b: qmm={"cache_bytes_peak": "8489271296", "effective_cap": "8489271296", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "0", "insert_bytes": "8489271296", "inserts": "138", "lru_evict_bytes": "8489271296", "lru_evictions": "138", "max_bytes_effective": "3165126656", "packed_read_tiles": "18847744", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "117440512", "scratch_pool_bytes": "117440512", "scratch_uses": "2495", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "14528201472", "cache_reclaimed_bytes": "755909184", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

## Per-face relative outlier screen

RULE: pooled steady wall > median + 3*population standard deviation; cold reps excluded and listed separately.
FACE_OUTLIERS face=gemma-4-e4b steady_n=18 median_ms=184.75945596583188 scatter_ms=0.8031605260172403 threshold_ms=187.1689375438836 values=NONE
FACE_OUTLIERS face=llama31-8b steady_n=18 median_ms=246.07983452733606 scatter_ms=3.177410933415181 threshold_ms=255.6120673275816 values=NONE
FACE_OUTLIERS face=llama32-3b steady_n=18 median_ms=123.20856703445315 scatter_ms=2.884416113616759 threshold_ms=131.86181537530342 values=NONE
FACE_OUTLIERS face=mistral-7b steady_n=18 median_ms=262.81623053364456 scatter_ms=3.5741771312160986 threshold_ms=273.53876192729285 values=NONE
FACE_OUTLIERS face=nemotron-e4b steady_n=18 median_ms=185.23642444051802 scatter_ms=39.07404503439614 threshold_ms=302.45855954370643 values=round=battery-2:rep=3:position=4:wall_ms=303.2792911399156
FACE_OUTLIERS face=phi4-mini steady_n=18 median_ms=150.12576850131154 scatter_ms=48.85122148234547 threshold_ms=296.679432948348 values=round=battery-2:rep=4:position=5:wall_ms=356.46688006818295
FACE_OUTLIERS face=qwen35-4b steady_n=18 median_ms=262.69211049657315 scatter_ms=1.5146266860276076 threshold_ms=267.235990554656 values=NONE

## Identity review last

ARM identity:gemma-4-e4b: rc=0 valid=True complete=True steady_n=0 median_ms=None spread_ms=None prompt_tokens=982 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES identity:gemma-4-e4b: 0:984.888929175213:0/0/0:CHURNED
RELATIVE_OUTLIERS identity:gemma-4-e4b: threshold_ms=None scatter_ms=None values=NONE
COLD_REPS identity:gemma-4-e4b: rep=0:position=1:wall_ms=984.888929175213
PINS identity:gemma-4-e4b: observed_8token=[100, 45518, 107, 8291, 236789, 236751, 496, 2731] accepted_idfull_match=True accepted_id128_match=True prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=983936ba9bae06ec logits=60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe
FINAL_COUNTERS identity:gemma-4-e4b: qmm=null allocator={"active_cache_peak": "14515649576", "cache_reclaimed_bytes": "13084160", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM identity:llama31-8b: rc=0 valid=True complete=True steady_n=0 median_ms=None spread_ms=None prompt_tokens=1022 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES identity:llama31-8b: 0:1016.4861679077148:0/138/138:CHURNED
RELATIVE_OUTLIERS identity:llama31-8b: threshold_ms=None scatter_ms=None values=NONE
COLD_REPS identity:llama31-8b: rep=0:position=1:wall_ms=1016.4861679077148
PINS identity:llama31-8b: observed_8token=[2028, 21765, 374, 264, 76534, 323, 53944, 75033] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=96a3c4857b25f1d2 logits=61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5
FINAL_COUNTERS identity:llama31-8b: qmm={"cache_bytes_peak": "8489271296", "effective_cap": "8489271296", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "0", "insert_bytes": "8489271296", "inserts": "138", "lru_evict_bytes": "8489271296", "lru_evictions": "138", "max_bytes_effective": "3052404736", "packed_read_tiles": "3973120", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "117440512", "scratch_pool_bytes": "117440512", "scratch_uses": "524", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "14530352576", "cache_reclaimed_bytes": "900107160", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM identity:llama32-3b: rc=0 valid=True complete=True steady_n=0 median_ms=None spread_ms=None prompt_tokens=1021 pin=PROMPT_IDENTITY_DEFECT_RETRY
ROUTES identity:llama32-3b: 0:809.7688248381019:0/191/0:CHURNED
RELATIVE_OUTLIERS identity:llama32-3b: threshold_ms=None scatter_ms=None values=NONE
COLD_REPS identity:llama32-3b: rep=0:position=1:wall_ms=809.7688248381019
PINS identity:llama32-3b: observed_8token=[2028, 21765, 374, 264, 6366, 323, 3721, 511] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=False regression_label=PROMPT_IDENTITY_DEFECT_RETRY output_count=8 stream=203d43225919e3bd logits=11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369
FINAL_COUNTERS identity:llama32-3b: qmm={"cache_bytes_peak": "7411335168", "effective_cap": "7411335168", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "191", "insert_bytes": "8669626368", "inserts": "303", "lru_evict_bytes": "8669626368", "lru_evictions": "303", "max_bytes_effective": "3710910464", "packed_read_tiles": "294912", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "50331648", "scratch_pool_bytes": "50331648", "scratch_uses": "84", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "13957637984", "cache_reclaimed_bytes": "0", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM identity:mistral-7b: rc=0 valid=True complete=True steady_n=0 median_ms=None spread_ms=None prompt_tokens=1079 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES identity:mistral-7b: 0:1052.5312679819763:0/138/138:CHURNED
RELATIVE_OUTLIERS identity:mistral-7b: threshold_ms=None scatter_ms=None values=NONE
COLD_REPS identity:mistral-7b: rep=0:position=1:wall_ms=1052.5312679819763
PINS identity:mistral-7b: observed_8token=[1619, 13048, 27856, 5054, 2006, 1040, 20602, 1072] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=1f9c64a3064d39df logits=99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64
FINAL_COUNTERS identity:mistral-7b: qmm={"cache_bytes_peak": "8489271296", "effective_cap": "8489271296", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "0", "insert_bytes": "8489271296", "inserts": "138", "lru_evict_bytes": "8489271296", "lru_evictions": "138", "max_bytes_effective": "3165126656", "packed_read_tiles": "3973120", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "117440512", "scratch_pool_bytes": "117440512", "scratch_uses": "524", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "14528201472", "cache_reclaimed_bytes": "873022016", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM identity:nemotron-e4b: rc=0 valid=True complete=True steady_n=0 median_ms=None spread_ms=None prompt_tokens=982 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES identity:nemotron-e4b: 0:962.1204668655992:0/0/0:CHURNED
RELATIVE_OUTLIERS identity:nemotron-e4b: threshold_ms=None scatter_ms=None values=NONE
COLD_REPS identity:nemotron-e4b: rep=0:position=1:wall_ms=962.1204668655992
PINS identity:nemotron-e4b: observed_8token=[100, 45518, 107, 8291, 236789, 236751, 496, 2731] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=983936ba9bae06ec logits=c5d04a6cbd603b16c84a72487ccb94503f43eaacbd262d7e972e3c7b7b840ecd
FINAL_COUNTERS identity:nemotron-e4b: qmm=null allocator={"active_cache_peak": "14519852072", "cache_reclaimed_bytes": "17286656", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM identity:phi4-mini: rc=0 valid=True complete=True steady_n=0 median_ms=None spread_ms=None prompt_tokens=978 pin=ACCEPTED_STREAM_CLASS_MATCH
ROUTES identity:phi4-mini: 0:769.5684358477592:0/125/0:CHURNED
RELATIVE_OUTLIERS identity:phi4-mini: threshold_ms=None scatter_ms=None values=NONE
COLD_REPS identity:phi4-mini: rep=0:position=1:wall_ms=769.5684358477592
PINS identity:phi4-mini: observed_8token=[976, 88835, 540, 52186, 382, 261, 9800, 3675] accepted_idfull_match=True accepted_id128_match=False prompt_identity_match=True regression_label=ACCEPTED_STREAM_CLASS_MATCH output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4
FINAL_COUNTERS identity:phi4-mini: qmm={"cache_bytes_peak": "8638169088", "effective_cap": "8589934592", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "125", "insert_bytes": "12715032576", "inserts": "253", "lru_evict_bytes": "12715032576", "lru_evictions": "253", "max_bytes_effective": "3147825152", "packed_read_tiles": "0", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "0", "scratch_pool_bytes": "0", "scratch_uses": "0", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "15648809768", "cache_reclaimed_bytes": "2785920424", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

ARM identity:qwen35-4b: rc=0 valid=True complete=True steady_n=0 median_ms=None spread_ms=None prompt_tokens=1005 pin=CORRECTNESS_REGRESSION_STREAM_MOVE
ROUTES identity:qwen35-4b: 0:1282.208896940574:0/0/0:CHURNED
RELATIVE_OUTLIERS identity:qwen35-4b: threshold_ms=None scatter_ms=None values=NONE
COLD_REPS identity:qwen35-4b: rep=0:position=1:wall_ms=1282.208896940574
PINS identity:qwen35-4b: observed_8token=[90700, 8340, 25, 271, 16, 13, 220, 2972] accepted_idfull_match=False accepted_id128_match=True prompt_identity_match=True regression_label=CORRECTNESS_REGRESSION_STREAM_MOVE output_count=8 stream=692de18e769cf318 logits=64507d17e818d1e05ece675e2e32131e77a2b95d5fa235f70d904b8ba7bcf02c
FINAL_COUNTERS identity:qwen35-4b: qmm=null allocator={"active_cache_peak": "14514616504", "cache_reclaimed_bytes": "7533632", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

Cross-stage identity checks:

CROSS_STAGE {"battery_valid": true, "face": "gemma-4-e4b", "identity_valid": true, "logits_sha_match": true, "pass": true, "prompt_sha_match": true, "stream_sha_match": true, "token_ids_match": true}
CROSS_STAGE {"battery_valid": true, "face": "llama31-8b", "identity_valid": true, "logits_sha_match": true, "pass": true, "prompt_sha_match": true, "stream_sha_match": true, "token_ids_match": true}
CROSS_STAGE {"battery_valid": true, "face": "llama32-3b", "identity_valid": true, "logits_sha_match": true, "pass": true, "prompt_sha_match": true, "stream_sha_match": true, "token_ids_match": true}
CROSS_STAGE {"battery_valid": true, "face": "mistral-7b", "identity_valid": true, "logits_sha_match": true, "pass": true, "prompt_sha_match": true, "stream_sha_match": true, "token_ids_match": true}
CROSS_STAGE {"battery_valid": true, "face": "nemotron-e4b", "identity_valid": true, "logits_sha_match": true, "pass": true, "prompt_sha_match": true, "stream_sha_match": true, "token_ids_match": true}
CROSS_STAGE {"battery_valid": true, "face": "phi4-mini", "identity_valid": true, "logits_sha_match": true, "pass": true, "prompt_sha_match": true, "stream_sha_match": true, "token_ids_match": true}
CROSS_STAGE {"battery_valid": true, "face": "qwen35-4b", "identity_valid": true, "logits_sha_match": true, "pass": true, "prompt_sha_match": true, "stream_sha_match": true, "token_ids_match": true}

Identity order: {"clean_cache_last_epoch": 1797866561.181376, "identity_first_epoch": 1797866565.4129522, "method": "remote artifact mtimes; driver order is clean-cache then identity", "pass": true}

## Phi4 paired arms

PHI4_ARM r40e-a1-board: rc=1 status=ERROR error=RuntimeError: wheel md5 mismatch: 13c1b754a0fd6d7f36237f4529912d26 != 50a0925663a0b98c6d6d47e49afdf8c6

PHI4_ARM r40e-a2-candidate: rc=0 status=COMPLETE wall_ms=[146.67153893969953, 159.08846887759864, 167.01495787128806] median_ms=159.08846887759864 fa_profile=absent decode=FROZEN_NO_DECODE_ARM expected_match={"logits": true, "stream_1": true, "stream_8": true}
PHI4_CACHE r40e-a2-candidate: [{"active_cache_peak": 15772792312, "cache_bytes_peak": 6272581632, "churn_label": "CHURNED", "hits": 250, "inserts": 125, "lru_evictions": 0, "position": 1, "rep": 0, "state": "churned"}, {"active_cache_peak": 15915759096, "cache_bytes_peak": 6272581632, "churn_label": "CHURNED", "hits": 375, "inserts": 125, "lru_evictions": 0, "position": 2, "rep": 1, "state": "churned"}, {"active_cache_peak": 16141006328, "cache_bytes_peak": 6272581632, "churn_label": "CHURNED", "hits": 500, "inserts": 125, "lru_evictions": 0, "position": 3, "rep": 2, "state": "churned"}]
PHI4_FINAL r40e-a2-candidate: qmm={"cache_bytes_peak": "8638169088", "effective_cap": "8589934592", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "625", "insert_bytes": "12715032576", "inserts": "253", "lru_evict_bytes": "12715032576", "lru_evictions": "253", "max_bytes_effective": "3147825152", "packed_read_tiles": "0", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "0", "scratch_pool_bytes": "0", "scratch_uses": "0", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "16141006328", "cache_reclaimed_bytes": "8835764808", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

PHI4_ARM r40e-a3-candidate: rc=0 status=COMPLETE wall_ms=[152.32557198032737, 152.06696512177587, 152.28731092065573] median_ms=152.28731092065573 fa_profile=absent decode=FROZEN_NO_DECODE_ARM expected_match={"logits": true, "stream_1": true, "stream_8": true}
PHI4_CACHE r40e-a3-candidate: [{"active_cache_peak": 16189027832, "cache_bytes_peak": 6272581632, "churn_label": "CHURNED", "hits": 250, "inserts": 125, "lru_evictions": 0, "position": 1, "rep": 0, "state": "churned"}, {"active_cache_peak": 16189027832, "cache_bytes_peak": 6272581632, "churn_label": "CHURNED", "hits": 375, "inserts": 125, "lru_evictions": 0, "position": 2, "rep": 1, "state": "churned"}, {"active_cache_peak": 16189027832, "cache_bytes_peak": 6272581632, "churn_label": "CHURNED", "hits": 500, "inserts": 125, "lru_evictions": 0, "position": 3, "rep": 2, "state": "churned"}]
PHI4_FINAL r40e-a3-candidate: qmm={"cache_bytes_peak": "8638169088", "effective_cap": "8589934592", "evict_freed_bytes": "0", "evict_freed_calls": "0", "evict_freed_entries": "0", "hits": "625", "insert_bytes": "12715032576", "inserts": "253", "lru_evict_bytes": "12715032576", "lru_evictions": "253", "max_bytes_effective": "3147825152", "packed_read_tiles": "0", "reinserts": "0", "residency_headroom_target": "0", "resident_bytes": "0", "resident_entries": "0", "scratch_bytes_peak": "0", "scratch_pool_bytes": "0", "scratch_uses": "0", "weak_drop_bytes": "0", "weak_drops": "0"} allocator={"active_cache_peak": "16189027832", "cache_reclaimed_bytes": "10775466472", "evict_freed_calls": "0", "malloc_failures": "0"} errors=[]

PHI4_ARM r40e-a4-board: rc=1 status=ERROR error=RuntimeError: wheel md5 mismatch: 13c1b754a0fd6d7f36237f4529912d26 != 50a0925663a0b98c6d6d47e49afdf8c6

ASSERTIONS: no percentages; decode frozen; identity order checked; raw counters and pin labels retained.
