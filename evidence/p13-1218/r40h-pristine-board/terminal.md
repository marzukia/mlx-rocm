# R40h pristine board terminal

STATUS: R40H_TERMINAL_BANKED.
SESSION: start=2026-12-21T15:52:15Z done=2026-12-21T15:54:05Z elapsed_s=110 cap_s=420 cap_stopped=0 rc=0 failed=0.
DRIVER: done_line_present=True last_line=R40H-SESSION-DONE iso=2026-12-21T15:54:05Z elapsed_s=110 rc=0 failed=0 cap_stopped=0.
BAD_CASE: {"assertion_fired": true, "expected_bad_case": true, "log": "bad-case/phi4-mini.log", "mlx_rocm_vars_not_empty": true, "present": true}.
BUILD: {"build_rc": "NOT_RUN_PRISTINE_REUSE_VERIFIED_WHEELS"}.
METHOD: one fresh process per face per arm; stage 1 and stage 2 have no MLX_ROCM_* variables; decode FROZEN; no percentages in this terminal.

## Stage 1 pristine battery

ARM stage1/round1:gemma-4-e4b: rc=0 valid=True steady_n=9 median_ms=185.48195902258158 spread_ms=87.1955412440002 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:gemma-4-e4b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round1:gemma-4-e4b: 0:979.3600940611213:0/0/0:CHURNED,1:271.4105120394379:0/0/0:CHURNED,2:184.2149707954377:0/0/0:CHURNED,3:252.07031192258:0/0/0:CHURNED,4:185.48195902258158:0/0/0:CHURNED,5:184.44150011055171:0/0/0:CHURNED,6:270.8614820148796:0/0/0:CHURNED,7:185.06820616312325:0/0/0:CHURNED,8:263.6425611563027:0/0/0:CHURNED,9:184.80444815941155:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:gemma-4-e4b: threshold_ms=305.30722337706976 values=NONE
PINS stage1/round1:gemma-4-e4b: output_count=8 stream=983936ba9bae06ec logits=60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe accepted_idfull_match=True accepted_id128_match=True

ARM stage1/round1:llama31-8b: rc=0 valid=True steady_n=9 median_ms=245.71577017195523 spread_ms=23.96419388242066 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:llama31-8b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round1:llama31-8b: 0:992.0143338385969:0/138/138:CHURNED,1:244.2664250265807:0/0/0:CHURNED,2:264.7590960841626:0/0/0:CHURNED,3:240.79490220174193:0/0/0:CHURNED,4:244.99664804898202:0/0/0:CHURNED,5:245.79109204933047:0/0/0:CHURNED,6:245.71577017195523:0/0/0:CHURNED,7:246.14486191421747:0/0/0:CHURNED,8:246.61437002941966:0/0/0:CHURNED,9:245.56564493104815:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:llama31-8b: threshold_ms=264.9802600526665 values=NONE
PINS stage1/round1:llama31-8b: output_count=8 stream=96a3c4857b25f1d2 logits=61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:llama32-3b: rc=0 valid=True steady_n=9 median_ms=123.68150404654443 spread_ms=9.638949995860457 default_route=yes pin=PROMPT_IDENTITY_DEFECT_RETRY
ENV stage1/round1:llama32-3b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round1:llama32-3b: 0:830.5152349639684:0/191/0:CHURNED,1:115.05734594538808:191/0/0:CHURNED,2:115.81664206460118:191/0/0:CHURNED,3:119.21678995713592:191/0/0:CHURNED,4:123.17921314388514:191/0/0:CHURNED,5:123.68150404654443:191/0/0:CHURNED,6:124.69629594124854:191/0/0:CHURNED,7:124.3289599660784:191/0/0:CHURNED,8:123.88881715014577:191/0/0:CHURNED,9:123.87431901879609:191/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:llama32-3b: threshold_ms=134.45911416674903 values=NONE
PINS stage1/round1:llama32-3b: output_count=8 stream=203d43225919e3bd logits=11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:mistral-7b: rc=0 valid=True steady_n=9 median_ms=260.8118220232427 spread_ms=6.620435975492001 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:mistral-7b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round1:mistral-7b: 0:1110.1988200098276:0/138/138:CHURNED,1:267.1888880431652:0/0/0:CHURNED,2:260.8118220232427:0/0/0:CHURNED,3:260.81093098036945:0/0/0:CHURNED,4:260.730538982898:0/0/0:CHURNED,5:260.81073097884655:0/0/0:CHURNED,6:261.64958882145584:0/0/0:CHURNED,7:260.5684520676732:0/0/0:CHURNED,8:261.35569205507636:0/0/0:CHURNED,9:261.7869700770825:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:mistral-7b: threshold_ms=266.7133383626384 values=rep=1:wall_ms=267.1888880431652
PINS stage1/round1:mistral-7b: output_count=8 stream=1f9c64a3064d39df logits=99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:nemotron-e4b: rc=0 valid=True steady_n=9 median_ms=186.58890505321324 spread_ms=83.50031217560172 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:nemotron-e4b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round1:nemotron-e4b: 0:993.0842600297183:0/0/0:CHURNED,1:237.5612889882177:0/0/0:CHURNED,2:185.052186017856:0/0/0:CHURNED,3:268.4676591306925:0/0/0:CHURNED,4:185.88380981236696:0/0/0:CHURNED,5:184.96734695509076:0/0/0:CHURNED,6:246.54552107676864:0/0/0:CHURNED,7:185.78750710003078:0/0/0:CHURNED,8:218.8519248738885:0/0/0:CHURNED,9:186.58890505321324:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:nemotron-e4b: threshold_ms=279.036175135381 values=NONE
PINS stage1/round1:nemotron-e4b: output_count=8 stream=983936ba9bae06ec logits=c5d04a6cbd603b16c84a72487ccb94503f43eaacbd262d7e972e3c7b7b840ecd accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:phi4-mini: rc=0 valid=True steady_n=9 median_ms=150.7965549826622 spread_ms=106.44039791077375 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:phi4-mini: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round1:phi4-mini: 0:775.3098560497165:0/125/0:CHURNED,1:141.9780480209738:125/0/0:CHURNED,2:156.44399798475206:125/0/0:CHURNED,3:165.83249508403242:125/0/0:CHURNED,4:147.72413717582822:125/0/0:CHURNED,5:150.4912469536066:125/0/0:CHURNED,6:150.10219998657703:125/0/0:CHURNED,7:150.7965549826622:125/0/0:CHURNED,8:151.88747085630894:125/0/0:CHURNED,9:248.41844593174756:125/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:phi4-mini: threshold_ms=243.62217304087034 values=rep=9:wall_ms=248.41844593174756
PINS stage1/round1:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:qwen35-4b: rc=0 valid=True steady_n=9 median_ms=261.9576829019934 spread_ms=5.365228978917003 default_route=yes pin=CORRECTNESS_REGRESSION_STREAM_MOVE
ENV stage1/round1:qwen35-4b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round1:qwen35-4b: 0:1256.421715952456:0/0/0:CHURNED,1:258.64603207446635:0/0/0:CHURNED,2:262.1344970539212:0/0/0:CHURNED,3:264.01126105338335:0/0/0:CHURNED,4:263.4675221052021:0/0/0:CHURNED,5:261.8059450760484:0/0/0:CHURNED,6:263.11861095018685:0/0/0:CHURNED,7:261.18346699513495:0/0/0:CHURNED,8:261.6467240732163:0/0/0:CHURNED,9:261.9576829019934:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:qwen35-4b: threshold_ms=266.37901327550384 values=NONE
PINS stage1/round1:qwen35-4b: output_count=8 stream=692de18e769cf318 logits=64507d17e818d1e05ece675e2e32131e77a2b95d5fa235f70d904b8ba7bcf02c accepted_idfull_match=False accepted_id128_match=True

ARM stage1/round2:gemma-4-e4b: rc=0 valid=True steady_n=9 median_ms=185.13312097638845 spread_ms=7.47962505556643 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:gemma-4-e4b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round2:gemma-4-e4b: 0:961.911235935986:0/0/0:CHURNED,1:192.12513999082148:0/0/0:CHURNED,2:185.41693477891386:0/0/0:CHURNED,3:185.0738381035626:0/0/0:CHURNED,4:185.32687495462596:0/0/0:CHURNED,5:185.44206395745277:0/0/0:CHURNED,6:185.13312097638845:0/0/0:CHURNED,7:184.64551493525505:0/0/0:CHURNED,8:184.8796980921179:0/0/0:CHURNED,9:184.88827720284462:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:gemma-4-e4b: threshold_ms=191.79868323809345 values=rep=1:wall_ms=192.12513999082148
PINS stage1/round2:gemma-4-e4b: output_count=8 stream=983936ba9bae06ec logits=60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe accepted_idfull_match=True accepted_id128_match=True

ARM stage1/round2:llama31-8b: rc=0 valid=True steady_n=9 median_ms=250.9744861163199 spread_ms=52.6614491827786 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:llama31-8b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round2:llama31-8b: 0:1013.619143050164:0/138/138:CHURNED,1:254.93442406877875:0/0/0:CHURNED,2:250.178829068318:0/0/0:CHURNED,3:246.62902997806668:0/0/0:CHURNED,4:299.2904791608453:0/0/0:CHURNED,5:253.5123920533806:0/0/0:CHURNED,6:276.178359054029:0/0/0:CHURNED,7:250.9744861163199:0/0/0:CHURNED,8:250.01607206650078:0/0/0:CHURNED,9:250.62237004749477:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:llama31-8b: threshold_ms=300.0766398393533 values=NONE
PINS stage1/round2:llama31-8b: output_count=8 stream=96a3c4857b25f1d2 logits=61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:llama32-3b: rc=0 valid=True steady_n=9 median_ms=125.13014697469771 spread_ms=7.491474971175194 default_route=yes pin=PROMPT_IDENTITY_DEFECT_RETRY
ENV stage1/round2:llama32-3b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round2:llama32-3b: 0:806.0401829425246:0/191/0:CHURNED,1:118.44867607578635:191/0/0:CHURNED,2:119.76141179911792:191/0/0:CHURNED,3:124.0240428596735:191/0/0:CHURNED,4:125.6970299873501:191/0/0:CHURNED,5:125.13014697469771:191/0/0:CHURNED,6:125.26450213044882:191/0/0:CHURNED,7:125.94015104696155:191/0/0:CHURNED,8:125.06111687980592:191/0/0:CHURNED,9:125.61917304992676:191/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:llama32-3b: threshold_ms=132.9995824065796 values=NONE
PINS stage1/round2:llama32-3b: output_count=8 stream=203d43225919e3bd logits=11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:mistral-7b: rc=0 valid=True steady_n=9 median_ms=266.16758410818875 spread_ms=29.14923196658492 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:mistral-7b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round2:mistral-7b: 0:1012.329762103036:0/138/138:CHURNED,1:273.9502389449626:0/0/0:CHURNED,2:294.3352269940078:0/0/0:CHURNED,3:271.90495701506734:0/0/0:CHURNED,4:267.2130430582911:0/0/0:CHURNED,5:266.11391291953623:0/0/0:CHURNED,6:265.1859950274229:0/0/0:CHURNED,7:266.16758410818875:0/0/0:CHURNED,8:266.06504898518324:0/0/0:CHURNED,9:265.61187114566565:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:mistral-7b: threshold_ms=292.6655658581999 values=rep=2:wall_ms=294.3352269940078
PINS stage1/round2:mistral-7b: output_count=8 stream=1f9c64a3064d39df logits=99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:nemotron-e4b: rc=0 valid=True steady_n=9 median_ms=185.5801260098815 spread_ms=171.29635880701244 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:nemotron-e4b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round2:nemotron-e4b: 0:1076.0023721959442:0/0/0:CHURNED,1:356.29085591062903:0/0/0:CHURNED,2:185.2762510534376:0/0/0:CHURNED,3:250.43281097896397:0/0/0:CHURNED,4:188.2802878972143:0/0/0:CHURNED,5:186.20301596820354:0/0/0:CHURNED,6:185.5801260098815:0/0/0:CHURNED,7:185.00876403413713:0/0/0:CHURNED,8:184.9944971036166:0/0/0:CHURNED,9:185.39440399035811:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:nemotron-e4b: threshold_ms=350.20958616836714 values=rep=1:wall_ms=356.29085591062903
PINS stage1/round2:nemotron-e4b: output_count=8 stream=983936ba9bae06ec logits=c5d04a6cbd603b16c84a72487ccb94503f43eaacbd262d7e972e3c7b7b840ecd accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:phi4-mini: rc=0 valid=True steady_n=9 median_ms=152.83991396427155 spread_ms=49.06053491868079 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:phi4-mini: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round2:phi4-mini: 0:766.7733130510896:0/125/0:CHURNED,1:141.90037013031542:125/0/0:CHURNED,2:144.2595380358398:125/0/0:CHURNED,3:159.22758798114955:125/0/0:CHURNED,4:164.24849606119096:125/0/0:CHURNED,5:153.35546992719173:125/0/0:CHURNED,6:152.83991396427155:125/0/0:CHURNED,7:190.9609050489962:125/0/0:CHURNED,8:152.66691683791578:125/0/0:CHURNED,9:152.68575097434223:125/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:phi4-mini: threshold_ms=193.69404647611196 values=NONE
PINS stage1/round2:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:qwen35-4b: rc=0 valid=True steady_n=9 median_ms=263.6096910573542 spread_ms=20.82682470791042 default_route=yes pin=CORRECTNESS_REGRESSION_STREAM_MOVE
ENV stage1/round2:qwen35-4b: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage1/round2:qwen35-4b: 0:1271.2178211659193:0/0/0:CHURNED,1:282.26461284793913:0/0/0:CHURNED,2:261.4377881400287:0/0/0:CHURNED,3:275.8321729488671:0/0/0:CHURNED,4:265.1457991451025:0/0/0:CHURNED,5:264.42392193712294:0/0/0:CHURNED,6:263.5870969388634:0/0/0:CHURNED,7:263.6096910573542:0/0/0:CHURNED,8:262.59680185467005:0/0/0:CHURNED,9:262.3147389385849:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:qwen35-4b: threshold_ms=284.00957054563423 values=NONE
PINS stage1/round2:qwen35-4b: output_count=8 stream=692de18e769cf318 logits=64507d17e818d1e05ece675e2e32131e77a2b95d5fa235f70d904b8ba7bcf02c accepted_idfull_match=False accepted_id128_match=True

## Pooled per-face relative outlier screen

RULE: pooled steady wall > median + 3*population standard deviation; cold reps excluded.
FACE_OUTLIERS face=gemma-4-e4b threshold_ms=284.5004317068766 values=NONE
FACE_OUTLIERS face=llama31-8b threshold_ms=289.7133656148604 values=round=stage1/round2:rep=4:wall_ms=299.2904791608453
FACE_OUTLIERS face=llama32-3b threshold_ms=134.03285731821975 values=NONE
FACE_OUTLIERS face=mistral-7b threshold_ms=288.85080759014255 values=round=stage1/round2:rep=2:wall_ms=294.3352269940078
FACE_OUTLIERS face=nemotron-e4b threshold_ms=319.55876386720644 values=round=stage1/round2:rep=1:wall_ms=356.29085591062903
FACE_OUTLIERS face=phi4-mini threshold_ms=224.90227258044126 values=round=stage1/round1:rep=9:wall_ms=248.41844593174756
FACE_OUTLIERS face=qwen35-4b threshold_ms=279.2829852368642 values=round=stage1/round2:rep=1:wall_ms=282.26461284793913

## Default-route pre-registered reads

DEFAULT_ROUTE_READ face=gemma-4-e4b clears_80=True default_route=['yes']
DEFAULT_ROUTE_READ face=llama31-8b clears_80=True default_route=['yes']
DEFAULT_ROUTE_READ face=llama32-3b clears_80=True default_route=['yes']
DEFAULT_ROUTE_READ face=mistral-7b clears_80=True default_route=['yes']
DEFAULT_ROUTE_READ face=nemotron-e4b clears_80=True default_route=['yes']
DEFAULT_ROUTE_READ face=phi4-mini clears_80=False default_route=['yes']
DEFAULT_ROUTE_READ face=qwen35-4b clears_80=True default_route=['yes']
DEFAULT_ROUTE_BOARD shipping_safe=False graded_route_required=True

## Stage 2 cross-build pair

ARM stage2/r159-pristine-round1:phi4-mini: rc=0 valid=True steady_n=9 median_ms=153.13202701509 spread_ms=23.47783395089209 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage2/r159-pristine-round1:phi4-mini: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage2/r159-pristine-round1:phi4-mini: 0:739.7528809960932:0/125/0:CHURNED,1:152.5885690934956:125/0/0:CHURNED,2:146.14881412126124:125/0/0:CHURNED,3:152.422753861174:125/0/0:CHURNED,4:169.62664807215333:125/0/0:CHURNED,5:153.0211258213967:125/0/0:CHURNED,6:153.13202701509:125/0/0:CHURNED,7:153.41360005550086:125/0/0:CHURNED,8:153.17957801744342:125/0/0:CHURNED,9:154.50064791366458:125/0/0:CHURNED
RELATIVE_OUTLIERS stage2/r159-pristine-round1:phi4-mini: threshold_ms=170.8191039967863 values=NONE
PINS stage2/r159-pristine-round1:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False

ARM stage2/r159-pristine-round2:phi4-mini: rc=0 valid=True steady_n=9 median_ms=148.5864701680839 spread_ms=99.04192993417382 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage2/r159-pristine-round2:phi4-mini: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES stage2/r159-pristine-round2:phi4-mini: 0:765.9931459929794:0/125/0:CHURNED,1:146.53940498828888:125/0/0:CHURNED,2:175.71316217072308:125/0/0:CHURNED,3:148.5864701680839:125/0/0:CHURNED,4:148.34761782549322:125/0/0:CHURNED,5:245.5813349224627:125/0/0:CHURNED,6:148.1744609773159:125/0/0:CHURNED,7:151.78508590906858:125/0/0:CHURNED,8:148.11177202500403:125/0/0:CHURNED,9:152.88380812853575:125/0/0:CHURNED
RELATIVE_OUTLIERS stage2/r159-pristine-round2:phi4-mini: threshold_ms=239.93241217108584 values=rep=5:wall_ms=245.5813349224627
PINS stage2/r159-pristine-round2:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False

CROSS_BUILD {"cross_build": {"pristine_pr_mean_ms": 151.81823447346687, "pristine_r159_mean_ms": 150.85924859158695, "pristine_spread_ms": 0.9589858818799257, "trace_on_pr_mean_ms": 154.49563402216882, "trace_on_r159_mean_ms": 138.32497491966933, "trace_on_spread_ms": 16.170659102499485}, "pr": {"arms": ["stage1/round1:phi4-mini", "stage1/round2:phi4-mini"], "churn_free": true, "mean_round_median_ms": 151.81823447346687, "rc_values": [0, 0], "valid": true}, "r159": {"arms": ["stage2/r159-pristine-round1:phi4-mini", "stage2/r159-pristine-round2:phi4-mini"], "churn_free": true, "mean_round_median_ms": 150.85924859158695, "rc_values": [0, 0], "valid": true}, "trace_cost_bracket": {"method": "trace-on minus pristine; sessions are labelled and not averaged", "pr_trace_cost_estimate_ms": 2.677399548701942, "pristine_pr_under_149_43": false, "pristine_within_2ms_of_154_50": false, "r159_trace_cost_estimate_ms": -12.534273671917617}, "void_control_rerun": {"required_by": "R40e BOARD_WHEEL_MISMATCH", "status": "RERUN_COMPLETED"}}

ASSERTIONS: no percentages; decode frozen; driver DONE present=True.

VOID_OUTPUT_DEFECT: Cloudy R40i ruling 2026-12-21T16:14:32Z; pointer=evidence/p13-1218/VOID-OUTPUT-DEFECT-RULING.md; affected figures are void output defects, not performance results.
