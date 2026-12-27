# R40f default-route and cross-build terminal

STATUS: R40F_TERMINAL_BANKED.
SESSION: start=2026-12-21T15:37:41Z done=2026-12-21T15:40:15Z elapsed_s=154 cap_s=600 cap_stopped=0 rc=0 failed=0.
DRIVER: done_line_present=True last_line=R40F-SESSION-DONE iso=2026-12-21T15:40:15Z elapsed_s=154 rc=0 failed=0 cap_stopped=0.
BUILD: {"build_rc": "0", "library": "<HOME>/r40f-r159-target-20261221/mlx/lib/libmlx.so", "library_md5": "ede5192c6c827d3df51bf70b3ec4537b", "rocm_symbol_count": "45658", "source_head": "ba7c28dfcd769a49b804f5d7c5306606d000cd55"}.
METHOD: one fresh process per face per arm; stage1 has no MLX_ROCM_R159 variable; stage2 has MLX_ROCM_R159=1; decode FROZEN; no percentages in this terminal.
SHIPPING_STATE: STRUCK_DEFAULT_ROUTE_PLUS_TRACE_ON; stage 1 is not factory default.

## Stage 1 default-route battery

ARM stage1/round1:gemma-4-e4b: rc=0 valid=True steady_n=9 median_ms=184.10766404122114 spread_ms=17.05255708657205 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:gemma-4-e4b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round1:gemma-4-e4b: 0:1030.425104079768:0/0/0:CHURNED,1:200.67749707959592:0/0/0:CHURNED,2:185.9119099099189:0/0/0:CHURNED,3:184.59690897725523:0/0/0:CHURNED,4:183.90332604758441:0/0/0:CHURNED,5:183.81515005603433:0/0/0:CHURNED,6:184.71542303450406:0/0/0:CHURNED,7:183.67203790694475:0/0/0:CHURNED,8:183.62493999302387:0/0/0:CHURNED,9:184.10766404122114:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:gemma-4-e4b: threshold_ms=199.6880890385363 values=rep=1:wall_ms=200.67749707959592
PINS stage1/round1:gemma-4-e4b: output_count=8 stream=983936ba9bae06ec logits=60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe accepted_idfull_match=True accepted_id128_match=True

ARM stage1/round1:llama31-8b: rc=0 valid=True steady_n=9 median_ms=249.51447010971606 spread_ms=21.315901074558496 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:llama31-8b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round1:llama31-8b: 0:992.512698052451:0/138/138:CHURNED,1:263.7978040147573:0/0/0:CHURNED,2:243.66659601218998:0/0/0:CHURNED,3:242.48190294019878:0/0/0:CHURNED,4:249.51447010971606:0/0/0:CHURNED,5:249.58553398028016:0/0/0:CHURNED,6:249.82684082351625:0/0/0:CHURNED,7:249.02036413550377:0/0/0:CHURNED,8:249.50906913727522:0/0/0:CHURNED,9:249.8564168345183:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:llama31-8b: threshold_ms=266.48023617613256 values=NONE
PINS stage1/round1:llama31-8b: output_count=8 stream=96a3c4857b25f1d2 logits=61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:llama32-3b: rc=0 valid=True steady_n=9 median_ms=124.36464196071029 spread_ms=7.5591132044792175 default_route=yes pin=PROMPT_IDENTITY_DEFECT_RETRY
ENV stage1/round1:llama32-3b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round1:llama32-3b: 0:831.4339411444962:0/191/0:CHURNED,1:117.38658789545298:191/0/0:CHURNED,2:118.13361290842295:191/0/0:CHURNED,3:122.30954086408019:191/0/0:CHURNED,4:124.53052517957985:191/0/0:CHURNED,5:124.36464196071029:191/0/0:CHURNED,6:124.75736485794187:191/0/0:CHURNED,7:124.32347284629941:191/0/0:CHURNED,8:124.59285301156342:191/0/0:CHURNED,9:124.9457010999322:191/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:llama32-3b: threshold_ms=132.77486546132585 values=NONE
PINS stage1/round1:llama32-3b: output_count=8 stream=203d43225919e3bd logits=11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:mistral-7b: rc=0 valid=True steady_n=9 median_ms=266.20814809575677 spread_ms=8.472793968394399 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:mistral-7b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round1:mistral-7b: 0:1102.6046848855913:0/138/138:CHURNED,1:273.7442881334573:0/0/0:CHURNED,2:266.4959530811757:0/0/0:CHURNED,3:265.50462609156966:0/0/0:CHURNED,4:265.2714941650629:0/0/0:CHURNED,5:265.6337709631771:0/0/0:CHURNED,6:266.2395478691906:0/0/0:CHURNED,7:266.9479090254754:0/0/0:CHURNED,8:265.5776748433709:0/0/0:CHURNED,9:266.20814809575677:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:mistral-7b: threshold_ms=273.68146244679684 values=rep=1:wall_ms=273.7442881334573
PINS stage1/round1:mistral-7b: output_count=8 stream=1f9c64a3064d39df logits=99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:nemotron-e4b: rc=0 valid=True steady_n=9 median_ms=186.3993718288839 spread_ms=8.36147228255868 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:nemotron-e4b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round1:nemotron-e4b: 0:1127.6446080300957:0/0/0:CHURNED,1:187.6930110156536:0/0/0:CHURNED,2:186.5441370755434:0/0/0:CHURNED,3:186.23569211922586:0/0/0:CHURNED,4:193.88800207525492:0/0/0:CHURNED,5:186.75879295915365:0/0/0:CHURNED,6:186.3001249730587:0/0/0:CHURNED,7:185.58500986546278:0/0/0:CHURNED,8:185.52652979269624:0/0/0:CHURNED,9:186.3993718288839:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:nemotron-e4b: threshold_ms=193.705856627118 values=rep=4:wall_ms=193.88800207525492
PINS stage1/round1:nemotron-e4b: output_count=8 stream=983936ba9bae06ec logits=c5d04a6cbd603b16c84a72487ccb94503f43eaacbd262d7e972e3c7b7b840ecd accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:phi4-mini: rc=0 valid=True steady_n=9 median_ms=152.21041697077453 spread_ms=37.33591502532363 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round1:phi4-mini: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round1:phi4-mini: 0:769.2808541469276:0/125/0:CHURNED,1:143.27080897055566:125/0/0:CHURNED,2:168.124110205099:125/0/0:CHURNED,3:159.435034962371:125/0/0:CHURNED,4:149.86601611599326:125/0/0:CHURNED,5:151.29251894541085:125/0/0:CHURNED,6:152.63304696418345:125/0/0:CHURNED,7:180.6067239958793:125/0/0:CHURNED,8:151.95596497505903:125/0/0:CHURNED,9:152.21041697077453:125/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:phi4-mini: threshold_ms=184.22480088719263 values=NONE
PINS stage1/round1:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round1:qwen35-4b: rc=0 valid=True steady_n=9 median_ms=261.6683121304959 spread_ms=2.6520309038460255 default_route=yes pin=CORRECTNESS_REGRESSION_STREAM_MOVE
ENV stage1/round1:qwen35-4b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round1:qwen35-4b: 0:1262.64988607727:0/0/0:CHURNED,1:260.6435529887676:0/0/0:CHURNED,2:260.5361291207373:0/0/0:CHURNED,3:263.0130681209266:0/0/0:CHURNED,4:263.18816002458334:0/0/0:CHURNED,5:261.8229649960995:0/0/0:CHURNED,6:261.6604280192405:0/0/0:CHURNED,7:262.31924491003156:0/0/0:CHURNED,8:260.9516049269587:0/0/0:CHURNED,9:261.6683121304959:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round1:qwen35-4b: threshold_ms=264.37802237674725 values=NONE
PINS stage1/round1:qwen35-4b: output_count=8 stream=692de18e769cf318 logits=64507d17e818d1e05ece675e2e32131e77a2b95d5fa235f70d904b8ba7bcf02c accepted_idfull_match=False accepted_id128_match=True

ARM stage1/round2:gemma-4-e4b: rc=0 valid=True steady_n=9 median_ms=188.64942202344537 spread_ms=87.58683293126523 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:gemma-4-e4b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round2:gemma-4-e4b: 0:1029.8836990259588:0/0/0:CHURNED,1:271.42972499132156:0/0/0:CHURNED,2:185.72453502565622:0/0/0:CHURNED,3:185.84419297985733:0/0/0:CHURNED,4:267.7596849389374:0/0/0:CHURNED,5:185.9747590497136:0/0/0:CHURNED,6:270.7080990076065:0/0/0:CHURNED,7:186.27849500626326:0/0/0:CHURNED,8:273.31136795692146:0/0/0:CHURNED,9:188.64942202344537:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:gemma-4-e4b: threshold_ms=314.415498862734 values=NONE
PINS stage1/round2:gemma-4-e4b: output_count=8 stream=983936ba9bae06ec logits=60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe accepted_idfull_match=True accepted_id128_match=True

ARM stage1/round2:llama31-8b: rc=0 valid=True steady_n=9 median_ms=252.70345900207758 spread_ms=31.753655057400465 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:llama31-8b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round2:llama31-8b: 0:990.5791070777923:0/138/138:CHURNED,1:251.28211616538465:0/0/0:CHURNED,2:245.87427591904998:0/0/0:CHURNED,3:277.62793097645044:0/0/0:CHURNED,4:252.1177688613534:0/0/0:CHURNED,5:252.930206945166:0/0/0:CHURNED,6:252.70345900207758:0/0/0:CHURNED,7:253.34808905608952:0/0/0:CHURNED,8:253.34277702495456:0/0/0:CHURNED,9:252.57561588659883:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:llama31-8b: threshold_ms=277.94641467665525 values=NONE
PINS stage1/round2:llama31-8b: output_count=8 stream=96a3c4857b25f1d2 logits=61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:llama32-3b: rc=0 valid=True steady_n=9 median_ms=125.17033703625202 spread_ms=6.3170811627060175 default_route=yes pin=PROMPT_IDENTITY_DEFECT_RETRY
ENV stage1/round2:llama32-3b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round2:llama32-3b: 0:805.6395670864731:0/191/0:CHURNED,1:119.52164093963802:191/0/0:CHURNED,2:120.52962020970881:191/0/0:CHURNED,3:124.73585410043597:191/0/0:CHURNED,4:125.17033703625202:191/0/0:CHURNED,5:125.18559512682259:191/0/0:CHURNED,6:125.33703306689858:191/0/0:CHURNED,7:125.12564286589622:191/0/0:CHURNED,8:125.83872210234404:191/0/0:CHURNED,9:125.46828109771013:191/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:llama32-3b: threshold_ms=131.79717307862555 values=NONE
PINS stage1/round2:llama32-3b: output_count=8 stream=203d43225919e3bd logits=11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:mistral-7b: rc=0 valid=True steady_n=9 median_ms=269.61349695920944 spread_ms=23.874855833128095 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:mistral-7b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round2:mistral-7b: 0:1017.8023029584438:0/138/138:CHURNED,1:292.1691539231688:0/0/0:CHURNED,2:271.62738889455795:0/0/0:CHURNED,3:268.5927140992135:0/0/0:CHURNED,4:268.2942980900407:0/0/0:CHURNED,5:270.027088932693:0/0/0:CHURNED,6:269.74044693633914:0/0/0:CHURNED,7:269.61349695920944:0/0/0:CHURNED,8:268.8884928356856:0/0/0:CHURNED,9:269.58354911766946:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:mistral-7b: threshold_ms=291.1183220601463 values=rep=1:wall_ms=292.1691539231688
PINS stage1/round2:mistral-7b: output_count=8 stream=1f9c64a3064d39df logits=99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:nemotron-e4b: rc=0 valid=True steady_n=9 median_ms=187.48242408037186 spread_ms=50.901832059025764 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:nemotron-e4b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round2:nemotron-e4b: 0:986.3407919183373:0/0/0:CHURNED,1:236.65807605721056:0/0/0:CHURNED,2:186.07773398980498:0/0/0:CHURNED,3:217.9116290062666:0/0/0:CHURNED,4:186.19905319064856:0/0/0:CHURNED,5:185.7562439981848:0/0/0:CHURNED,6:236.53123620897532:0/0/0:CHURNED,7:187.12884397245944:0/0/0:CHURNED,8:225.70655983872712:0/0/0:CHURNED,9:187.48242408037186:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:nemotron-e4b: threshold_ms=253.0401539281213 values=NONE
PINS stage1/round2:nemotron-e4b: output_count=8 stream=983936ba9bae06ec logits=c5d04a6cbd603b16c84a72487ccb94503f43eaacbd262d7e972e3c7b7b840ecd accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:phi4-mini: rc=0 valid=True steady_n=9 median_ms=153.49398693069816 spread_ms=21.44467504695058 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage1/round2:phi4-mini: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round2:phi4-mini: 0:787.3305310495198:0/125/0:CHURNED,1:164.64440012350678:125/0/0:CHURNED,2:150.6172299850732:125/0/0:CHURNED,3:158.01030793227255:125/0/0:CHURNED,4:172.0619050320238:125/0/0:CHURNED,5:152.10034884512424:125/0/0:CHURNED,6:153.00917904824018:125/0/0:CHURNED,7:171.3703249115497:125/0/0:CHURNED,8:153.49398693069816:125/0/0:CHURNED,9:153.0761260073632:125/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:phi4-mini: threshold_ms=177.4708709513219 values=NONE
PINS stage1/round2:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False

ARM stage1/round2:qwen35-4b: rc=0 valid=True steady_n=9 median_ms=262.3422387987375 spread_ms=2.0564738661050797 default_route=yes pin=CORRECTNESS_REGRESSION_STREAM_MOVE
ENV stage1/round2:qwen35-4b: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1"} default_route=yes
ROUTES stage1/round2:qwen35-4b: 0:1267.1382641419768:0/0/0:CHURNED,1:262.3422387987375:0/0/0:CHURNED,2:261.96067593991756:0/0/0:CHURNED,3:263.96791683509946:0/0/0:CHURNED,4:263.7417980004102:0/0/0:CHURNED,5:263.0239191930741:0/0/0:CHURNED,6:262.33303104527295:0/0/0:CHURNED,7:262.10900698788464:0/0/0:CHURNED,8:262.68085977062583:0/0/0:CHURNED,9:261.9114429689944:0/0/0:CHURNED
RELATIVE_OUTLIERS stage1/round2:qwen35-4b: threshold_ms=264.480641953965 values=NONE
PINS stage1/round2:qwen35-4b: output_count=8 stream=692de18e769cf318 logits=64507d17e818d1e05ece675e2e32131e77a2b95d5fa235f70d904b8ba7bcf02c accepted_idfull_match=False accepted_id128_match=True

## Pooled per-face relative outlier screen

RULE: pooled steady wall > median + 3*population standard deviation; cold reps excluded.
FACE_OUTLIERS face=gemma-4-e4b threshold_ms=291.96024192511317 values=NONE
FACE_OUTLIERS face=llama31-8b threshold_ms=273.32087994932925 values=round=stage1/round2:rep=3:wall_ms=277.62793097645044
FACE_OUTLIERS face=llama32-3b threshold_ms=132.47721893063255 values=NONE
FACE_OUTLIERS face=mistral-7b threshold_ms=286.3401171319118 values=round=stage1/round2:rep=1:wall_ms=292.1691539231688
FACE_OUTLIERS face=nemotron-e4b threshold_ms=240.75753720183417 values=NONE
FACE_OUTLIERS face=phi4-mini threshold_ms=181.5017849520696 values=NONE
FACE_OUTLIERS face=qwen35-4b threshold_ms=265.01702951641613 values=NONE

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

ARM stage2/pr-round1:phi4-mini: rc=0 valid=True steady_n=9 median_ms=155.87912406772375 spread_ms=31.08528908342123 default_route=no pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage2/pr-round1:phi4-mini: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1", "MLX_ROCM_R159": "1"} default_route=no
ROUTES stage2/pr-round1:phi4-mini: 0:803.1987559515983:0/125/0:CHURNED,1:155.87912406772375:125/0/0:CHURNED,2:144.53417202457786:125/0/0:CHURNED,3:150.11559007689357:125/0/0:CHURNED,4:149.9389458913356:125/0/0:CHURNED,5:155.89232789352536:125/0/0:CHURNED,6:175.6194611079991:125/0/0:CHURNED,7:157.16028911992908:125/0/0:CHURNED,8:154.05206382274628:125/0/0:CHURNED,9:164.2097970470786:125/0/0:CHURNED
RELATIVE_OUTLIERS stage2/pr-round1:phi4-mini: threshold_ms=181.55076284441265 values=NONE
PINS stage2/pr-round1:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False

ARM stage2/pr-round2:phi4-mini: rc=0 valid=True steady_n=9 median_ms=153.11214397661388 spread_ms=14.009967213496566 default_route=no pin=ACCEPTED_STREAM_CLASS_MATCH
ENV stage2/pr-round2:phi4-mini: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1", "MLX_ROCM_R159": "1"} default_route=no
ROUTES stage2/pr-round2:phi4-mini: 0:765.7221360132098:0/125/0:CHURNED,1:146.97097591124475:125/0/0:CHURNED,2:160.98094312474132:125/0/0:CHURNED,3:148.18233996629715:125/0/0:CHURNED,4:151.30953094922006:125/0/0:CHURNED,5:152.26169396191835:125/0/0:CHURNED,6:153.11214397661388:125/0/0:CHURNED,7:153.95117294974625:125/0/0:CHURNED,8:153.26209808699787:125/0/0:CHURNED,9:153.9493699092418:125/0/0:CHURNED
RELATIVE_OUTLIERS stage2/pr-round2:phi4-mini: threshold_ms=164.40512063282068 values=NONE
PINS stage2/pr-round2:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False

ARM stage2/r159-round1:phi4-mini: rc=0 valid=True steady_n=9 median_ms=138.3508739527315 spread_ms=7.750958204269409 default_route=no pin=CORRECTNESS_REGRESSION_STREAM_MOVE
ENV stage2/r159-round1:phi4-mini: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1", "MLX_ROCM_R159": "1"} default_route=no
ROUTES stage2/r159-round1:phi4-mini: 0:751.0152389295399:0/125/0:CHURNED,1:133.29080096445978:125/0/0:CHURNED,2:141.0417591687292:125/0/0:CHURNED,3:140.7181080430746:125/0/0:CHURNED,4:134.9339629523456:125/0/0:CHURNED,5:136.01591298356652:125/0/0:CHURNED,6:137.8802629187703:125/0/0:CHURNED,7:138.3508739527315:125/0/0:CHURNED,8:138.9680439606309:125/0/0:CHURNED,9:140.27354307472706:125/0/0:CHURNED
RELATIVE_OUTLIERS stage2/r159-round1:phi4-mini: threshold_ms=145.99069590883786 values=NONE
PINS stage2/r159-round1:phi4-mini: output_count=8 stream=8d3892b72d6fff2d logits=6fe69fcffe3f499153cd499fc239710f9d1e783d701e2f1ffc51175046decb74 accepted_idfull_match=False accepted_id128_match=False

ARM stage2/r159-round2:phi4-mini: rc=0 valid=True steady_n=9 median_ms=138.29907588660717 spread_ms=8.054021978750825 default_route=no pin=CORRECTNESS_REGRESSION_STREAM_MOVE
ENV stage2/r159-round2:phi4-mini: mlx_env={"MLX_ROCM_QMM_PATH_TRACE": "1", "MLX_ROCM_R159": "1"} default_route=no
ROUTES stage2/r159-round2:phi4-mini: 0:752.0095808431506:0/125/0:CHURNED,1:132.6129490043968:125/0/0:CHURNED,2:140.66697098314762:125/0/0:CHURNED,3:138.9622502028942:125/0/0:CHURNED,4:134.9537509959191:125/0/0:CHURNED,5:136.58801605924964:125/0/0:CHURNED,6:137.40939111448824:125/0/0:CHURNED,7:138.29907588660717:125/0/0:CHURNED,8:138.60001601278782:125/0/0:CHURNED,9:138.8997428584844:125/0/0:CHURNED
RELATIVE_OUTLIERS stage2/r159-round2:phi4-mini: threshold_ms=145.1659266328365 values=NONE
PINS stage2/r159-round2:phi4-mini: output_count=8 stream=8d3892b72d6fff2d logits=6fe69fcffe3f499153cd499fc239710f9d1e783d701e2f1ffc51175046decb74 accepted_idfull_match=False accepted_id128_match=False

CROSS_BUILD {"cross_build": {"nearest_banked_state": "133.6533", "old_r159_bank_ms": 133.6533, "pr_reference_mean_ms": 149.4292, "pr_rerun_mean_ms": 154.49563402216882, "pre_registered_read": "C9_ROLLBACK_PLAN_CANDIDATE", "r159_mean_ms": 138.32497491966933, "rerun_spread_ms": 16.170659102499485, "spread_vs_pr_reference_ms": 11.104225080330679}, "pr": {"arms": ["stage2/pr-round1:phi4-mini", "stage2/pr-round2:phi4-mini"], "churn_free": true, "mean_round_median_ms": 154.49563402216882, "rc_values": [0, 0], "valid": true}, "r159": {"arms": ["stage2/r159-round1:phi4-mini", "stage2/r159-round2:phi4-mini"], "churn_free": true, "mean_round_median_ms": 138.32497491966933, "rc_values": [0, 0], "valid": true}, "void_control_rerun": {"required_by": "R40e BOARD_WHEEL_MISMATCH", "status": "RERUN_COMPLETED"}}

ASSERTIONS: no percentages; decode frozen; driver DONE present=True.

VOID_OUTPUT_DEFECT: Cloudy R40i ruling 2026-12-21T16:14:32Z; pointer=evidence/p13-1218/VOID-OUTPUT-DEFECT-RULING.md; affected figures are void output defects, not performance results.
