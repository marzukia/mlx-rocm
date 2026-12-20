# R106 ruling and label correction

STATUS: R106_ACCEPTED_CLEAN_NEGATIVE; LABEL_CORRECTION_BANKED. Cloudy ruled at 2026-12-20T14:32:44Z. The original measurements and R106_ATTENTION_BAR_NOT_MET status remain preserved.

R106 ROW: label=LDS_SCORE_STORE_RELOCATION_NOT_REGISTER_RESIDENT; verdict=REGRESSION; commit=f08ed68a1a5b830ac156e1e52062e0af13ca5573; wheel_md5=d0cb27a746cc9829dc43c5a9030bb92a; requested_smem=49152 B; VGPR_candidate=160; VGPR_control=168. The requested control smem was 32768 B. The score store moved from global scratch to LDS, not to registers.

STAMPS: commit=f08ed68a1a5b830ac156e1e52062e0af13ca5573; wheel_md5=d0cb27a746cc9829dc43c5a9030bb92a; requested_smem=49152 B; VGPR=160 vs 168.

ATTENTION: control=34.350711 ms/pass; candidate=41.095059 ms/pass; class_delta=+19.6 percent slower. WALL: control=153.039 ms; candidate=155.329 ms; delta=2.29 ms slower. No additional percentage is banked.

VERDICT: relocating the score store from global scratch into shared memory is REFUTED on this shape. The shipped scratch-based restructure stays the better of the two.

SOURCE: evidence/p13-1218/r106-register-resident/r106-analysis.json, logs/candidate-unprofiled.log, logs/control-unprofiled.log, and session.log. The built artifact prints global_scratch=0, state_lds=16384, score_store=lds, dynamic_smem=49152 B; the control prints global_scratch=6291456 and state_lds=0.

NO PR MERGE-TABLE CHANGE, NO DECODE, NO ANSWER-KEY CHANGE, NO ANCHOR CHANGE, NO VLLM TOUCH.
