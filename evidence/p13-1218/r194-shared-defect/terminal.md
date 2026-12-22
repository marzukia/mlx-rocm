# R194 terminal

STATUS=CPU_ONLY_FILE_ANALYSIS_COMPLETE; VERDICT=INDEPENDENT_DEFECTS; READ_A=NOT_FIRED; READ_B=FIRED; BUILD=NOT_RUN; GPU_RUN=NOT_RUN; CARD=NONE; DECODE=FROZEN; PR=NOT_RUN; MERGE=NOT_RUN; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.
ARRAYS=R181_OFF=evidence/p13-1218/r181-20261222/results/logits_session1-off.npy sha256=dcaeed7e7cce2c5d88d9f2074b430425b083400c0f7a6b521de9723c1e0e7f7b; R181_ON=evidence/p13-1218/r181-20261222/results/logits_session1-on.npy sha256=c797d78dafd98fcb13224ee742ace4142ab9e9dc80aa8fd449b7ad7fb07a6e16; R192_RET=evidence/p13-1218/r192-retile-card/attempt1/results/logits_03-retile-unprofiled.npy sha256=240e6d9815aaa7b2c8c9bf697cbb63d0237e6d2cb6fd824d9a4e5bdb0aa0a835; R192_CONTROL=evidence/p13-1218/r192-retile-card/attempt1/results/logits_04-control-unprofiled.npy sha256=dcaeed7e7cce2c5d88d9f2074b430425b083400c0f7a6b521de9723c1e0e7f7b.
PAIR_R181=changed=200064/200064; max_abs=0.45299339294433594; mean_abs=0.04785978656097703; per_row_count=1; row0_mean=0.04785978656097703; block128_mean_std=0.010334676798095535; bf16_within_8=200063/200064; float32_within_8=27/200064.
PAIR_R192=changed=200063/200064; max_abs=0.3186511993408203; mean_abs=0.049312233410046334; per_row_count=1; row0_mean=0.049312233410046334; block128_mean_std=0.002873615477293929; bf16_within_8=200064/200064; float32_within_8=23/200064.
CROSS_PAIR=abs_delta_pearson=-0.03774528236076894; signed_sign_agreement=0.3331883797184901; block128_abs_mean_std_ratio=3.596402121214789; shared_control_array=true.
WORD_STREAMS=R181=adc48af7fc0a03dc both_arms_match=true; R192=adc48af7fc0a03dc both_arms_match=true.
DECISION=READ_B_FIRED; independent defects; K=8192 primary; attention kernel is a separate larger project.
NO_SPEED_SENTENCE; no build, card, GPU run, PR, merge, board relabel, anchor change, or vLLM operation.
