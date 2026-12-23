# R224 two-run diagnostic result

STATUS=R224_COMPLETE; READ=FOLD_BROKE_GENERATION_WITH_COUNTER_OFF; FORK=UNBUILT_IDEA_CLOSED; NO_REBUILD=true; SPEED_CLAIM=NONE_DIAGNOSTIC.
DRIVER=repo path evidence/p13-1218/r223-staging-build/scripts/r223_driver.py at a8c401ed3329f210fb55e427fe93a35f598560e1.
CARD_ELAPSED_S=9.599579780; CARD_LIMIT_S=30; both runs completed with rc=0 and complete=true.
CANDIDATE=instrument OFF, layout flag ON, generated_token_ids=[0,0,0,0,0,0,0,0], stream=4683c7ec07d165c4, logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4, run_form=identity_run_gen_tokens_1, DEQUANT route present.
CONTROL=instrument ON, layout flag OFF, generated_token_ids=[976,88835,540,52186,382,261,9800,3675], stream=adc48af7fc0a03dc, logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4, run_form=identity_run_gen_tokens_1, DEQUANT route present, histogram_general_copies=2260.
READ_BASIS=the candidate is degenerate with the copy counter OFF; the control is clean with the counter ON. The candidate therefore does not keep the graded stream, and fold firing is not proven.
FORK=UNBUILT_IDEA_CLOSED under the pre-registered rule. The lane returns to the accuracy trade, which costs no machine time.
TRACE_NOTE=rocprofv3 produced no CSV in either trace directory. The driver recorded zero trace rows because the files were absent, not because zero launches were measured. trace_counts is NOT a launch or speed result; raw analysis.json is preserved beside this disclosure.
RAW_EVIDENCE=analysis.json, candidate.json, control.json, candidate.log, control.log; local paths are scrubbed to <HOME> and <MODEL>.
