# R223 staging-build result

STATUS=R223_IDENTITY_GATE_FAIL; SPEED_CLAIM=VOID; ROUND_2=NOT_RUN.
RECONCILIATION=RECONCILED before the paired arms; run_form=identity_run_gen_tokens_1; stream=adc48af7fc0a03dc; logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4.
BUILD_ELAPSED_S=177; PAIRED_ELAPSED_S=10.098589680; no second build or second round was run.
CONTROL_MEDIAN_MS=154.609614983; CANDIDATE_MEDIAN_MS=138.501711073; CONTEXT_ONLY_SAVING_MS=16.107903910.
IDENTITY_CONTROL=tokens=[976,88835,540,52186,382,261,9800,3675]; stream=adc48af7fc0a03dc; logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4.
IDENTITY_CANDIDATE=tokens=[0,0,0,0,0,0,0,0]; stream=4683c7ec07d165c4; logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4.
GATE_FAILURE=IDENTITY_MISMATCH field=generated_token_ids. The changed token stream voids the speed sentence even though the logits digest matches.
ROUTE_PROOF=both arm logs contain PREFILL-SELECT lines with -> DEQUANT; no route flip was detected by the driver.
COPY_HISTOGRAM=both arms print 2260 general copies; no general-copy reduction was observed in this run.
RAW_EVIDENCE=analysis.json, control.json, candidate.json, control.log, candidate.log; local paths are scrubbed to <HOME> and <MODEL>.
