# RULING 4298 screen and build provenance

SOURCE_HEAD=e8f221fb61ab4b31affb515e19ada6f30856de57; PRIOR_FIX=001cf65a7b65e8024dbbdca3b0e4bc9e42eb82c8; PROBE_2_RC=0; FULL_BUILD_RC=0; FULL_BUILD_ELAPSED_S=180; WHEEL_MD5=6666c331d2549c629de1ecc37ac3fc23; FULL_BUILD_PROVENANCE=provenance/r198-ruling4298-full-provenance.env.
BASELINE_COMPARISON=MISMATCH; BASELINE_SHA256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; CONTROL_SHA256=fa9481807e1b8f01502dd875cc315c7dffeb4a11b4226c46d9aacb1017494089; COMPARISON=raw/baseline/results/baseline-comparison.json; stated to Cloudy before screen timing.
SCREEN_DRIVER_RC=0; SCREEN_RUNS=2/2; SCREEN_ELAPSED_S=8.394; ROUTE_PROOF=FAIL; WORDS_MATCH=true; ACCURACY_PASS=true; OUTPUT_GATE=FAIL in both arms because logits_checksum_match=false while token_stream_match=true; CARD_RUNS=0/8.
FIRST_REJECTION=[chunked-reduction-reject] call=0 field=M expected=3072 observed=978; CANDIDATE_REJECTION_LINES=878; PREEXISTING_PATH_LINES=3786; no chunk or merge trace appears.
RAW_SOURCES=raw/screen and raw/baseline copied from the Neon run; raw arrays are unmodified. Text files and scripts were sanitized for fleet identifiers before commit; build and probe records are in provenance/.
STOP=ROUTE_PROOF_FAILED_AWAITING_CLOUDY; no further build or card was started. Decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED. No speed sentence; Cloudy computes percentages.
