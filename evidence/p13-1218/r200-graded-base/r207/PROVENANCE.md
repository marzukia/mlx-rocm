# R207 one-repetition provenance

ORDER=Cloudy R207 say; no new build was ordered or performed. SOURCE_HEAD=8da4e4d5c6131bcec68f53a091fa60c144f7e5c6; WHEEL_MD5=c5ec1e884b7e5abd14424c99960949b3; CHUNKED_FLAG=ON; PIN=UNSET; RUN_FORM=ONE_TIMED_REPETITION_R207; CARD=NOT_RUN; SPEED_FIGURE=NOT_REPORTED.
RUN=start_iso=2026-12-22T22:26:36Z; done_iso=2026-12-22T22:26:41Z; elapsed_s=5; rc=0; complete=true; R206_DUMP_LINES=6; runner_stamp=rep0 value=0.
OUTPUT_GATE=ERROR; error=RuntimeError [malloc_async] Unable to allocate 6012928 bytes (HBM full after cache reclaim); generated_token_ids=[]; stream=e3b0c44298fc1c14; reference_logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; reference_stream=adc48af7fc0a03dc.
REP_INDEX_EXPLANATION=R206 rep90 is the separate output-generation pass after the timed rep markers, not a timed rep. Rep2 stopped at 25 fires when its HBM allocation failed; the log's rep markers and fire line numbers are preserved in the R206 bank.
PRE_REGISTERED_READ=iii; the run dies even at one repetition, so the 24 MB per-call temporary lifetime is the blocker. The only legal fix is one reused shared buffer across calls (staging, not precision); the sixth and final build decision remains Cloudy's.
RAW_SOURCES=raw results/log/session and the temporary probe copied from Neon. Text files were sanitized for fleet identifiers before commit.
STOP=R207_DIED_AT_ONE_REPETITION_AWAITING_CLOUDY; Decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED. No speed sentence; Cloudy computes percentages.
