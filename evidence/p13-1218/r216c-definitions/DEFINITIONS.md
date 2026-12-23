# R216c definitions and run order

STATUS=APPLIED_BEFORE_RUNS; NO_REBUILD=true; DURABLE_LIBRARY_MD5=82584aa6896de84fa323984c00279cec; RUNS=3; CARD_HARD_STOP_S=60; DECODE=FROZEN; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED. SOURCE=RULING 4325; wake msgId=1585109052957008043.
FLOOR_DEFINITION=no-op class alone passes below 10,000 ns; zero is allowed and expected; dead_clock carries no information in the floor-only population.
CANDIDATE_DEFINITION=attention-only process passes when dead_clock is 0 and at least one attention record has non-zero duration; all-zero attention durations are the only genuine dead-clock read.
TICK_DEFINITION=smallest non-zero gap between consecutive sorted device clock values is the tick lower bound; publish it beside every share and disclose when it exceeds 1 per cent of the attention interval union.
RUN_ORDER=flag-off paired control, instrument-on candidate, second instrument-on pass for record-count cross-check. No floor run and no rebuild. Gates remain requested versus delivered with overflow zero, paired inflation at or below 0.5 ms, per-class wall ceiling, then ratio against the run's own excess-derived bar, with coverage and tick bound beside it. Product output stream and answer must match the control.
DRIVER=scripts/r216c_driver.py implements these definitions and the 60 s three-run budget. AST parsing passed before the definitions commit.
