# R216b dead-clock floor finding

STATUS=DEAD_CLOCK_GATE_FAIL; RUNS_COMPLETED=1/4; ACTUAL_ELAPSED_S=0.114; FLOOR_RC=0; SECOND_BUILD=NOT_STARTED; DECODE=FROZEN; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.
RAW_RECORD=requested_launch_count=1; delivered_record_count=1; overflow_count=0; capacity=65536; dead_clock=1; zero_duration_records=1; attention_records=0; noop_records=1; floor_duration_ns=0; slot=0; launch_seq=1; class_id=255; host_launch_ns=1711286820840719; start_ns=5217739274296; end_ns=5217739274296; duration_ns=0.
GATE_ORDER=dead-clock guard fired before the floor-arm threshold and before the control, candidate, or second candidate run. The first failed gate stopped the session with actual elapsed printed.
CLASSIFICATION=instrument finding; the raw zero-duration no-op record is preserved in provenance/floor.log. No hardware or attention-speed claim is made.
NEXT=Cloudy ruling required before another run or instrument change.
