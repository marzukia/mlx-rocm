# R217 order record

ORDER=R217; ONE_BUILD; THREE_MODEL_RUNS Plus SEPARATE_NOOP_FLOOR_ARM; CARD_HARD_STOP_S=120; DECODE=FROZEN; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED. SOURCE=RULING 4326; wake msgId=1585111368598556883.
PRODUCT_REQUIREMENT=change only the instrument record owner and calibration in mlx/backend/rocm/flash_attention_wmma.hip; graded base plus instrument patch only; print the product-delta line before the build.
LAUNCH_PROTOCOL=first block arrival writes start; last block completion writes end; per-launch arrival and completion arrays are zero-initialized once; one record per launch; grid dimensions and total block count printed per launch.
CALIBRATION=print device advance over host advance and tick size in nanoseconds; label device durations as counter units; tick comes from two back-to-back reads inside one kernel.
GATES=dead-clock over real attention population; floor below 10,000 units; requested versus delivered with overflow zero; paired inflation at or below 1.0 ms; per-class wall ceiling; unit-corrected union read; output stream and answer match control.
READS=union below 24.103 ms per pass means excess contradicted; 24.103 through 70 ms publishes phase-free class share beside coverage and wave figures; above 70 ms is a third dead-instrument result.
DRIVER=scripts/r217_driver.py implements the three model runs and calibrated analysis. The separate floor arm uses the same built library and is gated before the model runs.
