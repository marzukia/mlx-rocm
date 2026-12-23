# R234 correction 1

ATTEMPT_1_RAW_STATUS=COMPLETE; GRADED_CONTROL=INVALID_FOREIGN_OCCUPANT_NOT_DETECTED; ACTUAL_ARMS=10; ELAPSED_S=69.08625245816074. RAW_SNAPSHOT_NAMES_PID=2565177; PROCESS=python; GPU_S=1; VRAM_USED_BYTES=148963328; BOTH_RENDER_NODES_OPEN=renderD128,renderD129.
DEFECT=the default csv.reader did not skip the space after the comma in rocm-smi --showpids --csv output, so the raw PID line was present but occupants remained empty and the foreign-occupant stop did not fire.
CORRECTION_1=use csv.reader(..., skipinitialspace=True), then run only a fresh-root no-work dry run. The foreign occupant remains present; do not re-run through it. NO_GRADED_VERDICT; NO_THIRD_GPU_SESSION_WITHOUT_ROUTING.
