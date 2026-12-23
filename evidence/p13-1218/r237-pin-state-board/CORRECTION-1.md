# R237 correction 1

ATTEMPT=1; STATUS=GATE_FAIL; ACTUAL_ARMS=1; ELAPSED_S=1.8131689759902656; FIRST_FAILED_ARM=warmup-pin-on-phi4; GPU_WORK=NOT_STARTED. The log ends at `RuntimeError: R70 requires the default pin`; the original probe rejected the explicit default-pin environment value before model execution. The engine switch and binary were already proven present by `PIN-SWITCH-PROOF.md`.

CORRECTION=Use `scripts/r237_probe.py`, a copy of the same R70 probe with only the pin-value guard relaxed to accept `default`, `0`, and `1`. Pin-on uses the configured `default` value; pin-off uses `0`. The prompt payload, output gate, wheel digest, product code, and measurement repetitions are unchanged. The driver still requires the binary's own `[pin-debug] INJECT-POINT ... enabled=0|1` line in every arm and records `PIN_STATE_UNPRINTED` as a failed arm when it is absent.

CORRECTION_ROUND=1; SYNTHETIC_SIX_ARM=PASS; MISSING_PIN_STATE_GATE=PASS; NO_REBUILD=true; NO_THIRD_ATTEMPT=true.
