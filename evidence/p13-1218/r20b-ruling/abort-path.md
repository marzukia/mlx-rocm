# Abort-path correction

Cloudy's file-only record item identifies profile-split2-attempt1 stopping after the control arm without a native abort line. The recorded cause is `control_logits_pin` under the profiled-instrument exception; the unprofiled admission gate remains authoritative.

The launcher now tracks `active_phase` and emits `R20B-PHASE-ABORT` on cap, hard-failure, and unexpected-exception paths. The original session log is preserved as `session.log.pre-abort-correction`; the copied bank log carries a clearly labelled reconstructed abort record. No GPU run or new measurement is added by this correction.
