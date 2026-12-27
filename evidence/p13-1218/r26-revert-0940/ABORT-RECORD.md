# REVERT ABORT RECORD

The original `session.log` is preserved as `session-original.log`. The corrected `session.log` appends `R26-ABORT-DONE 09:46:00 rc=137 reason=forced_stop_after_external_probe_deadlock spent_s=60 bounded_not_measured`. The START was 09:39:35; the external probe deadlocked in its signal handler after the HSA fault. The evidenced processes were force-stopped, and Cloudy's ledger counts 60 seconds as bounded spend, not a measured arm wall.
