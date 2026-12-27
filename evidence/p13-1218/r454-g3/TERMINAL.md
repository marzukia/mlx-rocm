# R454 G3 launch-count re-test

CAPTURE GATE FAILED; NO LAUNCH-COUNT VERDICT. Both processes aborted with rc=134 and wrote no result JSON.

The failure is hipHostMalloc (host shadow): operation not permitted when stream is capturing, raised at r449_decode_probe.dry.py:393 during the capture arm. The runner session ended before its DONE stamp; no elapsed time is claimed.

The original R449 signal remains UNJUDGED. This attempt is preserved separately and is not retried as a graded arm.
