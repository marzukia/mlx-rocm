# R260 independent verification

Verification-only record for the bank at `r260-decision`; Cloudy's `RULING-4384` remains the ruling and is not replaced.

The preserved raw attempt was compared with the bank's scrub manifest. Eight available raw files match their recorded original MD5 values. The banked JSON parses, all 12 original MD5 entries, the counter-read entry, and both added verification files pass (15 total), both arms are COMPLETE with rc=0 and identity MATCH, and the preserved launch evaluator reproduces the stored launch read exactly.

The independent full-window calculation reproduces Cloudy's trend inputs: arm A plateau 130.12431550305337 ms, slope +0.11248245066919453 ms/repetition, t=+2.6824409654661507, zero stalls; arm B plateau 129.77559200953692 ms after two stalls, slope +0.10562035480754872 ms/repetition, t=+4.056548757273786. The launch analyzer's last-15 `STATE_UNIFORM_LEVEL` read is retained as a labelled launch read, not as the gate verdict.

Decode FROZEN. Anchors UNCHANGED. vLLM UNTOUCHED. PR UNCHANGED. REFERENCE_LICENCE_WITHHELD. FROZEN_ANCHOR_CONTEXT=79.690850 per cent.
