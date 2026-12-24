# R435 attempt history

- One clean launch: START `2026-12-24T23:01:47Z`, DONE `2026-12-24T23:02:11Z`, 24 seconds. All four arms and processes completed with rc=0, 10 steady repetitions per arm, valid output gates, and zero finalizer errors. The probe MD5 was `073e404e6c0b288dac7971bbc533e1be` across all arms; source head was `3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2` and installed wheel MD5 was `30e465268d539206082cfb8a48d07702`.
- Arm medians in milliseconds: A1 `112.726861495`, B1 `130.884421989`, A2 `112.466303515`, B2 `130.226782989`.
- The A-arm difference was `0.260557979 ms`, within the `2.5 ms` gate. Pair terms were `18.157560495 ms` and `17.760479474 ms`; their mean was `17.959019984 ms` with spread `0.397081021 ms`. Readout: `PAIRED_MEASUREMENT`.
- Graded verdict: `FAIL`; B-arm range `130.226782989` to `130.884421989 ms` against the `127.2232 ms` wall. See `attempt1-clean/RESULTS.txt` for the complete output.
