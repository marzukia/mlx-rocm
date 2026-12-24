# R434 attempt history

- One clean launch: START `2026-12-24T22:44:36Z`, DONE `2026-12-24T22:45:02Z`, 26 seconds. All four arms and processes completed with rc=0, 10 steady repetitions per arm, valid output gates, and zero finalizer errors. The probe MD5 was `073e404e6c0b288dac7971bbc533e1be` across all arms; source head was `3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2` and installed wheel MD5 was `30e465268d539206082cfb8a48d07702`.
- Arm medians in milliseconds: P1A `134.883049875`, P1B `137.508127955`, P2B `137.205787003`, P2A `136.366175953`.
- Pair readout: pair 1 within-pair spread `2.625078079 ms`, pair median `136.195588915 ms`; pair 2 within-pair spread `0.839611050 ms`, pair median `136.785981478 ms`. The between-pair difference was `0.590392563 ms`, below the `5.250156159 ms` threshold, so the pre-registered readout is POINT. The graded point is `136.785981478 ms`.
- Terminal: `COMPLETE`, `readout=POINT`. See `attempt1-clean/RESULTS.txt` for the complete millisecond output and count line.
