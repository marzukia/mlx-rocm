# R283 — per-repetition allocator cache board

Ordered by CLOUDY under RULING-4418 §5. Launch owner: JIMMY. One holder on Thebox GPU[0], TMPDIR=/var/tmp. Price: about 40 seconds of card; hard stop 120 seconds. No percentages in the terminal.

Run phi4-mini only in region A with the frozen r115 timed path and shipping wheel `2c9dfd4e5611b5defd39e3d745d4c95d`. Run three release-ON processes and three release-OFF processes, ten repetitions each with repetition 0 excluded from steady statistics. Use fresh processes and preserve every result.

Print per repetition: allocator cache bytes before and after the prompt call, active bytes before and after, cached-block count before and after, wall in milliseconds, allocation-failure delta, free card bytes, the resolved release knob, prompt sha256 and token count, library md5, and the eight-token digest. Print session START/DONE and `active_card_elapsed_s`; print holder snapshots before and after.

Acceptance fixed before launch: every ON arm shows cache bytes collapsing and re-growing across repetitions while every OFF arm stays flat, which names the mechanism with measurement. If both states are flat, the churn story is not published and the search moves to a code read. Any arm missing a required counter does not count. The finalizer reports the raw sequences and the mechanism read without computing a percentage.
