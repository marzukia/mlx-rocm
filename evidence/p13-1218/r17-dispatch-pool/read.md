# R17 dispatch-pool no-card read

STATUS: PRE_AUTHORISED_BECAUSE_R16_FINISHED; NO_CARD; NO_BUILD; NO_GPU_RUN; PRICED_MEMBER_IDENTIFIED; AWAIT_CLOUDY_RULING.

## Banked pool and counts

- The R6 partition gives our wall `150.62 ms`, kernel time `130.72 ms`, and non-kernel pool `19.90 ms`; the reference gives `92.94 ms`, `86.60 ms`, and `6.34 ms`. The non-kernel gap is `13.55 ms`.
- The R6 steady trace rows contain 1887, 1888, 1894, 1888, and 1894 rows, with median 1888. Cloudy's ordered approximate count is 1886, which is used for the arithmetic below. The reference total is exactly 1155 launches per pass in R146. The excess is therefore approximately `1886-1155 = 731` operations per pass.
- Our average non-kernel cost is `19.90*1000/1886 = 10.551432 us/op`; the reference average is `6.34*1000/1155 = 5.489177 us/op`. These averages are context, not independent dispatch-floor measurements.

## Per-call floors and prices

- The P11.2 banked wrapped-call floor is 11.77 us/call, derived from the 2.3542 ms probe offset over 200 calls. The excess price is `731*11.77/1000 = 8.603870 ms`, which is >=8 ms.
- The P12.1 GPU-side minimum is 5.57 us/op, giving `4.071670 ms`. The P13.1 real-shape slopes span 5.35 to 10.27 us/op, giving `3.910850` to `7.507370 ms`. The R12a7 dummy wrapper plus empty-sync floor is 26.89 us/call, giving `19.656590 ms`; it is an instrument/dispatch upper bound, not a pure GPU launch measurement.
- At our average non-kernel rate, the excess prices as `7.713097 ms`. These floors measure different things and are retained separately rather than averaged.

## Structural member and verdict

- Name: excess-dispatch batching into the existing per-layer chain, removing the approximately 731 excess dispatch calls without assuming a new kernel or changing output.
- The P11.2 floor prices this member at `8.603870 ms`, so it has a >=8 ms ceiling. The dummy-floor upper bound is `19.656590 ms`, capped by the banked non-kernel pool at `19.90 ms`. Individual small-op fusion candidates remain branch items.
- No build is proposed. Any later authorized member must prove bit-identical output and must address the previously banked capture and frozen-index defects before capture can be used as evidence.
- `R17_STATUS=PRICED_MEMBER_IDENTIFIED; MEASURED_SAVING=NONE; AWAIT_CLOUDY_RULING`.
