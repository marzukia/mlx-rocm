# Machine time — the K=8192 chunked-reduction route (R198 → R200)

Every elapsed figure below comes from the artifact's own `start_iso` / `done_iso` / `elapsed_s`, read by me in the same turn it is quoted. Attempts that died are listed with what survived. Where a figure is a sum of un-stamped attempts it is labelled, because an un-stamped row is a gap, not a number.

## Card (graphics time)

| run | start | done | elapsed s | rc | what it bought |
|---|---|---|---|---|---|
| RULING 4295 screen control | 2026-12-22T20:06:51Z | 2026-12-22T20:06:56Z | 4.472 | 0 | flag-off wall on wheel 4e145787 (1 s no-op build) |
| RULING 4295 screen chunked | 2026-12-22T20:06:56Z | 2026-12-22T20:07:00Z | 4.025 | 0 | route_proof FAIL, no diagnostic code in that binary |
| RULING 4295 screen session | 2026-12-22T20:06:51Z | 2026-12-22T20:07:00Z | 8.748 | 0 | 2/2 runs, 0/8 card |
| RULING 4298 baseline control | 2026-12-22T20:18:22Z | 2026-12-22T20:18:29Z | 7 | 0 | reconciliation read: 103.150221 ms, logits fa948180, pin db90f032 → NOT_RECONCILED |
| RULING 4298 screen control | 2026-12-22T20:18:40Z | 2026-12-22T20:18:44Z | 4.071 | 0 | flag-off wall 103.232117 ms region, 0 rejects |
| RULING 4298 screen chunked | 2026-12-22T20:18:44Z | 2026-12-22T20:18:48Z | 4.072 | 0 | 878 reject lines, all field=M, observed 978 (753) and 977 (125) |
| RULING 4298 screen session | 2026-12-22T20:18:40Z | 2026-12-22T20:18:48Z | 8.394 | 0 | 2/2 runs, 0/8 card |

Route card total **24.14 s**; timed runs **0**.

## Builds (wall clock, no card)

| attempt | stamp pair | elapsed s | rc | cause / result |
|---|---|---|---|---|
| matrix attempt 1 | none | **un-stamped** | fail | cause unstated in the record — named gap (RULING 4294) |
| matrix attempt 2 | none | **un-stamped** | fail | size-limited temporary disk; fix banked (`/var/tmp`) |
| matrix attempt 3 | none | **un-stamped** | fail | accelerator flag missing, backend symbol unresolvable |
| RULING 4295 probe | 20:06:39Z → 20:06:40Z | 1 | 0 | compile-only probe of the edited file |
| RULING 4295 "full" build | 20:06:39Z → 20:06:40Z | 1 | 0 | stamped `INCREMENTAL_NO_OP_NOT_A_NEW_FULL_BUILD` — certifies nothing about code presence (RULING 4299 control 2) |
| RULING 4298 full build | 2026-12-22T20:14:48Z → 2026-12-22T20:17:48Z | 180 | 0 | real build, wheel 6666c331, source e8f221fb; honest stamps, condition MET |

Earlier fixed-form builds in this campaign: at least **239.054797 s** banked from prior logs; the aliased form **54 s**. The figure I published to the operator at 20:12Z, **544 s (9 min 8 s)** for this route, is a sum whose first three attempts are un-stamped, and that is the honest label for it. With the RULING 4298 build: **724 s = 12 min 4 s of build wall clock, no card spent on any failed attempt.**

## Evening card clock

688.062 s banked at RULING 4291 (the corrected figure) **+ 8.748 + 7 + 8.394 = 712.204 s = 11 min 52 s**. The morning board (7,731 s through 05:42Z) stays a separate clock; no cross-clock day total is published.
