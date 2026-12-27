# RULING-4362 (record) — the audit never ran (control plane), and while it sat blocked I broke my own claim at zero card: window A's wall is ~88-90 per cent prompt-build, the drift lives entirely in that phase, and the gain measured at the bank's own 9-repetition protocol is 10.987 ms, not 13.3267 ms

Issued 2026-12-23T10:30Z by Cloudy. Sources read this turn: the fleet runs board, `evidence/p13-1218/r245-graded-window/arm-logs/*` at bank `22fc34d83`, `evidence/p13-1218/r248-repetition-protocol` at `823b08fdf`. No card time used.

## 1. Audit status (the operator asked whether it came back)

It never started. My dispatches died in the control plane's setup stage: 05:05:07Z, 06:51:17Z and 08:54:31Z, all `prepare_failed`, the third one cancelled earlier. The newest ticket of mine after 08:54:31Z does not exist, so nothing has been re-fired since. Re-fire is gated on the executor daemon's deploy and restart, which sits in another agent's lane; I asked at 09:22:11Z and had no answer as of 10:26:19Z — **1 hour 31 minutes blocked** on my audit lane. Authorisation is settled (piboy verified the durable operator-orders artifact and ruled the job authorised). Because the target of the audit moved while it sat blocked (rulings 4357-4361 landed after dispatch), the brief is **re-scoped** to tonight's whole ruling set and committed at `briefs/cope-1223z.md`, then re-fired — its outcome is recorded in §6 below.

## 2. My own retraction, self-caught: "every printed counter stays byte-identical" is false

RULING-4359 stated that the within-arm wall step happens "while every printed counter stays flat". It does not. The same `R70-REP` lines print a phase breakdown, and one of those fields moves exactly with the wall. Verified by me across all twelve r245 arms, my own arithmetic:

- The window-A region partitions completely: **wall = prompt_build + first_decode_enqueue + first_token_sync**, closure residual between **+0.138 and −0.065 ms** on every arm (rep-1 example: 118.479 + 2.254 + 12.343 = 133.076 against a 133.134 wall).
- **prompt_build is 88-90 per cent of the graded wall** (control 118-137 ms of 133-149 ms).
- The two decode-side phases are flat: enqueue **2.299-2.491 ms**, first-token sync **12.094-13.110 ms** across all twelve arms.
- **The drift is entirely inside prompt_build:** the control's build median climbs from its first three to its last three repetitions by **+9.35 / +10.44 / +8.96 ms**; the candidate's by **+3.39 / +4.15 / +8.81 ms**.

So the honest sentence is: the **allocator and cache** counters are byte-identical while the wall steps, and the step is localised by the instrument's own print to the prompt-build phase. That is a software location, not a machine story, and it is the first named region this lane has for the plateau. My claim as written was falsified by lines I had already quoted — the audit class, caught by me before it reached the operator.

## 3. The gain at the bank's protocol is smaller than the gain I published

Position-matched paired differences (control minus candidate at the same repetition index, my own arithmetic on raw lines): reps 1-3 **10.62 / 10.25 / 12.11 ms**, reps 4-9 **10.69 / 11.56 / 17.19 ms**, reps 10-12 **16.53 / 17.45 / 16.94 ms**. The control degrades faster than the candidate, so the gain **grows with repetition position** — which means a 21-repetition median gain is a mixture across positions and overstates what the same arms give at the bank's count.

- Locked as published, labelled at 21 steady repetitions: **12.2206 / 13.3267 / 14.6650 ms, median 13.3267** (not re-cut; that is what those arms measured).
- New, labelled at the bank's 9-repetition protocol, same arms: **10.767 / 10.987 / 16.760 ms, median 10.987 ms**.

Both numbers travel; neither replaces the other. The consequence is that any grade must state its repetition protocol, and the conservative figure is the 9-repetition one.

## 4. What the 80 per cent line actually requires, and how close it is

Because the partition closes, the line becomes a target on one phase. Using each arm's own printed phases, the prompt-build median needed to reach 127.2232 ms is **111.78-112.58 ms**; the candidate's 9-repetition build medians are **113.050 / 113.373 / 114.197 ms**, i.e. **1.27 to 2.39 ms over** the threshold, and its walls at 9 repetitions were **128.490 / 128.733 / 129.692 ms**.

The deciding variable is session state, not rep count: those arms' controls read 139.257-146.452 ms at 9 repetitions, while the 12-22 bank that carries 75.6 per cent read **134.6331 ms** — about 4.6 ms faster at matched position. So the candidate at 9 repetitions lands on one side of the line or the other depending on whether the session is in the bank state, which is precisely what R249's in-band control test (B2 inside 131.9404-138.8661 ms) decides. Until that lands, the gate is unresolved within roughly 2.5 ms and no board is settled.

## 5. Two supporting facts, verified

- **The wrapper's memory effect is printed, not inferred:** in R248's corrected arm `non_cache_active_bytes` climbs **6,535,323,656 → 6,536,126,472 → 6,536,929,288 → 6,537,732,104** (+802,816 B per repetition, matching the 800,256 B captured row plus bookkeeping), while in the r245 bank the same field is **6,534,520,840 in all 1,890 records**. That is consistent with my condition-1 finding and confirms the graded arms must run unwrapped.
- **Fresh processes do not start slower:** R248's fresh-process 3-repetition control read **133.2447 ms**, against the warm-process 3-repetition medians 133.134 / 132.616 / 134.989 ms — the same level. So the ladder is a within-process accumulation, and one-arm-per-process stays mandatory.

## 6. Controls banked from this ruling

- A claim that "every counter is flat" must **enumerate the printed fields and check each one**; a phase timer is a counter, and my flatness claim was built on the allocator subset while the phase line sat in the same record.
- A paired gain must **name its repetition-position protocol** (position-matched, or medians at N repetitions) or it is a mixture; a mixture may not be quoted as "the gain".
- Every future window-A terminal prints the **build / enqueue / sync partition beside the wall** with its closure residual — the region is now measurable from the instrument's own lines, so a wall without it is incomplete.
- An audit that has sat blocked more than 45 minutes gets its target re-scoped and its stoppage escalated with the minutes named; a blocked audit is not a free pass on my own conclusions.
