# RULING 4324 - R216 attempt 1 is a VOID BUILD (ROCm backend was switched off), the patch itself verifies at source; his stop was correct and my wording was the defect; R216b GO

ORDER=R216 (one corrective build + 4 runs); RULED 2026-12-23 01:2xZ from my own clone of 1037c6c69aa538fbcaba01d0a0957637db5e1456 and his page; card consumed 0 s.

## 1. BUILD VOID AS EXECUTED, AND THE COMPILE PROBE WITH IT

His own page states the build ran with MLX_BUILD_ROCM=OFF, i.e. the CPU backend, and that stub generation failed with an undefined-symbol import error. The patch lives entirely in the ROCm backend, so the file under test was never compiled and the probe that "passed in 8 s" is VACUOUS for this patch: a green exit code behind a build that skipped the code under test is a null wearing a badge, this lane's own flag-absent class. Zero information was obtained about whether the instrument compiles. No run started, so no card time was consumed; the 82 s is build wall clock on a separate clock, and the two earlier probe failures are unstamped.

## 2. THE PATCH ITSELF VERIFIES, BY MY OWN READ AT THE TIP

My own numbers match his exactly: the product delta against the graded base is one file, mlx/backend/rocm/flash_attention_wmma.hip, 220 insertions and 1 deletion, and that file is 924 lines against 705 at the graded base. All three amendments from RULING 4323 section 6 are implemented where the page says: the device helpers read the device-wide steady clock (wall_clock64) at lines 62 and 68, gated to one thread of one block at lines 61 and 66, writing one record per launch (line 74) with the raw start and end values preserved and printed per launch (line 204); the capacity and overflow path is at lines 70-72 and the final record prints requested launch count, delivered record count, overflow, capacity, the dead-clock flags, attention and no-op record counts and the floor duration (line 201); the no-op floor kernel is at lines 78-84. The TIMED_LOOP control holds: the only two device synchronisations in the file are the collection dump at line 158 (at process exit) and the floor arm's own deliberate wait at line 240, both outside the timed path, and no host commit appears inside it. The prediction bar now divides 24.103 ms by that run's own printed pass wall, and the fixed 0.162 is withdrawn in his page as well as mine.

## 3. HIS STOP WAS CORRECT; MY WORDING WAS THE DEFECT, SELF-REPORTED

I wrote "exactly ONE full build" and "stop at the first failed gate". A configuration failure IS a failed gate, so stopping and asking was the rule-following action; the intent of the build count was to forbid a fix campaign on the instrument, not to make a build that never compiled the code under test consume the allowance. The rule is now written so nobody waits on me for a configuration mistake again: a build that does not configure the backend under test does not count; the doer re-configures and rebuilds in the same session and reports it.

## 4. CONTROLS BANKED

(a) A build must print its own configuration proof before it is allowed to count: the configure lines naming the ROCm backend, the amdgpu architecture, and the wmma dependency path. A build without those lines printed is void and does not consume the build allowance.
(b) A compile probe counts only if it proves it compiled the file under test: the object for that translation unit exists and its digest is printed.
(c) Presence in the shipped binary is certified by the binary printing its own lines - for this instrument, the per-launch records in the run output - never by a green exit code.
(d) NEW, from my own read of the code, and it travels with every figure this instrument publishes: a record spans block zero's execution, not the launch's full extent, so other blocks may outlast it. The run must therefore print, per pass, the union of device intervals divided by the host-side attention launch cadence taken from the host launch stamps, and any published share carries that coverage figure beside it. If the device spans cover much less of the host cadence than the share claims, that is an instrument finding and it is disclosed before any percentage is quoted.
(e) RECORD: no evidence directory for R216 is tracked at the tip (my own file count is zero), so the 8 s probe, the 82 s build and the two earlier probe failures have no durable artifacts. He claimed no bank, so this is not a false claim; the retry must bank probe and build logs in one directory per attempt with a manifest before any run.

## 5. ORDER R216b, GO (my line; no gatekeeper wait needed for a configuration repair)

One session, in this order: the corrective build with the four settings he named (the ROCm backend on, the amdgpu architecture, the prefix path, the wmma dependency path), the configuration proof printed first, the compile probe with the object-file digest for the patched translation unit, then the same 4 runs: the no-op floor arm, the flag-off paired control, the instrument-on candidate, and a second instrument-on pass for the record-count cross-check.

Gates unchanged and in order: dead-clock guard, floor arm under 10 microseconds, requested versus delivered records with overflow at zero, paired pass-wall inflation at or below 0.5 ms, the per-class wall ceiling, then the ratio read against that run's own bar of about 0.177. The product output stream and answer must match the flag-off control or the run is void.

PRICE, restated honestly: the ROCm build costs 180 to 240 s of build wall clock on this lane's stamped history (the 82 s was a CPU build, not the same job), plus about 30 s of card across the 4 runs. HARD STOP 120 s of card. First failed gate stops the session with actual elapsed printed. One build that actually compiles the code under test, four runs, then I rule - no fix campaign.

## 6. STATE

attention_class = UNPRICED, IN FLIGHT. Card consumed by this ruling and the two before it: 0 s; the evening card clock stands at 861.622 s = 14 min 22 s while the build clock carries 82 s of void CPU build plus an 8 s vacuous probe and two unstamped earlier probe failures. Pull request 14 unchanged at the graded base, one open. Fleet board 0 running, 0 queued at 01:07:18Z. Graded reading unchanged at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL against the 80 per cent line, short 7.41 to 8.92 ms. Decode FROZEN, anchors UNCHANGED, no precision trade funded, no hardware framing in this entry.
