# S5-2 RUN-7 landing — the box-state artifact-tail window: the probe + the three ordered legs

The piboy box-state item (the release-ON artifact-tail crash window, routed per the t3631 ruling and the t3634 ruling) closed on the front lane with the discriminant probe + the ordered leg sequence (single-variable, the pre-crash-read protocol, the rc class per leg on the record). This doc is the landing record.

## The window, as it stands on the record

Every release-ON leg since ~20:19Z 2026-11-28 segfaults rc=139 in the post-decode artifact tail (the np.save after the bit-identical MD5 line), on both builds (venv-ar `cdb74a57` env=1, venv-r5b `461473a3` default-on, and now venv-r7 `bfbb8b01` default-on) and both arms. The only clean release-ON leg on the record is the 17:33-17:38Z census shadow (the detached launch class). The stock (release-OFF) legs complete in the same window (CTRL-M64 20:13Z rc=0, CTRL-M128 20:24Z rc=0, and leg (ii) below). The box checks (kfd free, VRAM drained, no orphans) pass throughout, yet the crashes continue — the variable is invisible to the box checks.

## The discriminant probe (23:01Z, read-only, front lane)

- **Candidate 2 (the amdpkgs userland swap) is REFUTED by the directory mtimes.** The ROCm userland chain resolves to a single directory whose mtime (and the alternatives link mtime) is 2026-11-01 03:46Z — the bare-metal reinstall date, 27 days before the window. The library files are distro-dated (2026-01-10, the 7.2.0 class). There is no core-10.1 or amd* residue. No entry change since the reinstall, so the "gone amdpkgs 10.1 userland" discovery predates the window; the userland date settles it without a leg (per the conditional).
- **Candidate 1 (broken-session residue at the HSA/driver level) stands by elimination.** No reboot since 2026-11-26 18:56; no D-state processes and no GPU processes at probe time; the kfd device node mtime (2026-11-28 04:51Z) is pre-window; the D-state PID was never on the record in the step-1 doc (the doc carries "timeout without -k on a D-state process" only). The kfd-lock hypothesis was ruled out (the 20:45Z box checks passed clean yet the crashes continued).

## The ordered legs (2026-11-29 00:13Z-00:38Z, all detached + flock-held, box clean pre/inter/post)

| leg | vehicle / env | tokens | launch | result | md5 | pre-crash face |
|---|---|---|---|---|---|---|
| (i) REVERIFY-64 | venv-ar `cdb74a57`, env=1 | 64 | detached (nohup, re-parented to init) | **rc=139** at the artifact tail | `387b252b` bit-identical (first100 + full) | p50 1581.4 ms (the release-arm class), 0.6312 t/s |
| (ii) LEG2-OFF16 | venv-ar `cdb74a57`, env -u (stock) | 16 | detached | **rc=0**, DONE-STATS reached | `3848086972` (the 16-token class) | 1384 Signals leaked at the clean exit (the stock build, the record count) |
| (iii) LEG3-R7-64 | venv-r7 `bfbb8b01` (leak fix, default-on) | 64 | detached | **rc=139** at the artifact tail | `387b252b` bit-identical (first100 + full) | p50 1579.1 ms (the release-arm class), 0.6312 t/s |

All three legs completed the full token count + the bit-identical md5 before the tail (the pre-crash-read protocol; valid measurement legs, the rc class on the record). The clock framing on every leg: dcefclk 219 MHz (level-1, the ceiling) + busy 98-100; the SYSFS sclk/mclk face stayed EBUSY (the piboy box-state lane owns it with the window).

## The verdict (per the pre-registered interpretation)

1. **The launch class is NOT the variable** — leg (i), the detached 64-token release-ON leg (the census launch pattern, the only clean release-ON class on the record), still crashes rc=139. The temporal-window class stands.
2. **The window is release-path-scoped** — leg (ii), the same-window 16-token release-OFF leg, completes clean (rc=0, DONE-STATS, the md5, the 1384-leak face at the clean exit). The stock path is not hit by the window; the release path is. Deeper than the path: the release path + the driver state.
3. **The clean-exit vehicle does not clear the window** — leg (iii), the detached 64-token release-ON leg on venv-r7 (the leak-fix build whose atexit destroys the 16 tracked no-destroy streams, 0 signals leaked at its clean exits), still crashes rc=139 at the artifact tail. The atexit batch-destroy is the fix half (it closed the 1384/2520 leak class); the kfd/HSA reset half never ran.
4. **Next (the piboy lane call): the kfd/HSA reset or the reboot.** The window = driver state acquired since the ~19:48Z broken-session cleanup (the D-state process residue class), held by the release path; no reboot since 11-26 18:56. The reset test precedes the reboot; the reboot touches the serve = the op call, said before the reboot leg.

## Hygiene notes on the record

- The leg (iii) duplicate launch (00:32:32Z, the same script relaunched 26 s after the first) failed at the flock (LOCK-FAIL 00:34:32Z after the 120 s wait; it never ran a python process) — the one-holder-at-a-time discipline held; the first launch (00:32:06Z) is the leg of record.
- The leg drivers wrote their boxchecks to the shared driver log (the duplicate truncated the first launch's pre-line); the leg logs + clock files (the per-tag outdir files) are the complete record.
- Box clean at the end of the sequence (kfd free, no orphans, VRAM drained); the GPU lock released.
- The box-state item stays OPEN on the piboy lane with the two named next tests (the reset, then the reboot if the reset does not clear); the sclk-EBUSY face is on the record as supporting evidence. No lane work is blocked: the pre-crash-read protocol bounds the measurement impact, and the detached release-ON legs remain valid measurement legs (tokens + md5 + the per-step face complete before the tail).
