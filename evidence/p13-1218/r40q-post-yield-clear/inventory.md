# R40q paired window-B post-yield-clear record

STATUS: R40Q_PAIRED_WINDOW_B_MEASUREMENT; READ_A=FIRED; ALL_ARM_GATES=PASS; DECODE=FROZEN; BUILD=NOT_RUN; PR=NOT_OPENED; MERGE=NOT_OPENED; VLLM=UNTOUCHED.

## Cloudy arithmetic correction

AUTHOR=CLOUDY. The prior offset-added figures are deleted from current accounting. The observed gap is 17.0055 ms on the fast state and 16.21-17.69 ms on shipping. The second generated token measures 6.5615 ms, or 38.6 percent. The extra post-yield clear analogue of 7.1316 ms brings the accounted share to 13.6931 ms, or 80.5 percent, leaving 3.3124 ms in callbacks, generator teardown, and extra stream/bookkeeping calls. Window figures remain graded by their own instruments until the operator picks one; no window percentage is restated here.

## Measurement and gates

The preserved window-B driver is `r70_probe.py` with MD5 `5d146fba2cac726ffa50c913740d6821`. Six arms ran in three control/suppressed pairs: two fast-state rounds on wheel `0af191d941185962de2ba32eb3b8503f` with `MLX_ROCM_R159=1`, and one PR round on wheel `637ff91e27b1ed966bec41335bd6e674`. Each arm had ten reps, cold rep zero excluded, steady `n=9`, one arm per process, and `TMPDIR=/var/tmp`. The session took 33 seconds with `rc=0`, `failed=0`, and `cap_stopped=0`. Every arm passed its output, pin, wheel, prompt, residency, and eviction gates; evictions were zero in all 60 reps.

| Pair | Wheel | Control median ms | Suppressed median ms | Control minus suppressed ms | Read branch |
|---|---|---|---|---|---|
| fast-r1 | restored | 139.70037014223635 | 130.989755038172 | 8.710615104064345 | a |
| fast-r2 | restored | 137.7709850203246 | 131.4592349808663 | 6.311750039458275 | a |
| pr-r1 | PR | 153.1219449825585 | 147.11497002281249 | 6.006974959746003 | a |

The fast mean control-minus-suppressed delta is 7.51118257176131 ms. Both fast rounds and the PR pair are within 3 ms of the 7.1316 ms analogue, so read (a) fired. The ordered accounted fraction is 80.5 percent with a 3.3124 ms remainder. The measured deltas remain above as context; no third variant was ordered.

## Fork and guard provenance

The suppression is an applied edit in a stamped copy of the installed dependency, not an edit to the installed file and not a `.patch` file. The installed `generate.py` MD5 is `b6d0fc6763a7cabedff830e8ea7ab1e7`; the stamped executed copy MD5 is `8de9b412dcb5c37f8de3fea5184b741f`. Each suppressed arm printed the installed and executed MD5s, the guard grep line, an import-time `R40Q_GUARD_FIRED` marker, and one `R40Q_GUARD_FIRED_EXECUTED` marker at the suppression site before the first `R70-REP` record. The diff hunk is `diff-hunk.txt`; full counts and raw results are in `analysis.json` and `raw/`.

## Open decision

The operator's window choice remains pending. No PR, merge, origin/main push, build, or vLLM change was made.
