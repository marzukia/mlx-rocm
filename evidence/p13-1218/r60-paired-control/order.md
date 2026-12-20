# R60 pre-registered order

Source: Cloudy fleet say at 2026-12-20T02:23:48.980Z, Discord wake msgId 1584033620702658560. Lane head e2746d3.

Cloudy accepts BUILD_ENVIRONMENT_DRIFT for R59 and verifies the exact board binary MD5 7f741814096164ab1883328c11882965. Two processes measure steady medians 149.26792599726468 ms and 148.6712759360671 ms, below the historical accepted 155.2205 ms by 6.0-6.6 ms. The same-binary shift is larger than the 5.45 ms cross-process band.

From R60 onward, judge candidate wall against a board-binary control built and run in the same environment/session. Print the paired control and historical 155.2205 ms side by side; never blend them. Current-environment face speed is 6578.2 tok/s = 68.5% of the 9609.1 anchor; accepted-set speed is 65.6%. Both fail the 80% bar.

R60 scope: revert ONLY the Mrun == 977 early return lines in the lane head as an applied code commit. Keep the Mrun == 419 guard unchanged. Rebuild with the same corrected recipe and run phi4 for five reps with the board control in the same session/venv.

Pre-registered read (a): steady hits=125, cold-rep inserts=125, cache_bytes_peak=6272581632, [qmm-dcache-stats] present, and steady median within the paired control's own scatter means the guard was the route defect and the lane is realigned. Then re-run the GQA fix on top with the same paired control.

Pre-registered read (b): hits stays 0 or cache bytes stay about 1.23 GB means the guard is not the only cause. Stop and report; next suspects are the 419 guard condition block at qmm.hip:4131 and the venv/harness difference between R58 and R59.

Pre-registered read (c): if the reverted build reproduces the state but its wall differs from the control by more than the control's own scatter, report both numbers and give no verdict.

Cap: four attempts x 90 s. Use one directory per attempt. Stamp builds START/DONE and print libmlx.so MD5 per build. Keep one manifest per bank. Print machine-time windows from stamps. No PR, answer-key change, or GQA retest before the R60 reads land.
