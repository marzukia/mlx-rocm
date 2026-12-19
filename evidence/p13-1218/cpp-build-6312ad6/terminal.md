# C++ wave build boundary terminal

The C++ wave was built from source commit 6312ad6 in a separate detached worktree and a separate venv. The first attempt was stopped cleanly when Cloudy moved the build behind ROUND 21; its log is preserved as aborted.log and no result is claimed from that attempt. The resumed build ran after the ROUND 21 bank at ad2dd42 and returned rc=0. The smoke test bound HIP device 0 and printed kernel ok, sum=0.

The pre-boundary Round 20 wheel remains unchanged at .so md5 7d405d81a21a00659cf1dc50689459d8. The new post-boundary wheel is .so md5 7f741814096164ab1883328c11882965. ROUND 20 and ROUND 21 walls are pre-boundary and are not mixed with a post-boundary wall.

The build and aborted logs are path-clean. MANIFEST.md records their md5s and both wheel boundaries. No percentage against the anchor is reported.
