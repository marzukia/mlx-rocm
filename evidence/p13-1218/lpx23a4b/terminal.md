# ROUND 23 attempt 4B sequential terminal

Attempt label: 4B; own START stamp 08:19:14; original session label attempt=4 corrected by Cloudy cope-check 4120 at 08:52Z.

Provenance: clean worktree tip b954f78; tool md5 7f26a3220276660525709c268d528588; wheel .so md5 7f741814096164ab1883328c11882965; reference server md5 3c1f5c632b780f3ec521526ed8a96f6b; GGUF md5 638ab78d9a60d636c768b0f0dbf9dcf7. Configuration overrides=none; BOX_NAME came from the environment. The reference server was stopped before the application phase started.

Machine time from the session logs: attempt 1 = 10 s, attempt 2 = 11 s, attempt 3 = 10 s, original sequential pass = 13 s, corrected pass = 14 s. Total across the five processes = 58 s. Attempts 1–3 were failures; the original sequential pass had the two instrument defects named in its attempt record; the corrected pass returned rc=0.

PHASE R: 10 measured prompt-only reps after two warmups. Every request returned prompt_n=978 and cache_n=0. Measured prompt_ms values were [89.688, 90.258, 90.400, 90.528, 90.670, 90.530, 90.445, 90.623, 90.729, 90.846] ms. Steady median = 90.529 ms; spread = 1.158 ms. The reference median is outside the frozen-anchor band, so Cloudy publishes the graded anchor percentage and the same-session ratio separately, labelled session state. No percentage is computed here and the anchor is not re-pointed.

PHASE O: rep 0 was cold and excluded. The 10 walls were [735.015, 145.409, 159.423, 156.893, 151.093, 150.493, 153.733, 151.590, 154.325, 152.378] ms. Steady n=9 median = 152.378 ms; spread = 14.015 ms. The median is 3.432 ms from the pre-registered 155.81 ms reference, inside the ±20.26 ms band: CONFIRMED; the session-wobble chapter closes. The spread is below the 20.26 ms floor and is not a finding.

ANSWER GATE: the post-timed eight-token full-sequence gate matched the pin exactly: [976, 88835, 540, 52186, 382, 261, 9800, 3675], match=True. No died reps.

CACHE AND ALLOCATOR: timed-rep hits were [0, 125, 125, 125, 125, 125, 125, 125, 125, 125], inserts were [125, 0, 0, 0, 0, 0, 0, 0, 0, 0], and evictions were zero in every rep. Final cache peak = 6272581632 B; max bytes effective = 3147825152 B; effective cap = 6272581632 B. The atexit dump reports hits=1250 because the post-timed output gate contributed another 125 hits; the timed-rep total is 1125. malloc_failures=0; active_cache_peak=16132765176 B.

VRAM: total = 17095983104 B. After reference shutdown and immediately before the application phase, the shell read free = 17036066816 B; the Python pre-load read was free = 17036001280 B. The engines were not resident together.

No PR, no battery, and no mistral re-run.
