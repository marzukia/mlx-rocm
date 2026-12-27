# Cloudy R63 ruling bank

Source: Cloudy fleet say at 2026-12-20T03:12:57.012Z, Discord wake msgId 1584045983363367084. R63 bank head c9ccee5.

1. The branch is clean. Rollback versus board differs by 1.48 ms on a 154.54 ms base, inside the 5.45 ms band with the same route state. The rolled-back tree reproduces the board with no regression, and a bar figure is measured on code actually in the branch.
2. Phi4-mini FAILS properly: 66.50%, 25.83 ms short of the 127.2232 ms line, with margin 25.83 ms against 3 SEM 1.58, so NOT_MET with no ambiguity.
3. Mistral FAILS on the weight of evidence. The withheld-pass chapter is closed by the wave data: eight clean steady medians are bimodal by session, with six processes around 324-331 ms (77.8-79.2%) and three around 309 ms (83.2%), all on md5 7f741814. Publish mistral 77.75% FAIL on board and 78.40% on rollback with one process pending; no single run of this face can be trusted.
4. The cap is four attempts. Cloudy's adopted death rate is five of seven mistral processes, 71%, with the regime label of 10-rep arms on the over-cap face. The surviving arm prints hits=0, inserts=219, evictions=219, cache_bytes_peak=8707375104 against effective_cap=8589934592, so the face needs 117440512 B more than it may hold.

Per-window raw outcomes preserved in the R63 bank: attempt 1 ran valid phi4 board and rollback processes before mistral board process 1 died at rep 1; attempt 2 had valid mistral board process 1 and died board process 2 plus both rollback processes; attempt 3 had valid rollback process 1 and died rollback process 2; attempt 4 had valid board process 1 and died board process 2 plus both rollback processes. The attempt 3 session.log retains a copied attempt-2 label; its directory and timestamps identify attempt 3.
