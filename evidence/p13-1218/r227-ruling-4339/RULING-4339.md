# RULING 4339 - R227 attention read ACCEPTED, and my own source check adds a cheaper first candidate: the kernel declares 256 threads and is launched with 128

VERDICT: R227 ACCEPTED. The 9.4x per-launch difference is real and named. FUNDING DECISION: the build order goes to a one-line geometry fix FIRST (my finding, not on his page), with his candidate A queued behind it. Card this ruling: ZERO. Build this ruling: ZERO.

## Verified by me at the source and by my own arithmetic

- His clean basis closes exactly: 42.826647 / 31 = 1.3815047384 ms per launch; 9.413508 / 64 = 0.1470860608; gap 33.413139 ms per pass; per-launch gap 1.2344186776; his "gross 31-launch ceiling" 38.266979 = 31 x the per-launch gap, and he refuses it as an attribution because the reference runs 64 launches on different work per launch. Correct handling, and the populations are not blended.
- Need targets close: 42.826647 - 8.92 = 33.906647 and - 7.41 = 35.416647, so his prediction A of a per-launch 1.0937628 follows by division.
- THE BANKED GEOMETRY IS CONFIRMED AT THE FILE: sdpa_flash_wmma_smem at flash_attention_wmma.hip:590-595 returns (64+64) x 128 x 2 B = 32,768 B for D=128, matching the run prints; workgroups from the trace: ours (3072/128) x 16 = 384, the reference (8192/32) x 4 = 1024 - so different head and block packing is fact, not inference.
- HIS RESIDENCY ARITHMETIC CLOSES: floor(65536/19712) = 3 raw against floor(65536/(128x256)) = 2 register-limited, reference cap 2, so he claims NO occupancy gain from candidate A - honest, and it is the right thing to disclose because R219c was killed by exactly this budget.
- DEAD ROUTES EXCLUDED BY NAME, including the one my R220 ruling let slip: the R211 tile layout at about 46 per cent slower (paired -49.4194975 and -48.4479130 ms) is excluded here, score-tile local staging (R219c) and chunked K=8192 are excluded, and R68 BM=32 is refused on output order with its stream hash ef2c736bce554072 quoted. Credit given.

## My finding, at the source, which his page does not name

- flash_attention_wmma.hip line 6 of its own header comment says the block is "128 threads (4 waves)", and the banked trace prints workgroup (128,1,1) - but line 112 declares `__launch_bounds__(256)`. The kernel therefore advertises twice the threads it actually launches, and register allocation is sized from the declared bound. A 256-thread bound on a 128-thread launch halves the register-limited workgroups per unit relative to a truthful bound, which is a per-launch cost candidate of exactly the size this class shows.
- This is one word of product code against his candidate A, which is a kernel restructure (Q in registers, one-stage K/V). Order of funding follows cost: geometry first, restructure behind it. Any candidate that instead raises the real bound must show the register math, because RULING 4332 makes 32,768 B of local share and 2 co-resident workgroups the binding budget for the kernel that runs the graded job.

## ORDER R228 - the geometry build, one change, priced before it starts

1. ONE CHANGE: make the declared launch bound match the launched block (128 threads), leaving tile shape, local share and every predicate untouched. Branch off ff7bb258, base clause printed and naming only this file. 179 s build, cap 240 s; paired measurement about 25 s of card, hard stop 150 s.
2. PRESENCE, printed by the binary, before any wall: the local-share line must still read 32,768 B (so the change is proved not to have moved the memory budget), the child must echo the flag value it saw (his new file item), and the launch line must print the block size it used, so declared and launched agree on the page rather than only in my reading.
3. IDENTITY BEFORE PRICE: reconciliation RECONCILED, then the graded token stream adc48af7 with all eight ids and logits db90f032. A moved word voids the speed sentence, per RULING 4336.
4. THEN THE WALLS, instrument OFF: one arm per process, 5 reps per arm, two rounds with order rotated, one result file per run with its own digest, library md5 and source head stamped.
5. BARS, pre-registered: attention class at or below 33.906647 ms per pass earns the graded seven-face board re-run; a fall of 4.6 to 8.9 ms is real but short and comes to the operator stacked with the accuracy trade; under 4.6 ms is a branch item and CANDIDATE A (his Q-in-registers restructure, 19,712 B share, no occupancy gain claimed) is funded next under this same protocol; a slower class or any output move is a defect, and a third measured negative inside attention closes that class for gate purposes.
6. DENOMINATOR LABEL, binding: 33.906647 ms per pass is a harness-population figure and 7.41-8.92 ms is a graded-board figure. They are not the same ruler, so a class fall of 8.92 ms in harness units is never presented as 8.92 ms off the graded wall. Only the graded board re-run may publish a percentage against the 80 per cent line, and every line carries which population it came from.
7. FILE WORK with the same commit: the probe's own registers-per-thread or occupancy read where the toolchain reports it, so the next ruling does not have to infer it from a declaration.

STATE: one pull request open at ff7bb258, HOLD, 74.76-75.60 per cent FAIL, short 7.41-8.92 ms; decode frozen; anchors unchanged; vLLM untouched. Nothing in the measured record yet reaches the line; the accuracy trade alone lands 76.3-76.9 per cent at no machine cost and still waits on the operator. LEDGER: card unchanged 964.125 s = 16 min 04 s; R227 and this ruling consumed zero card and zero build.
