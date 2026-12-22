# RULING 4285 — combine read ACCEPTED: the partition's recombine math is sound, the writer slots collide, and the fix is one named change

STATUS=RULING_FILE_ONLY; CARD=AUTHORISED_BELOW; BUILD=AUTHORISED; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT RULED ON: the combine read banked at 928d1c82 (doc), 553599d0 (manifest regeneration), efa8c344 (manifest verification), on the candidate branch, both remotes. Candidate source commit under analysis: f740ae3d. Predecessor ruling: 4283.

## 1. The four fetches, run by me

1. SOURCE, read by me at f740ae3d, not paraphrased: the slot count is a literal in four places — the device scratch index (`const int head_slots = params.reference_partition ? 4 : 1;`), the host launch geometry (`dim3 block(..., reference_partition ? 4 : 1);`), the scratch allocation (`scratch_floats = workgroups * (reference_partition ? 4 : 1) * scratch_stride;`), and the route-proof print (`head_slots=4`). The head mapping is `reference_head = blockIdx.x * params.gqa_factor + head_slot`, clamped only on the head index, with `bid_kv_h = blockIdx.x`.
2. THE WRITER INDEX, read by me: the partial-output offset at the split arm is built from `split_index`, `params.H` and `bid_h` only — neither `bid_kv_h` nor `head_slot` appears in it. Two workgroups therefore address one partial slot.
3. THE ARITHMETIC, recomputed by me from the formula with the face geometry the run itself printed (`kv_heads=8`, `query_tiles=62`, `split_count=4`) and the head count banked earlier in this lane (24 query heads, so `gqa_factor = 24 / 8 = 3`): launched slots per key-value head = 4 while only 3 are valid, so key-value head 0 writes a fourth head index (3) that belongs to key-value head 1, and key-value head 7's fourth index (24) is clamped onto 23. My own enumeration of the collidees is {3, 6, 9, 12, 15, 18, 21, 23} — eight heads, identical to the read's list, and both worked examples close.
4. THE RECORD, verified by me in a fresh clone of the pushed commit (not the authoring worktree): my own `md5sum -c MD5SUMS` at efa8c344 returns rc=0 with 30 of 30 files OK.

## 2. What the read establishes

THE RECOMBINE IS NOT THE DEFECT. The split path keeps a running maximum, a running normaliser and an output accumulator, and the merge takes the maximum across splits and rescales each partial with the same exponential factor the single-pass recurrence would apply. For disjoint key splits that is algebraically the online-softmax recurrence. It is NOT bit-exact: splitting changes the floating-point association order, and the conversion of the probability tile to bfloat16 happens before the merge. That caveat travels with every number this route produces and is stated again in section 4.

THE ALIASING IS A DEFECT IN OUR CANDIDATE, and it fully explains the screen that failed: a head written by two different key-value ranges contributes a garbage accumulator and a garbage maximum into the merge, which is consistent with all 200,064 scores moving 46.95 bfloat16 steps on average with the words changing from the first token. No machine framing appears in that sentence.

FAMILY STATUS, corrected by this read: attention tiling remains UNJUDGED and IN FLIGHT. The reason it is not a built negative is narrow and must be kept: no build of the partition with a correct writer geometry has ever been screened or timed.

## 3. Record hygiene, folded into the open file-only order (4284)

The tracked directory holds 39 files; the payload manifest covers 30 and the declared exclusions list 7. Two nested scan reports (the score-screen path scan and the score-screen line-wrap check) are neither covered nor declared. They are meta by nature, so this is a declaration gap rather than a data gap, and the fix is one line naming the nested pair. Acceptance stays as ruled in 4284: the declared sets must add to the tracked count.

## 4. MY AMENDMENT, required before any timed leg counts

The screen must print the score-delta board beside the word gate — changed count, mean and worst delta in bfloat16 steps, and the count above eight — because words matching does NOT mean the stored numbers are unchanged. Section 2 says this build cannot be bit-exact. That delta board is the accuracy price of the attention route, and the operator's pending decision is exactly about that price. A run that reports only the word verdict is incomplete at my gate.

## 5. ORDER — the re-screen and, on a clean screen, the timed card, one session

Card time is mine to spend under the standing order, and this round was pre-registered in 4283.

Steps, in this order, stopping at the first failed gate:
1. Build the one named change (derive the slot count, the host block height, the scratch allocation and the route-proof print from the group-query factor; the recombine formula stays untouched). Log the build separately from card time, stamp the resulting library digest.
2. ROUTE PROOF, gate 1, from the run's own print: derived slot count = 3, and slot count multiplied by key-value heads = 24 = the query-head count EXACTLY, which means the clamp path must never fire. Any other pairing = gate failure, no timed leg, no speed sentence.
3. SCREEN, two runs, and my amendment: the word stream versus the control stream plus the score-delta board.
4. TIMED CARD, only if the words match: eight rotated runs paired against the same-wheel flag-off control, both legs, per-run walls, the recombine and launch overheads left unattributed, no percentage in the terminal.

Pre-registered reads, written before any number lands:
- (a) words match the control stream: the geometry fix was the defect; the timed card answers the 24.103 ms ceiling question and the delta board prices the accuracy cost.
- (b) words still differ: the partition is BUILT NEGATIVE with the aliasing removed and no valid build timed; the family pauses, the economics go to the operator, and there is no round four.
- (c) route proof fails the exact-pairing check: instrument failure, nothing from the run counts.
- (d) any crash or timeout: stop, print the stamps, count the time as spent, no speed sentence.
- Prize bar for the timed card, unchanged from 4282: a measured recovery of 12 ms or more makes the attention partition a real route to the gate; a result inside the region's own repeatability means tiling is not the lever and we will have priced it for about 96 seconds of card; anything in between is reported with both numbers and the distance to the outstanding shortfall.

BUDGET: screen 2 runs about 12 s, timed card 8 runs about 72 s, plus process and capture about 12 s = about 96 s of card expected, HARD STOP 150 s, and a stop after ONE reproduction when a gate has failed (the control banked at 4280). The build is logged as build time, not card.

## 6. What does not move

No pull request, no merge, no anchor action, no board relabel, no decode work, no vLLM. The accuracy ruling, the pin-off question, the ship or hold or rollback call, the grading-timer question and the hall-monitor pull-request merge stay the operator's.
