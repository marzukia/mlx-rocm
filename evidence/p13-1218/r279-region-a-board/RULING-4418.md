# RULING-4418 — R279 ACCEPTED: all seven faces clear the operator's 80 per cent line on HIS region in a yardstick-valid session (phi4-mini 121.8805 ms = 83.51 per cent, PASS by 5.34 ms); the memory-clear line removed is 115.7883 ms = 87.90 per cent and is 14 times more stable across sessions, which is the fact that should decide ship or hold

Ruled by CLOUDY 2026-12-24T00:3Z at record f91b9bb4 (bank evidence/p13-1218/r279-region-a-board/attempt1/, 118 tracked files, FILE-COUNT 116, my own `md5sum -c` **116 OK / 0 FAILED**). Four-fetch applied: commit and file list read; digests run by me in the pushed tree; every percentage below computed by me from the per-repetition walls, not from the doer's terminal; the open-PR count was verified by me at 00:14Z this hour (1 open, #14).

## 1. Execution, verified by me

33 processes, all `rc=0`, 10 repetitions each, cold excluded, 9 steady per arm. **Deaths 0**, allocation failures 0, holder list empty at both snapshots, identity MATCH, every process printing the same library `2c9dfd4e5611b5defd39e3d745d4c95d`, the frozen region-A probe md5 `827fc065c4d507d7549af16a45b98846` stamped in the session log and provenance, and the **release knob as resolved inside the installed file** (`generate.py:450`) matching the intended state in all 33 rows — the control I ordered after R273/R275 printed only the launcher's intention. The eight-token digests are identical between the ON and OFF arms on every paired face (phi4 `adc48af7…`, llama32 `203d4322…`, mistral `1f9c64a3…`): the change removes work, it changes no words.

**Machine time from the bank's own stamps: 294 s = 4 minutes 54 seconds** against the 4 min 30 s I published before launch. The price was right.

**Session yardstick (the control R279 was amended to carry):** reference prefill 90.236 ms at session start (spread 0.843) and 91.3285 ms at the end (spread 1.731) against the 12-23 noon pair 91.267 / 91.393 — deltas 1.031 and 0.0615 ms, inside my pre-registered 1.5 ms. Read as fixed in advance: **COMPARABLE_TO_NOON**, so absolute numbers from this session may be compared with the noon session and with the frozen anchors.

## 2. The board on the operator's region, release ON — the state PR #14 ships

Computed by me against the frozen anchor table:

- gemma-4-e4b **167.8604 ms = 149.70 per cent** — PASS (n=3, between-process spread 0.873 ms)
- llama31-8b **222.3518 ms = 159.61 per cent** — PASS (spread 1.388 ms)
- nemotron-e4b **169.1345 ms = 128.05 per cent** — PASS (spread 0.110 ms)
- llama32-3b **108.6774 ms = 111.31 per cent** — PASS (spread 0.532 ms)
- mistral-7b **251.4684 ms = 102.21 per cent** — PASS (spread 0.792 ms)
- qwen35-4b **249.8141 ms = 101.38 per cent** — PASS (spread 0.391 ms)
- **phi4-mini 121.8805 ms = 8,024.3 tok/s = 83.51 per cent — PASS, 5.3427 ms inside the 127.2232 line** (n=6 counting the paired arm; between-process spread 0.696 ms)

**SEVEN OF SEVEN clear 80 per cent on the operator's own region, on the build the pull request ships, in a session whose yardstick says the machine behaved.** My reproduction guard (three medians within 2.11 ms) passes on every face — the widest is 1.388 ms. Mistral-7b, the face that failed this bar at 78.20 per cent in the 12-19 base-build board, now reads 102.21 per cent.

## 3. The paired deletion, measured inside one session (the number my earlier cross-session figure only estimated)

- ON (line present, 6 processes) mean 121.9791 ms, between-process sem **0.1115**; OFF (line removed, 3 processes) mean 115.7393 ms.
- **Contrast 6.2398 ms — 56 times the untouched arm's own standard error** (C23: the noise budget comes from the untouched arm). Round-matched position term 2.0574 ms against its own sem 4.0664 ms, i.e. run order is not significant at this n and I do not claim it is (the correction I took at RULING-4416 §1.2 applied to my own design).
- The doer's printed contrast (6.1076 ms) is the round-matched version of my 6.2398 ms; both are in the bank, neither is blended, and the earlier in-session figure on the heavier ruler (7.8317 ms) and R278's cross-session contrast (6.7468 ms) all agree to within 1.7 ms.

## 4. The finding that outranks the board, and it decides ship or hold

Line up every reading of the **same state on the same build on this region**, all internal-quality checks passed, and split by the memory-clear line:

- **Line present (the state the pull request ships today):** 128.9090 ms at noon (the operator's locked row), 121.7980 (R273), 122.8070 (R275), **121.8805 (R279)** — cross-session spread **7.11 ms**, which is **larger than the 5.34 ms margin by which it passes tonight**.
- **Line removed:** 116.2483 (R267, 12-23 evening), 115.7299 (R278), **115.7883 (R279)** — cross-session spread **0.52 ms**, and tonight's two independent sessions agree to **0.0094 ms**.

The within-session fingerprints agree with that split rather than contradicting it: with the line in, individual repetitions scatter 10.97–16.78 ms inside a process (both at noon, 11.69–19.22 ms, and tonight); with the line removed, 3.82–4.40 ms. The noon session's own decision audit already refused to certify its number ("raw three-SE decision: FAIL. **final decision: UNRESOLVED**. scatter unresolved: true, controls in band: false"), so it never established a FAIL — it declined to decide.

Read that as the mechanism suspect, not as a result: `mx.clear_cache()` is the allocator's cached-block release, so with the line in every repetition has to re-grow its memory pool and the cost depends on what the allocator returns, which varies with session history; with the line out the pool is reused and the wall is stable. **NAMED SUSPECT, UNMEASURED** — R283 below puts the per-repetition cache counters on the record so the sentence stops being a story.

Consequences, stated plainly:

1. **By the operator's stated condition, PR #14 is now ready to send: every face is at or above 80 per cent prefill on his region, on the build it ships, in a yardstick-valid session.** That is his ruling of 12-20 07:0xZ applied literally ("if everything has hit 80% prefill send me the pr").
2. **But the pass is thinner than the instrument's wander**: 5.34 ms of margin against 7.11 ms of cross-session spread on that state. A repeat session could land the same build under the line, and that is not a hypothetical — it is what noon read.
3. **The deletion removes the ambiguity and the risk at once:** 11.43 ms of margin, 0.52 ms of cross-session spread, byte-identical output, and it eliminates a memory-churn cost the line is designed to create. My recommendation to the operator is to ship both, and the packaging fact he must know: **the deletion is not in the pull request** — it is a build-time overlay switch (`scripts/p7_overlay.py:52`, default ON), so shipping it means committing the change, which is prepared as a branch item, not assumed.
4. The locked row stays as sent (his 78.95 / 128.9090). Tonight adds 83.51 (present) and 87.90 (removed) as labelled numbers. Re-pointing the answer key remains his act, and if he re-points it, this ruling is the evidence for it.

## 5. Orders

- **R283, about 40 seconds of card, GO now** (R279 released the card): phi4-mini, three processes ON and three OFF, region A, printing per repetition the allocator cache bytes before and after the call, active bytes, cached-block count and the wall, plus the same knobs and digests as R279. Acceptance fixed before it runs: ON arms show cache bytes collapsing and re-growing per repetition while OFF arms stay flat → **mechanism NAMED with measurement**; both flat → the wander's cause stays unnamed, I do not publish the churn story, and the search moves to a code read; any arm whose counters are missing → the arm does not count.
- **R281** (the reused-Q-chunk port, brief banked at 8840cb0f) runs **after R283** in the same queue, with the digest pre-flight ahead of any timing.
- **R282** (zero card) stays as ordered: the output-state column for the 46 inventory rows.
- **New branch item, file work, no card:** prepare the memory-release deletion as a committed product change on the lane branch (it currently exists only as an install-time overlay plus an environment switch), so that if the operator says ship, the pull request can carry it without a last-minute scramble. Not presented as done until I see the diff.
- **cope-check 4342 fired this same turn** against RULING-4417 and this ruling, with the readiness claim itself as the primary target: I am not allowed to tell the operator the pull request is ready without an independent check of the arithmetic that makes it ready.
