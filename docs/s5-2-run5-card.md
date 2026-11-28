# S5-2 run 5 — card: the sync-wait fix leg, wall-killed mid mechanism-read (PASS-class data terminal per the landing ruling)

**Verdict: GATE 1 (the code-first mechanism read) SUBSTANTIALLY COMPLETED with the named candidates on the record; GATE 2 (the fix build) and GATE 3 (the matched-clock A/B) did not run. The leg is a PASS-class data terminal (no gate failed on measured data) with the continuation owed as RUN-5b per the landing ruling.**

## What landed

- **The mechanism read (step 1)**: the per-op delivery path named — 408 reads/step through the `raw_ptr()` VRAM path (fresh `hipHostMalloc` + blocking D2H + H2D flush, both arms), the T3434 release-on-completion + per-chunk KFD completion-event retirement in the existing delivery path, the crash disambiguation (WIP state = the breaker, box EXONERATED — the clean control ran; the sentinel-buffer H2D-to-invalid-device-address class), and the bisection state (B3 minimal vehicle at the kill: qmm=HEAD, kquant WIP without the `mmq` hook, mmq=HEAD).
- **The mechanism census (step 2)**: the 58× measured at per-call resolution on the standing control wheel (no build), both arms — identical call structure (84 784 syncs, 16 async copies), the slow syncs wait on a SINGLE tracked stream (`0x3e54a6b0`, runtime-internal, not the default, not the async-copy streams), the decode copies are BLOCKING 8 KB `hipMemcpy`, the whole-leg wait totals (219.6 s vs 175.9 s) consistent with the run-4 decomposition. The shadow arm is BIT-IDENTICAL (`387b252b…`) and reproduces the wall class (1582.7 ms p50). The detached shadow census SURVIVED the kill (17:33Z start, 17:38Z completion) — the detached-final-session pattern, third payout.
- **The state recovery (step 0)**: the census surface (interposer + attribution + leg scripts) + the WIP diff of record (104 KB) + the box-state ledger, committed to the branch — the mirror carries the state as it lands.

## What the wall took (13:34:29Z → 17:35:25Z, 14385 s, $1.85, 336 turns, zero per-step commits)

The exact-fix finalization (17:32Z–17:35Z, the allocator's shadow semantics — whether the shadow env gates the sync itself) + the B3 test result + the gate-2 build + the gate-3 A/B. The wall was consumed by the in-session WIP-crash discovery + bisection + tooling repairs (~2 h of the 4) — the leg design did not anticipate the WIP-tree state. Named residues: the B3 leg result (on the box, not banked); the exact-fix line.

## Gates status (the pre-registered binding gates)

- (1) the code-first read: SUBSTANTIALLY DONE — the per-op path + the completion mechanism + the dq discriminator (the census answers it: a single tracked stream, not the default) are named; the exact fix line = the first item of RUN-5b. Not the measurement-terminal exit (a fixable cause in the existing path IS named).
- (2) the one build into a new venv (lib md5 ≠ `cdb74a5794…`): NOT RUN (the probe/bisect builds were diagnostics, crash class; the venv-ar control is the SoT, untouched).
- (3) the matched-clock order-swappable M64+M128 A/B (sync class → the shadow face, wall ≥1.5x, md5 bit-identical, sclk re-measure, M128 remainder re-measure): NOT RUN.
- (4) the fail branch: not triggered (no gate failed on measured data).

## RUN-5b (the continuation, per the landing ruling — the gates stand verbatim)

Starts with: (a) the box-state check at dispatch (lock/kfd/proc; orphan probe procs = kill + record — verified clean at landing 18:0xZ); (b) the state-recovery commit = THIS step-0 commit (done); (c) the WIP-SMOKE gate (~5 min decode-start smoke of the tree before the A/B investment). Then: restore the `venv-ar`-equivalent tree from the WIP diff of record (or confirm the B3 state suffices — the B3 result is a named residue to read from the box first), complete the exact-fix finalization, the gate-2 build, the gate-3 A/B. Wall: the advisory call is made at dispatch (the 4 h backstop stands as the only hard stop).
