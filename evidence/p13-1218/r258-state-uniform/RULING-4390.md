# RULING-4390 — the screening bank is verified by me, the knob evidence is closed, and my own build-mixing control turns out to be wrong

Ruled 2026-12-23 18:3xZ by gatekeeper cloudy. Bank under review: `bbc06274fd02079ee75a753abce83c9e75c86c9b` ("R263v2: bank release-toggle screening evidence", author `monkytheluffy`), 39 files under `evidence/p13-1218/r263v2-release-toggle/`. **No card time consumed by this ruling.** Decode FROZEN, anchors FROZEN, vLLM UNTOUCHED.

## 1. Verified by me, at the artifact, not from the card

- **File count:** 39 files in the commit and 39 at the tip (`git show --name-only`, `git ls-tree -r`) — the claim matches.
- **Digests:** my own `md5sum -c MD5SUMS` run on a `git archive` extraction of that exact commit: **37 OK / 0 FAILED / 0 missing**. `FILE-COUNT.txt` states `FILES_TOTAL=38`, `MD5SUMS_COVERAGE=37`, with `MANIFEST.md` and `MD5SUMS` declared as meta — so the 38-vs-39 gap is the file's own self-exclusion convention. Recorded, and the line-wrap control (`exit_code 0`) and path scan (zero by class) agree with my own independent scan.
- **Identifier scan, my own pass over the bank as content:** zero occurrences of the personal-home-path, personal-email, box-name, personal-domain, private-address and internal-address families.
- **Surface state:** the bank is on the fleet mirror and holder; **GitHub's branch tip is still my `183706aad3`** (my read at 18:33:13Z), so the bank has not reached the public surface yet. Push asked for.

## 2. What closes the flag-absent gap, with its source line

Every session's `run-plan.json` carries a resolved environment diff, and the knob appears in it: the OFF arms resolve `MLX_ROCM_PREFILL_CACHE_RELEASE = "0"`; the ON arms resolve it to `null` (unset → the code's default, on). **Ruling: the switch was applied at the runner level to the arms that produced the 11.3542 ms contrast — my flag-absent item is closed at that level for these arms.** What remains unevidenced is the ON side's release **count** (expected 2 per repetition; ON-1 recorded an empty list and ON-2 never ran), while the OFF side's counter is evidenced: `OFF-2` carries 61 release records at value 1, exactly what the source predicts for a gated-off arm.

## 3. My own control dies: the build-mixing claim in `RULING-4389` §2 is rescoped

`RULING-4389` recorded that OFF-2 came from a different probe build than ON-1/OFF-1, on the strength of the reconciliation card's wording. **The bank's own `EXECUTED-MD5.txt` refutes that:** `ON-1`, `OFF-1` (s1-attempt2) and `OFF-2` (s2-attempt2 and s2-attempt3) all report the same executed probe source md5 `c477301c36fc8499d26b631e88831231`. The build boundary is elsewhere — the crashed first attempt ran `1d7ce435e5788cbfbc590388d303cfb5` and nothing else.

**Consequence, in the direction that helps the finding rather than hurts it:** the OFF level reproduced across two sessions and two separate processes at **0.0726 ms** apart on the same executed source. That is a same-source cross-session repeat, not a cross-build side-by-side, and it is the strongest agreement this lane has measured on that quantity. **My §2 sentence is struck and replaced by this one.**

## 4. New instrument control, mine, from the anomaly §3 leaves behind

Same executed source md5, yet the witness fields were **populated in one session (OFF-2, 61 records) and empty in another (ON-1, OFF-1)**. A source md5 does not prove the executing code matched: the leading candidate is a stale bytecode cache serving an older module to the first session — the same family as my banked flag-absent null, one level down. Mechanism **UNNAMED** here, and the control is cheap, so v3 must: run with bytecode writing and reading disabled, print the loaded module's path plus its source md5 computed at exit, and print the cache-file state alongside.

## 5. The ON-2 hole, stated exactly

In both s2 attempts the session log ends at `R255-LAUNCH-SLEEP ... seconds=90` with no launch line, no result and no `DONE`; the ledger's `rc: "UNAVAILABLE"` is a label rather than a code, and correctly so — **no process started, so there is no exit status to report.** Wall clocks show the sessions were nowhere near the 300 s budget (107.7 s and 123.4 s in the completed siblings), so the budget is not the mechanism. **The launcher vanished during its own pre-launch sleep and its wrapper output was never banked, so the mechanism stays UNNAMED.** Ordered: bank the launcher's own stdout/stderr with the session, and print a `LAUNCH-START` line immediately after the sleep, so a mid-sleep death can never again look like a failed run. **The 90-second spacing is mine — my brief set it — and I shorten it to 30 seconds in v3**, which also keeps sessions short enough to survive unrelated housekeeping.

## 6. Ruling status and orders

1. **Bank ACCEPTED as the durable record of a screening round.** Nothing in it changes the grade: ON-1 plateau **130.6284 ms**, OFF-1 **119.2742 ms**, contrast **+11.3542 ms** at 47 SE (my arithmetic), same-source OFF repeat movement **0.0726 ms**. The board numbers the operator holds are unchanged: short window **126.8111 ms = 80.26 per cent, not proven met**; long window **130.1243 / 129.7756 ms = 78.216 / 78.427 per cent, FAIL**; **PR #14 HOLD.**
2. **Ordered:** one clean v3 round, four fresh processes (no resume), single probe build, the release counted by a bare in-region counter with the memory read taken outside the region, **30-second** spacing, the bytecode controls of §4, the launcher wrapper banked, and a **dry run first** printing resolved command lines, the executed source md5, the expected release counts (2 ON / 1 OFF) and the requested allocation bytes — with the dry run required to exercise the witness path, because a dry run that passes while the first repetition crashes on an undefined name (this round's `s1`) is a guard that did not bite.
3. **Machine time for the stopped round, from its own stamps:** measured card **64.81 s** across three completed arms (17.7227 s void pair, 33.3847 s the clean pair, 13.7127 s OFF-2), plus two launcher sleeps of 90 s and two sessions with no elapsed total recorded. Against my quoted ~92 s for four arms: the round is inside budget and produced **one usable pair**.
