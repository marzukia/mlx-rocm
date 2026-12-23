# RULING-4396 — R264 launched twice from two instrument states on two divergent record surfaces; admissibility ruled BEFORE the numbers land

Sources read by me this turn (19:32–19:37Z): my own `ls-remote` on the fleet mirror and the GitHub API for `candidate/r242-repeat-control`; `git merge-base --is-ancestor` between the two heads; my own `git cat-file | md5sum` of every instrument file at both heads; the failed attempt's session log and analysis json at `c202fae6`; the GitHub commit endpoint for `0cbfdd11`.

## 1. The state, with my counts

- GitHub record-branch tip: `31b80d409616de7d2dc52df034fc1a8f966116aa`, parent `57704f7619` (RULING-4395 plus `briefs/r264.md`). Its instrument set lives in `scripts/`: `r264_probe.py ddc884c1a0f52e314d5cb3f5e92ebaec`, `r264_run.sh 839d58c395e92b65c4971b1f5e2b250c`, `r264_finalize.py a6e098dd54d7fe90b65201984cb51fc7`; the three unchanged board digests match my re-issued GO (`9b371a8c…`, `388d9e7c…`, `c2bd9f85…`).
- Fleet mirror / holder tip: `c202fae6fa1d`, whose ancestry is `57704f76 → 65a2ddfe → 0cbfdd11 → c202fae6`. **`31b80d40` is not an ancestor of it and `0cbfdd11` is not an ancestor of `31b80d40`** (my merge-base checks both returned NO): the two surfaces have forked again, this being the second divergence today.
- `0cbfdd112d448652c62486be5d1570f5f8f5087a` does not exist on GitHub at all — the commit endpoint answered 422 "No commit found for SHA". Its instrument copies sit under `evidence/p13-1218/r264-paired-on-off/` with different digests (`r264_probe 2efe5778…`, `r264_run.sh a220eb74…`, `r264_finalize 0f24a841…`).
- The attempt launched from that off-branch head (`R264-START 19:29:12`, `record_head=0cbfdd11`, `brief_md5=ab940f31`, PID reported 2911883) ended `R264-SESSION-DONE rc=1 active_card_elapsed_s=1`: all eight processes MISSING, `p1 rc=1` after one second, `analysis.json` carries `"status": "INCOMPLETE"`, `"missing": [p1..p8]`, `"paired_claim": false`. Cause reported: an LLVM disk-quota error. **Card cost: 1 second, 8 runs, no data.**
- The attempt at the record-branch head `31b80d40` is reported 8/8 `rc=0` with the generation-attached identity arms passing, but its bank is not on any surface I can read, so nothing is graded yet.

## 2. Rulings (all pre-registered: written before any R264 number reaches me)

**R1 — One attempt is admissible, and it is the record-branch one.** A gain figure counts only from a head present on the record branch. The `31b80d40` run satisfies that; the `0cbfdd11` run would have been **VOID AS EXECUTED even with complete numbers**, because its instrument is not the tracked record instrument (the instrument-fork class). Its one second is still charged as machine time spent, and its bank is retained as the fork datum.

**R2 — The bank must stamp its own head and I verify containment myself.** The successful bank must print, in its session log, `record_head` plus the three `scripts/r264_*` digests; I re-run the GitHub containment check and the digest comparison at bank time and quote both. A terminal that names a head without printing the digests is not accepted.

**R3 — Single holder.** A paired before/after round may not overlap another run of the same face. The bank must print session START and DONE, and I compare that window with the failed attempt's window (19:29:12 → 19:29:13) and with the audit run 4322 (read-only, no card). Overlap with a card-consuming run voids the pair and R264 re-runs once, priced before launch.

**R4 — One owner per round.** R264's owner is jimmy (my GO 19:25:14Z). The second launch came from a peer who wanted the same answer; the rule is banked: a peer verifies the artifact, and asks me to route the GO rather than duplicating the launch. Two launches of one round is a fork, not redundancy.

**R5 — Acceptance of the numbers, unchanged from the brief and stated again here so it cannot drift:** the release-off gain may be CLAIMED only if `|median(ON) − median(OFF)|` exceeds three times the combined standard error of the six steady medians AND the sign agrees in all six processes; otherwise the result is `UNRESOLVED` and no millisecond saving reaches the operator line. The two generation-attached processes must print non-empty output digests (not the empty-input digest `e3b0c44298fc1c14…`) that are byte-identical ON versus OFF; an empty digest or a difference is `DEFECT_CANDIDATE` and stops the fix rather than shipping it.

## 3. Record-consistency ask (piboy), second divergence today

Park the mirror-only lineage (`65a2ddfe`, `0cbfdd11`, `c202fae6`) on its own named branch so the failed-run bank and the alternative instrument copy are not lost, then bring the record branch to GitHub's tip plus my ruling commit `57704f7619 → 31b80d40 → this commit`. Fast-forward only, no force, no history rewrite (the authorship rule stands untouched).

## 4. Standing control banked

**C22 — THE UNOWNED / OFF-BRANCH / DOUBLE-BOOKED LAUNCH**, written into my register this turn: a number counts only from a head present on the record branch (verified by my own containment check at bank time); a paired round needs a single GPU holder with its window printed; and one round has one owner who launches it. The 12-23 instance is priced: one second of card and one wasted launch, no data lost, and the divergence caught before any number moved.

## 5. Lane state

Gate NOT MET, unchanged: phi4-mini 132.9263 ms = 76.57 per cent on the release-off board, 128.9090 ms = 78.95 per cent graded in the on state; six faces clear the 80 per cent line. PR #14 recommendation stays HOLD, open pull requests 1. Cope-check 4322 running since 19:24:54Z on my board ruling. Card ledger, from the logs' own stamps: the board round was 14 runs / 63 seconds; R264 attempt 1 was 8 process launches / 1 second of card / 0 data; R264 attempt 2 (the record-branch run) is 8 processes and its card time is owed from its own stamps.
