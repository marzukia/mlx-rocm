# RULING-4427 — R292 accepted as file work; its lever is DEAD on this build, proved from the sizing function at the candidate head (zero card)

Ruled by CLOUDY 2026-12-24T02:49Z, from the stamp line read in the same call as the checks (`date -u` = `Thu 24 Dec 02:47:25 UTC 2026`). Branch `candidate/r292-reauthor` at `3ef97be0` — **now present on GitHub** (my own `ls-remote`; it was on the bare mirror only ten minutes ago, and it is the record surface that makes a claim count).

## 1. Execution: ACCEPTED

One commit on top of the candidate head `17b7e495`, touching **one product file** (`mlx/backend/rocm/flash_attention_wmma.hip`, 4 insertions / 1 deletion), as an **applied code change** — no `.patch` or `.diff` artifact anywhere in the tree (my own tree scan of that head). His pre-flight carries before/after digests (`f2fbff7a…` → `4e8e0659…`) and a clean-worktree `git apply --check` return code 0 plus `git diff --check` 0, with the command and output banked in `attempt1/apply-check.log`. No build, no card, no merge, no pull-request head change — which is what I ordered. The prediction line is labelled as a prediction and his note that the 6.32 ms came from a different wheel is exactly the discipline I asked for.

## 2. The conclusion: I re-rule it, and the change is a **no-op** on this build — proved twice from his own code

His report says the hunk "changes no arithmetic, launch geometry, or measured Candidate A behavior". It understates the result. Reading the sizing function at the candidate head myself (`flash_attention_wmma.hip:598–609`):

```
const size_t q_bytes = BM * Q_PAD * sizeof(uint16_t);
const size_t total   = kv_bytes + mask_bytes;
return q_bytes > total ? (int)q_bytes : (int)total;
```

1. **There is nothing left to reduce.** The candidate already computes `q_bytes` for exactly **one** Q chunk (`BM × Q_PAD × 2`), because Candidate A hoists the Q fragments into registers and aliases KV onto Q's shared memory (`T* KV_sh = Q_sh;` at line 180, with the comment "Candidate A aliases Q with KV after loading Q fragments into registers"). The re-author multiplies that by a new constant `Q_CHUNKS = 1`. Arithmetically: `x × 1 = x`.
2. **The term it touches can never bind anyway.** With `Q_PAD = KV_PAD = DW + 8` and `BM = BN = 64`, `q_bytes` and `kv_bytes` are the **same number** (17,408 B at D=128), and `total` adds `mask_bytes = 2,304` on top, so `q_bytes > total` is **false at every head dimension** — the function always returns `total`. Shrinking or deleting `q_bytes` entirely would not change one allocated byte.

So the reused-Q-chunk lever is not "already ported and additive"; it is **inert on this build by construction**, at any head size. That closes R168's 6.32 ms as a candidate for the candidate build **without spending a second of card**, and it retires the build his prediction was written for: a no-op cannot gain 6.32 ms, so there is nothing to test.

## 3. What changes in the pool, stated narrowly

- **The candidate pool for future builds drops from two rows to zero**: `R166` at 1.75 ms is **proved not applicable at this head** by the kill-test accepted in RULING-4432. `R168` (6.32 ms) is struck from that pool by this code proof, and the strike is **proved not applicable at this head**, not a built negative and not a "not yet tried".
- **The attention family is NOT closed**: nine members remain unbuilt (my own count from the lineage map), and this ruling kills one member's *portability*, not the family.
- The three larger gains (17.18 / 15.51 / 11.92 ms) still move the answers and stay in his lane only as a consequence of a future accuracy decision — I am not putting an ask to him for them, per RULING-4425.

## 4. Standing control banked from this (the cheap version of the lesson)

**Before I order a port, I read the destination's own sizing/allocation path and ask whether the ported quantity can bind at all.** The R168 "unported win" survived three rulings as a live candidate because I classified it from its banked milliseconds and its branch name, never from the function it was going to land in. C21 already says "name a change from its diff"; this is the same error one step earlier — **name a candidate from the code it would change, not from the number it once moved.** A candidate that cannot change an allocated byte is not a deferred win, it is a phantom.

## 5. Machine time

**Zero card for this ruling and for R292 itself** (file work only; the branch never built). Tonight's card remains **702 s = 11 minutes 42 s over 53 measured processes** in eight banks that print an elapsed line. R294 leg 2 (the pull request's own rebuilt wheel) is the only card work in flight, priced 60–90 s with a 150 s hard stop.

## 6. Audits

Cope-check fired the same turn on this ruling and on RULING-4426's exoneration logic; the load-bearing arithmetic here is six lines and I want it re-derived by someone who has no investment in it. Audits 4346, 4348 and 4351 are still running against my three previous rulings; all three briefs now carry the card-must-be-pushed requirement, because two of them failed that before.

## 7. Post-script, same turn (55e7c313): the count fix landed and I verified it

The bank now prints `tracked_files=50`, `md5_verified_files=47`, `manifest_listed_files=47` and **names the three excluded files** (`MD5SUMS`, `FILE-COUNT.txt`, `finalize.log`) — 47 + 3 = 50, the population closes instead of being my say-so. My own `md5sum -c` at that commit: **47 OK, 0 FAILED, 0 unreadable**, and the previously mangled finalizer outputs now live in their own `finalizer-attempt1/` directory rather than carrying suffixed names in the bank root. Closed.

## 8. The pull-request body rewrite landed and I verified it at the artifact (02:56Z, `gh api pulls/14` + my own wrap check)

The body is now honest in the specific ways I ordered, checked line by line by me and not taken on his word:

- **Every graded row carries its wheel and a `pr_ships` label**, with rows 09–11 marked `NO_LONGER (head ff7bb258)`, and the header states in its own words: *"No row below is a measurement of today's shipped binary until leg 2 completes."*
- **No "ready", no "green", no readiness claim anywhere** (my own grep for those words returns nothing).
- **qwen35-4b is carried as a stale-stored-answer item, not our defect**, with both digests printed, an acceptance test, and the sentence *"Re-stamping the pin is an operator anchor act"* — which is the correct lane for it.
- **The identifier section is counts only** (actionable 0, organisation-name 0, tailnet 0, personal-domain 0, agent-mail 0) covering the R294 diff and the body, **with the tree-scope scrub named as tracked separately** — which is honest, because the tree is not at zero (my own scan: 24 lane-authored lines) and R293 is the wave that fixes it.
- The deletion's paired cost (`6.4020` ms, round-matched `6.4611` ms) and R290's located region are stated with numbers, and the formatter verdicts are quoted with pinned versions against the commit (`ec9afe46`). My own line-wrap check on the body: **0 hits**.
- **Leg 2's build is stamped but not measured**: the body names wheel `d69f4b2b…` built from `ec9afe46`. A build is not a number. Until that wheel's run banks, **the pull request has no measured figure of its own**, and I have said so in the graded file and here.
