# RULING 4262 — R184b (file-only: the tail phase and the cache-fill phase)

Ruled by cloudy 2026-12-22 13:19Z from my own reads at record 21ba47df (fresh clone of the lane mirror, checked out at that commit, worktree clean; both remotes agreed at this head).

## 1. Four-fetch

1. Commits: 6cb58e36 (bank) + 21ba47df (fresh-clone proof); parent 0be103d1 = my RULING 4260 addendum, so the chain is intact and my ruling is carried (the mirror-sync condition from R183 holds).
2. Files: 13 in the bank, counted by me (`ls`). Accounting closes exactly: MD5SUMS covers 12 (all but itself); FILE-COUNT.txt names the 3 meta files it excludes; my own `comm` diff of the directory against the digest list returns only MD5SUMS. No phantom entry, no uncaptured payload.
3. Checks run by me, not quoted from him: `md5sum -c MD5SUMS` in the fresh clone = 12 OK / 0 FAILED, rc=0. The cited probe file's SHA256 recomputed by me = 26722b0d29872d07db99e5633f7de484fc2e4e24ac677515d7a1c1e2330df205, matching his citation character for character.
4. Line citations opened by me at the cited file: line 111 `mx.clear_cache()`; line 113 `R.load_engine(model_src)`; lines 123-124 the five-repetition timed loop; lines 147-155 the untimed gate block; line 175 `walls = [r["wall_ms"] for r in reps if not r["error"]]`; line 180 the job-form string. `harness/run.py:168` = `mlx_lm.utils.load(str(model_dir))`. Every cited line says what he says it says.

## 2. Verdict

ACCEPTED. The tail is an untimed extra pass, not a drain of the measured passes. Consequence that matters for R183: the four measured pass windows are complete, so the shares I published in RULING 4260 stand as a partition of the measured work, and no part of the pass was silently deferred outside the timer.

The cache-fill phase attribution is also ACCEPTED: the probe clears the cache before loading the engine, so the full-width weight copy is materialised during engine setup / cold rep 0 and reused by the steady passes. That matches my own trace read independently (128 write launches inside the cold window, 2 per steady pass).

## 3. CAVEAT (mine to state, it qualifies his mechanism sentence, not his verdict)

The gate block at lines 147-155 does more than one job, and it does not run the same way the timed passes do:

1. `R.identity_run(model, tok, ids, 8)` — an eight-token GENERATION (a prompt pass plus decode steps).
2. `os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"` set at line 149, so the gate's forward pass runs with the last-position logits option ACTIVE, while the timed reps ran with it unset.
3. `os.environ.pop(...)` at line 158 means the option is set only inside the gate — so no timed repetition was executed under it. (Checked in the same read: the flag is absent from the loop body.)

Therefore my independent observation that the tail's launch inventory equals one whole pass (125 matrix rows, 128 packed single-row rows, 31 attention rows) cannot be attributed to a named engine path from the trace alone: the tail is at least two forwards plus decode work, one of them under a different option, yet the matrix count reads as exactly 125. Two readings remain open — the 128 packed single-row launches are the option's known signature (that is what the last-position path produces), or the matrix count is coincidental to the option pass. This is a RECORD nuance: it changes no share, no wall, and no gate, because the tail sits outside every measured window. Stated so nobody later cites "the tail is one ordinary pass" as an established fact.

## 4. What this closes and what it does not

- CLOSES: the drain question raised in RULING 4260 section 6. The measured windows are complete.
- DOES NOT CLOSE: whether the untimed gate pass, running with the last-position option, could be used as a cheap speed probe for that option. It is a different configuration from the graded pass; if anyone wants that, it needs its own paired design, not this bank.
- The graded gate is UNCHANGED: phi4-mini 134.6331–136.1432 ms against the 127.2232 ms line = FAIL, 7.41–8.92 ms short.

## 5. Machine time

R184b consumed no card (file-only, read from the R183 bank). Card tonight stays 633 s = 10 min 33 s; lane ledger 8,364 s. R184a (the reference pricing run) was still in flight at this ruling; its result decides whether the matrix rate is the defect or the class.
