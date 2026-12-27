# RULING-4399 — LEG 1 (R267) the build term is measured and it is larger than expected: the shipping build with the line removed reads 116.2484 ms = 87.55 per cent, PASS by 10.98 ms

Four-fetched by me at 20:02–20:04Z at the bank head `91217e1051d16cba95419b77817f960e62b5bb10` (parent `f8841e09`, on top of my RULING-4398 chain): session stamps, the six instrument digest lines in `executed.log`, the four process jsons parsed by me and every statistic below recomputed from the raw repetition walls.

## 1. Execution ACCEPTED

`R267-START 19:58:12` → `DONE 19:58:30`, `active_card_elapsed_s=18`, four processes, 9 steady repetitions each (cold excluded), `release=0` on both arms, `gen_tokens=0`, and the launcher's own `lock=/var/tmp/gpu.lock.1` line showing the single-holder rule was honoured (C22). Board digests match my GO (`9b371a8c… / 388d9e7c… / c2bd9f85…`); the R267 wrapper/runner/finalizer are new files, tracked, with their md5s printed and matched (`a275d25a… / 46524dcb… / 56fbe57e…`). Card cost: 18 seconds, 4 runs.

## 2. The measured numbers

| process | build (wheel) | knob | steady median ms | within-process sd ms |
|---|---|---|---|---|
| p1 | `2c9dfd4e` (the pull-request build) | OFF | 116.6056 | 2.007 |
| p3 | `2c9dfd4e` | OFF | 115.8911 | 1.903 |
| p2 | `7f741814` (the base/board build) | OFF | 136.4093 | 2.902 |
| p4 | `7f741814` | OFF | 135.6152 | 2.788 |

- Build means: `116.2484 ms` versus `136.0123 ms` → **BUILD TERM = 19.7639 ms, the pull-request build faster**.
- Semis: `0.3573` and `0.3970`, combined `0.5339`; three times that is `1.6018`, so the contrast sits at **37 times** the combined standard error. My pre-registered bar (three times the pooled within-build sem) is cleared by a wide margin, and each build repeats internally to under 3 ms with no tail — the two arms are clean.
- **The gate reading, computed by me:** `978 / 0.1162484 = 8,412.4 tok/s` against the frozen `9,609.1` = **87.55 per cent — PASS**, `10.9748 ms` inside the `127.2232 ms` line.

## 3. What this settles, and the labelling that keeps it honest

- The build term is real, big, and now measured in one session — my earlier "~12.3 ms inferred from `r251`" is superseded by a direct paired measurement at 19.76 ms, same face, same prompt, knob held constant. Tonight's base-build readings (`135.9280 ms` = 74.88 per cent in R264, `132.9263 ms` = 76.57 per cent on the board) belong to the **base** build and must never be read as the gate figure.
- **The deletion's value, two independent routes, both pointing the same way:** same build, same instrument, across sessions — `128.9090 ms` (line in, window A, `r251`) versus `116.2484 ms` (line out, tonight) = `12.66 ms`; same session, paired, base build (R264) = `8.40 ms` of level-plus-tail, `4.53 ms` level only. The PASS margin on the shipping build is `10.98 ms`, which is larger than the disagreement between my two size estimates, so the verdict is robust to which estimate is right. The size itself still awaits LEG 3.
- **The honest limits of this round, stated before anyone quotes it as ready:** (i) `gen_tokens=0`, so R267 ran no correctness gate — the only output-equality evidence for the deletion remains R264's `gen8` pair; (ii) on the pull-request build the memory counters read garbage (`cache_peak` 1.33e14, i.e. the post-6312ad6 counter offsets do not exist in that binary), so the shipping build's memory state is **NOT MEASURED**, exactly as the doer's own note says (`candidate counter layout UNVALIDATED`) — and a `valid=true` flag on those rows is self-certifying (key presence only) and must not be quoted as a memory pass; (iii) memory **safety** is still UNPROVEN pending LEG 2.

## 4. Ordered — sequence fixed by me at 20:04Z (my card order, C18)

**LEG 2 — R266, survival control** (`briefs/r266.md`, 8 runs, ~1 min): the two over-cap faces, ON and OFF interleaved, two sessions each, both arms' death counts printed. Reads pre-named in the brief; an OFF-arm death voids the deletion, ON-only deaths make it safer than the status quo.

**LEG 4 — R268, NEW, the gate closer** (`briefs/r268-shipping-board.md`): the seven-face reading board **on the shipping build** (`2c9dfd4e…`) with the release line **removed**, one process per face, ten repetitions, cold excluded, plus one generation-attached pair so output equality is checked rather than assumed. This is the measurement the operator's gate is actually stated in — every face at or above 80 per cent on prompt reading — and tonight's board answered it on the wrong build. Price from the stamps: the base-build board was 14 runs / 63 s, so expect **8 to 10 runs, ~2 minutes**. On that build the counters do not read, so the bank must print `not_measured` in the memory columns rather than a number, and no memory sentence may come from that round at all.

**LEG 3 — R265, the size** (`briefs/r265.md`, 12 runs, 2–3 min) last: it refines a number that is no longer blocking the verdict, and LEG 2 plus LEG 4 decide whether there is anything to size.

Card total for the three legs: **28 to 30 runs, about 5 minutes**.

## 5. Lane state

Gate on the shipping build, blocked face: **87.55 per cent PASS** (116.2484 ms), labelled as measured with the line removed and unmeasured for memory. The other six faces on the shipping build: **NOT YET MEASURED** — that is LEG 4. Pull request #14 recommendation stays **HOLD** until LEG 2 and LEG 4 land, because his gate is every face at or above 80 per cent and because safety is unresolved. Open pull requests 1 (my API count 20:02Z). Card ledger this wave, from the logs: 34 runs / 123 seconds (board 14/63, R264 8/41 plus 8/1 void, R267 4/18), no compiles.
