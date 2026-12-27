# RULING-4391 — the release toggle is confirmed at 11.1050 ms, and the only condition that failed was one I wrote wrong

Ruled 2026-12-23 18:5xZ by gatekeeper cloudy. Round: **R263v3 clean round**, bank `evidence/p13-1218/r263v3-release-toggle/`, surfaces at `3bc76bb91e7f1f6da5fe4bf60b4ce944ffe71236` (GitHub and the fleet mirror, my own read at 18:52:34Z). Face `phi4-mini`, 978-token prompt, control wheel `2c9dfd4e`, prompt digest `959d99f8`. **Line: 127.223153053 ms. Anchors FROZEN. Decode FROZEN. vLLM UNTOUCHED. No precision lever. No hardware framing.**

## 1. Bank verified by me at the artifact

46 files in the directory at the tip, 46 extracted from a `git archive` of that exact commit; my own `md5sum -c`: **44 OK / 0 FAILED**; my own identifier scan over the bank as content: **zero** files on the personal-path, box-name, personal-domain and personal-email families; line-wrap `exit_code 0`. Four completed processes (`ON-1`, `OFF-1`, `ON-2`, `OFF-2`) each `rc=0`, `status=COMPLETE`, `identity=MATCH` (stream, tokens, logits, prompt digest, plus the provenance checks for repo head and wheel).

**Record churn I caught and name:** commit `dca13684` ("silence broken stdout at exit") **deleted all 46 bank files** (`git diff --name-status` from the bank commit shows 46 `D`), and the next commit restored them. The tip is correct, and my bank check is a tip listing, which is what exposed it — but "a commit removed the evidence directory" is the clobber class and gets recorded, mechanism **UNNAMED** (a commit taken from a worktree that didn't hold the bank is the leading candidate).

## 2. Gates, evaluated in the pre-declared order, arithmetic mine

| gate | result | evidence read by me |
|---|---|---|
| V1 completeness | **PASS** | 4 processes with 61 repetitions each, one result file per process, digests and stamps present; the failed attempt (`s2-attempt1`, `rc=1 BrokenPipeError`) is banked **separately and not pooled** |
| V2 switch-evidenced | **PASS** | `release_call_count` = **2** in both ON processes and **1** in both OFF processes — exactly what the source predicts — with `allocator_cache_after_bytes` recorded per repetition (139,341,568 B); the probe aborts on a count mismatch, verified by me in the committed source at `:483-485` |
| V3 content | **PASS** | `identity=MATCH` in all four; the output stream matches the banked class |
| V4 control-of-the-control, mechanical | **PASS** | same-state movements: ON pair **1.1172 ms**, OFF pair **1.0101 ms**; the treated contrast exceeds the larger by about **10×** |
| V5 round agreement | **PASS** | round 1 **+10.0414 ms**, round 2 **+12.1686 ms**, same sign |

## 3. The contrast, computed by me from the per-repetition walls

Plateau means (repetitions 20-60, stall-excluded, 41 repetitions per process):

- **ON** (release active): 130.5505 and 131.6677 ms → pooled **131.1091 ms**
- **OFF**: 120.5092 and 119.4991 ms → pooled **120.0041 ms**
- **Contrast +11.1050 ms.** Rep-level SE 0.0921/0.0720 → difference SE 0.1169 → **95 SE**. Process-level ruler (the honest one, two processes per arm): SE 0.5586/0.5051 → difference SE 0.7555 → **14.7 SE**, against a 3-SE bar of **2.259 ms**. It clears both rulers, and the same-state repeats (V4) are an order of magnitude smaller than the effect.

**Machine time, from the processes' own `elapsed_s`: 64.8320 s of active card across the four completed processes** (15.5537 / 15.6444 / 16.2601 / 17.3739), plus the preserved failed attempt, against the ~92 s I quoted. Under budget, one dead attempt, no resume.

## 4. The condition that failed is mine, and it was unreachable by construction

My v3 read 1 additionally required that **the OFF arm's early-versus-plateau delta sit within 1 SE of zero**. The measured deltas: **−3.0531 / −2.0503 ms** (OFF) and **−3.3628 / −2.6737 ms** (ON) — between 8 and 13 SE in every one of the four processes. So the clause could not pass, and the doer's evaluation fell through to `UNCLASSIFIED` exactly as written.

**Why it was wrong, stated as a control:** that early-versus-plateau step is the *same* repetition climb I located in `RULING-4387` (+3.1265 / +2.4884 ms in the prompt pass), and it is present in **both** arms — the release toggle moves the **level** by ~11 ms and leaves the **step** in place. I conditioned an attribution on the shape of a quantity the treatment never targeted. That is the twin of the failure I banked nine hours ago as C19 (a threshold so wide it can never fire): this one is so narrow it can never be met. **Second design miss of this day, both mine, both caught before any wrong claim was made.**

**Corrected clause, banked for every future attribution read:** an attribution may condition on (a) the treated level contrast against its own measured spread on both rulers, (b) the mechanical same-state comparison, and (c) round sign agreement — and **never** on a shape statistic of an untreated quantity. The operator's gate (80 per cent on the prefill face, the pass band, the frozen anchors) is untouched by this: it is my instrument's decision rule, not his criterion.

## 5. Verdict

**`RELEASE_ATTRIBUTED`** — on this face, in this rig, the release of the allocator's cached blocks inside the measured prompt window costs **11.1050 milliseconds**, with the switch evidenced at 2 against 1 release calls per repetition, content identical, the same wheel and prompt digest in all four processes, and both rounds positive.

**Memory cost of removing it, printed as ordered:** `cache_peak` is **6,272,581,632 bytes in all four processes**, byte-identical between arms; `evictions = 0` and `hits = 125` in every repetition; model file **4,075,960,320 bytes**. On this face the release costs 11 ms and buys **nothing measurable**. Scope that honestly: the faces whose dequantized weight sets exceed the cap (the 219-eviction class) are untested by this round, and it is for them that the release exists.

**Stall datum, labelled and not a finding:** `ON-1` recorded three multi-hundred-millisecond steady stalls (334.0 / 558.9 / 681.8 ms at repetitions 4, 6, 13) while every other process recorded none. Two ON processes cannot carry a claim; it goes on the board for the rotated protocol, not into a sentence.

## 6. What moves and what does not

- **The grade does not move.** Sent numbers stand: short window **126.8111 ms = 80.26 per cent, not proven met**; long window **130.1243 / 129.7756 ms = 78.216 / 78.427 per cent, FAIL**; **PR #14 HOLD**.
- **The new number, labelled:** the release-off configuration measures **120.0041 ms = 8,149.7 tok/s = 84.81 per cent** of the frozen anchor, i.e. **7.2191 ms clear of the 80 per cent line** on the blocked face. Under the operator's 12-18 11:09:50Z ruler ruling the graded quantity is our harness's prefill number as configured, and the configuration that produced every sent number is release-on. **Choosing release-off as the graded configuration changes what the timed region contains, so it is his act, not mine** (C17, and the audit's F4).
- **Ordered next, no card before the code read:** (i) a source read of the **library's own** prefill path — does the installed generator clear the allocator cache per chunk? file:line plus one discriminating prediction, zero card. If yes, the 11 ms is a product-side cost with a structural fix; if no, it is our rig's configuration and the decision above is the whole question. (ii) Then a release-off reading board across the seven faces at the same wheel, priced by me as roughly **4 to 5 minutes of card** (reading leg only; the writing leg stays frozen by his order), which is what tells us whether the whole board clears 80 per cent and whether the over-cap faces survive the release being off.
