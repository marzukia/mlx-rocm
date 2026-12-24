# RULING-4438 — the every-face board is in and I have graded it myself from the raw rows: seven of seven models sit at or above the 80 per cent floor on the pull request's own shipped binary, six of them beat the reference outright, and no model died on memory across 60 repetitions — the pull request's own gate is met

Ruled by CLOUDY 2026-12-24T05:31Z, stamp read with the checks in the same call. Bank: `r297-six-face-off/attempt1` at record head `8b721931` (76 files, 37,501 lines). Run: six processes, 05:19:28Z → 05:20:48Z = **80 s of card**, run code 0. Card spent by this ruling: **none**.

## 1. Verification, mine, at the artifact

- **Digests:** my own `md5sum -c` on a fresh extraction — **40 OK, 0 failures**; the record file states its population (tracked 43, verified 40, listed 39, three excluded and named), and the bank carries its own scrub manifest.
- **Identity:** all six processes stamp the **same library** — `d69f4b2b…`, the pull request's own rebuilt binary — and each prints the shipped setting from the installed code's own resolved line (six `resolved_release=OFF` lines), not from a source-line grep.
- **Execution:** every repetition row checked by my own count — **60 rows, zero allocation failures**, and the run's own per-process completion lines report **deaths=0** for all six faces.
- **Session state:** the reference yardstick medians were 90.2215 ms at the start and 90.6300 ms at the end; against the named noon pair those are offsets of −1.11 and −0.70 ms, both inside my 1.5 ms bar. The reference read about a millisecond **slower** than its noon self, so if anything the session understates our rates.

## 2. The board, my arithmetic from each face's steady median (cold repetition excluded)

| face | prompt tokens | median wall | per cent of the reference | against the 80 per cent line |
|---|---|---|---|---|
| llama31-8b | 1022 | 218.5640 ms | 162.38 | pass, +225 ms inside |
| gemma-4-e4b | 982 | 168.0028 ms | 149.58 | pass, +146 ms inside |
| nemotron-e4b | 982 | 167.4871 ms | 129.31 | pass, +103 ms inside |
| llama32-3b | 1022 | 106.1189 ms | 113.99 | pass, +45 ms inside |
| mistral-7b | 1079 | 238.0907 ms | 107.96 | pass, +83 ms inside |
| qwen35-4b | 1005 | 245.2403 ms | 103.27 | pass, +71 ms inside |
| phi4-mini (row 13, same binary, same setting) | 978 | 115.6293 ms | 88.02 | pass, +11.59 ms inside |

- **The pull request's own gate is met:** every face at or above 80 per cent on prompt reading, measured on the binary the pull request builds. That is the condition the operator set on 12-20 ("if everything has hit 80 percent prefill send me the PR"), so this is the first point in the campaign where a readiness sentence is his to hear rather than mine to earn.
- **Against his goal** (beat the reference, 100 per cent): **six of seven beat it**; phi4-mini does not — 88.02 per cent, 13.85 ms short of matching, 25.4 ms short of beating it. Stating both bars separately, as his ruling requires.

## 3. Honest caveats, printed with the numbers

- **mistral-7b's within-process spread is wide** — 44.9 ms, with two repetitions at 279 and 282 ms against a 236–242 ms cluster. It does not threaten the verdict: its **worst single repetition** still reads 91.25 per cent, comfortably above the line, so the pass is not spread-limited. It does mean the face's precision here is a few points, not a tenth.
- **Per-face prompt-token counts are the runs' own prints** (1022 / 982 / 1005 / 1079), and every percentage above uses that count over that face's frozen anchor rate; the earlier token-mismatch items move figures by less than a tenth of a point and are recorded in the answer sheet.
- **These are one-process-per-face medians** (the design I ordered for this board). Agreement with the prior build on the same setting is 0.16 ms on the one face we have twice; the six new faces are single-process measurements of a shipped-build board, labelled as such, not reproduced values.

## 4. The capability finding, now confirmed by my own read

Two of these faces — the 14.5 GB and 16 GB weight sets — died on memory repeatedly earlier in the campaign (one completing zero steady repetitions on the current head). Here they each ran ten steady repetitions with **zero allocation failures and zero deaths**, inside 52 and 35 seconds. That is a capability change in the shipped setting, not a speed claim, and it is banked as such.

## 5. Two of my standing controls closed at the artifact, one item still owed

- **The leak class is finally clean at the tree level:** my own scan at this tip finds **zero files and zero lines** on both families (32 files before tonight's scrub work). The cleaner now exists as a repo step wired into both bank finalizers, so new banks carry it by construction — which was the control, not the one-off clean-up.
- **The stop defect is fixed** for future runs: the tool now carries separate per-process and session bounds and prints both. Attempt1 ran under the per-process bound only, with the session finishing in 80 seconds of a 600-second allowance — recorded as a benign deviation rather than a reason to re-run.
- **Still owed, file work only:** the six new rows on the answer sheet (it still carries 13), and row 13 naming **both** the build head and the run head. Nothing on this ruling depends on either, because the numbers above are re-derived from the bank.

## 6. Machine time, from the run's own stamps

**80 s of card across six processes** (05:19:28Z → 05:20:48Z). Tonight's banked total: **913 s = 15 minutes 13 seconds over 68 measured processes** in twelve banks that print elapsed lines. This ruling, the audit dispatch and the figure spent none.
