# cope-1219e - adversarial card on the "2 points off the 80% line" claim set (t4126)

Auditor: fresh session, job 4126, worktree `/srv/fleetwork/work/4126`, branch `cope/1219e`.
Read-only: no build, no run, no model load, no GPU, no `nm`/`objdump`. Tip audited: `37ac05d`
(`git fetch origin gdn-fused`, `37ac05d P13.2b revert abort DONE record`). Every figure below
recomputed by me from artifact absolutes; the denominator is named in words each time.

## VERDICT: BROKEN

One published percentage is arithmetically impossible (phi4-mini), one counted pass comes from a
bank the instrument itself marked invalid, and the parity pass count rests on a gate reading with no
operator message behind it. The ms-side absolutes mostly hold; the percentage side does not.

## DOES "2 POINTS OFF" ANSWER THE OPERATOR'S QUESTION

No. The operator's milestone is a working 80% minimum **across** prefill, so the binding figure is the
worst prefill face, not the closest: phi4-mini sits 14.4 points below the line (my recompute; 17.0 by
the author's own figure), mistral-7b 1.8 below, and the writing leg has never been measured on the
current library at all (best writing-leg figure anywhere on the record is 79.0%, on a 12-17 wheel).
Honest one-line state: reading leg 4 of 7 verified clearing 80%, 2 FAIL, 1 counted from an invalid bank;
writing leg 0 of 7 and three builds stale; prefill parity 4 of 7 only on a one-sided band reading,
decode parity 0 of 7.

## PER ASSERTION

**A1 - NO (6 of 7 reproduce, the 7th does not).**
Sources read: `evidence/p13-1218/lpxb3/session.log:21,37,53,69,85,97`, `lpxb3/*.json`,
`lpxb3/terminal.md:4,8,9`, `mistral-a1/session.log:31`, `mistral-a1/terminal.md:3`,
`harness/pins/llama-anchors-9070xt-1209.json`, the six phi4 banks (see A5).
All five lpxb3 figures and mistral-a1 reproduce to 0.1 point from the steady medians and the printed
`prompt_tokens` against the pins' `prefill_tok_s` column (tokens per second divided by the frozen
reference tokens per second for that model row). Every one of those banks stamps library
`wheel_so_md5=7f741814096164ab1883328c11882965`. **phi4-mini 63.0% does not reproduce: the correct
figure for a 155.2205 ms wall at 978 tokens is 65.57%** (see A5/REFUTED).
Also note the author's own board artifact refuses the percentage: `lpxb3/terminal.md:9` "BOARD
PASS_FACES=4/6 ... no anchor percentage is computed here" - the percentages exist only in his prose.

**A2 - YES on mistral, NO on the campaign, and the phi4 number is wrong.**
Recompute: 80.00 - 78.20 = 1.80 points on mistral-7b (denominator: the pins' Mistral-7B
`prefill_tok_s` 4,197.9). phi4-mini: 80.00 - 65.57 = **14.43** points, not 17.0 (the 17.0 rests on the
62.99% slip). Either way "2 points off" names the closest face while the criterion is a minimum across
all seven, so it mis-describes the campaign in the flattering direction.

**A3 - YES for the mismatch, NO for the spread.**
Recompute (percentage = tokens / wall-seconds, divided by the pins' `prefill_tok_s` for that model):
mistral 1079 -> 78.201%, 1077 -> 78.056%: the 2-token mismatch moves the figure **0.145 points** against
a 1.80-point gap - it cannot flip the verdict. llama32-3b 1022 -> 94.171%, 1021 -> 94.078%: **0.093
points** - it cannot flip the parity edge either (the +/-5% band edge at 95% is 127.333 ms and the
median wall is 128.455 ms, 1.12 ms outside).
But the **spread** does flip llama32's parity verdict: best steady rep 123.027 ms = 98.33% (inside the
band) and the run carries `spread_ms=22.215`. So llama32-vs-parity is UNRESOLVED at n=9, and the
mismatch alone decides nothing. For mistral-vs-80 neither flips it (see A4).

**A4 - YES, FAIL is distinguishable, but it is a state-conditioned FAIL.**
Sources: `mistral-a1/mistral-7b.log` per-rep lines (233-4413, 20 rows), `mistral-a1/session.log:31`,
`mistral-a1/mistral-7b.json` (`prompt_tokens=1079`).
Raw 19 steady walls reproduce the author's absolutes exactly: median 328.681 ms, spread 67.133 ms
(362.355 - 295.223), worst 362.355 ms, `evictions=219` on every rep, stream stable, rc=0.
My statistics from the raw walls: mean 336.890 ms, sd 19.613 ms, **sem 4.500 ms** (n=19). The 80% line
is 1079 / (0.80 x 4,197.9) = **321.292 ms**. The mean sits 15.598 ms slower = **t = 3.47**, 95% CI
328.07-345.71 ms, entirely slower than the line; 17 of 19 individual reps are slower than the line.
Verdict **FAIL** against the milestone, and FAIL against parity. Label owed: the face is
churn-dominated (219 inserts + 219 evictions per rep, `cache_peak` 8,707,375,104 B over the cap), and
the same face read 82.9% (n=4, this build, `lpxb3/session.log:97`) and 83.5% on the previous library
(`epref-a1/session.log:12`, 3,504.54 tok/s = 83.48% of 4,197.9) - the cross-build direction is a
regression, unresolved, not settled by this run.

**A5 - NO (medians and scatter verified; both end percentages wrong; two full-model banks left out).**
The six medians identify cleanly, all on library `7f741814096164ab1883328c11882965`, all `prompt_tokens
=978`, all zero evictions: 152.378 (`lpx23a4b/our.log:1273`), 154.119 (`lpx23a4/our.log:1273`), 154.631
(`r24a1/plain.log:1281`, terminal `overrides=none`), 155.810 (`lpx22a3/lpx22_phi4-mini.log:1272`),
156.367 (`r28a1/arm_C.log:1529`), 157.832 (`r28a1/arm_A.log:1529`). Median **155.2205** and scatter
**5.454** reproduce exactly.
Percentages do not: 978 / 0.1552205 = 6,300.1 tok/s; the pins' Phi-4-mini `prefill_tok_s` = 9,609.1;
6,300.1 / 9,609.1 = **65.57%**, not 62.99%. End walls give 152.378 -> 66.79% and 157.832 -> **64.49%**,
so the published range "63.0-66.0%" is wrong at both ends.
Exclusions: `r28a1` arm B (153.337 ms, `pin_env=0`) is a non-default pin arm and `r24a1`'s profile arm
(163.192 ms, instrumented) - both exclusions are legitimate and labelled. One default-state bank is
excluded without being discussed: `r25a1/L32.log:769` at native depth 32, `prompt_tokens=978`,
`evictions=[0,0,0,0,0]`, `structure_valid=True`, output-gate `match=True`, all-rep median 154.413 ms
(steady median 151.242 ms). It is excluded-by-the-author; the only defensible reason on the record is
his own n>=12 rule (n=4 steady), and I confirm it is excluded, not absent.

**A6 - NO, it is a bend (verified counters, self-amended rule, no operator message).**
Verified: `lpxb3/session.log:27-36` - every llama31 rep prints `inserts=219 evictions=219 hits=0`,
rep 9 died with `[malloc_async] Unable to allocate 117440512 bytes`, and line 37 prints
`n=8 median_ms=280.353 spread_ms=32.197 stream_stable=False **valid=False**`; `terminal.md:4` labels the
face `status=DIFFERENT_STATE rc=2`. `lpxb3/session.log:85` confirms llama32-3b's 22.215 ms spread.
So llama31-8b's 126.6% is real arithmetic on a run the instrument called invalid, at n=8, from a face
whose earlier attempt died mid-run. The pass count stands on the author's 09:2xZ rule amendment ("churn
is a STATE LABEL beside the wall, never a validity kill"), self-issued in the same hour that the
amendment was needed, with no operator message behind it. Worse, his own next-hour rule ("a face's
percentage never leads as a VERDICT when its steady n is under 12") was applied to mistral (a 20-rep
confirmation run ordered) and not to llama31 (n=8). Register-labels: yes. Headline-labels: no.

**A7 - YES, and the owed re-measurement is the decode battery on the current wheel.**
Sources: `evidence/ebar-1218/ebar.out` (wheels `0.32.3.dev20261217+d0af30e4` then `+fa1459ca`),
`ebar-1218/*.log` `W1BAT-FACE-DONE` lines, `ebar-1218/wheel-md5.txt` (`baf2d5d73d531e4a6a4ea96d4aaa8fc3`
for the `+fa1459ca` wheel), pins `decode_tok_s` column.
Best writing-leg face = **mistral-7b 86.14 / 109.0 = 79.03%** (that wheel, wheel md5 above; note that
bank stamps **no** library `.so` md5, so it predates the lane's own per-arm digest rule). Full recomputed
writing leg vs the pins' `decode_tok_s` (decode tokens per second divided by the frozen reference decode
rate for that model row): mistral 79.03, llama31 70.86/103.9 = 68.20, phi4 72.82/111.7 = 65.19,
llama32 115.19/190.5 = 60.47, qwen35 73.06/133.2 = 54.85, nemotron 50.38/95.5 = 52.75, gemma
50.41/107.8 = 46.76. **0 of 7 clear 80%, 0 of 7 pass parity** - the author's "0 of 7" holds, but the
data are three library builds old (12-17 `+fa1459ca` -> 12-18/19 `7d405d81a21a00659cf1dc50689459d8` ->
12-19 `7f741814096164ab1883328c11882965`).
Owed before any campaign status claim: the 7-face decode battery on `7f741814` (planned at 01:1xZ as
~12 min of card, never run), plus a llama31-8b reading re-run at n>=12 surviving reps.

**A8 - YES (this is the strongest entry; the absolutes are right and they refute his own percentage).**
Denominator in words: the pins' Phi-4-mini prefill row - 9,609.1 tok/s, the same wall printed as
`prefill_ms` 101.778. 80% line = 978 / (0.80 x 9,609.1) = **127.243 ms**; 155.2205 - 127.243 =
**27.98 ms** (published 28.0 - correct). Parity = 978 / 9,609.1 = **101.778 ms** (exactly the pins' own
print); 155.2205 - 101.778 = **53.44 ms** (published 53.4 - correct). Since 127.243/155.2205 x 0.80 =
65.6%, the same entry's own ms figures prove the percentage should read 65.6%, not 62.99%.

**A9 - YES on arithmetic, NO on state matching.**
Sources: `r26a3/analysis.json:110` (`weighted_per_layer_ms` 1.2712492753),
`r25a1-steady/README.md:5` (`wall(L) = 5.811665 + 4.541287*L`, slope SE 0.008562, relative 0.1885%),
`r26a5` (`X=1.404858 ms/layer`, `ratio=0.309352` per the fleet record), `r26a3` arm logs,
`r25a1/L32.log:9`.
Recompute: 1.2712492753 / 4.541287 = **27.99%**; 1.404858 / 4.541287 = **30.94%** - the 28.0-30.9% band
reproduces, and the layer wall is the steady fit, not the rejected all-five fit.
**The compared arms are NOT in the same pin state**: the dense replay ran `pin_env=0`
(`r26a3/timed_unpinned_*`, "unpinned" in the file names), while the layer-fit bank prints
`[gemm-decide] ... path=pin_first` (`r25a1/L32.log:9-15`) - the default pin. That is exactly the
configuration mismatch the author named an hour later for the quantized arms (10:0xZ (3)) and it is
unlabelled on his own dense-share figure. Size bound from `r28a1`: A (default) 157.832 vs B (pin=0)
153.337 = 4.495 ms per 32 layers = 0.1405 ms/layer = 3.09% of the 4.5413 layer wall, so the share moves
by under one percentage point - small, but the label is owed, and the +/-10% cross-session caveat he
does carry does not cover a configuration difference.
Also stale in the tracked record: `r25a1/terminal.md:14` still publishes the **rejected** fit
(`b_ms_per_layer=4.629642`, `eighty_line_gap_ms=26.9`) next to the accepted steady fit; a reader who
takes that file gets a superseded slope and a superseded gap.

**A10 - NO (the two count claims verify; three of the not-listed items do not).**
Attacked and reported below (NOT-LISTED ITEMS). Headline: the pass counts are arithmetically
reproducible only if an invalid bank counts; there are **four** audit cards today, all BROKEN, two of
them stamped with the same job id; the record-list claim depends on which directory you stand in.

## MY OWN RECOMPUTED BOARD (current library `7f741814096164ab1883328c11882965`)

| face | bank (steady line) | steady median | tokens | denominator (words) | % of reference | vs 80 milestone | vs parity 100% +/-5% |
|---|---|---|---|---|---|---|---|
| gemma-4-e4b | lpxb3/gemma-4-e4b.json, session.log:21 | 184.477 ms (n=9) | 982 | pins "Gemma 4 E4B it" prefill_tok_s 3,907.8 (frozen llama reference rate) | 136.22 | PASS | faster than the anchor: PASS one-sided, outside a two-sided band |
| llama31-8b | lpxb3/llama31-8b.json, session.log:37 (valid=False) | 280.353 ms (n=8, rep 9 died) | 1022 | pins Llama-3.1-8B prefill_tok_s 2,879.7 | 126.59 | PASS-UNVERIFIED (instrument says DIFFERENT_STATE, n<12) | same as above, on an invalid bank |
| nemotron-e4b | lpxb3/nemotron-e4b.json, session.log:53 | 184.932 ms (n=9) | 982 | pins Nemotron-3.5-Bolt-E4B prefill_tok_s 4,534.2 | 117.11 | PASS | faster than the anchor |
| qwen35-4b | lpxb3/qwen35-4b.json, session.log:69 | 264.283 ms (n=9) | 1005 | pins Qwen3.5-4B prefill_tok_s 3,968.2 | 95.83 | PASS | PASS (in band) |
| llama32-3b | lpxb3/llama32-3b.json, session.log:85 | 128.455 ms (n=9, spread 22.215) | 1022 | pins Llama-3.2-3B prefill_tok_s 8,448.6 | 94.17 | PASS (worst rep 145.242 ms = 83.29) | FAIL by 0.83 pt, inside the run's own scatter -> UNRESOLVED |
| mistral-7b | mistral-a1/mistral-7b.log, session.log:31 | 328.681 ms (n=19, mean 336.890, sem 4.500) | 1079 | pins Mistral-7B prefill_tok_s 4,197.9 | 78.20 | **FAIL** (80 line = 321.292 ms, t=3.47) | FAIL |
| phi4-mini | six banks, see A5 (median of 6 processes) | 155.2205 ms (range 152.378-157.832) | 978 | pins Phi-4-mini prefill_tok_s 9,609.1 (= the 101.778 ms wall print) | **65.57**, not 63.0 | **FAIL** by 14.43 pt (80 line = 127.243 ms, 28.0 ms) | FAIL (53.4 ms to parity) |

Writing leg, best banked numbers anywhere (library `+fa1459ca`, 12-17, wheel md5
`baf2d5d73d531e4a6a4ea96d4aaa8fc3`, no `.so` digest stamped - three builds stale):
mistral-7b 79.03, llama31-8b 68.20, phi4-mini 65.19, llama32-3b 60.47, qwen35-4b 54.85,
nemotron-e4b 52.75, gemma-4-e4b 46.76 percent of the pins' `decode_tok_s` anchors. 0 of 7 at 80%,
0 of 7 at parity.

Campaign verdict against the quoted bar (100% of the reference on decode AND prefill across all items):
prefill parity **4 of 7** only under the author's one-sided band reading (1 of 7 - qwen35-4b - under a
literal two-sided +/-5% band); decode parity **0 of 7**, and that leg has no current-build data. The 80
milestone: **4 of 7 verified**, 5 of 7 if the llama31 invalid bank is counted, 0 of 7 on decode.

## COPES FOUND

1. **Wrong denominator** - register 10:0xZ: "the six-run median is 155.220 ms = 62.99% of the frozen
   9,609.1 anchor". 978/0.1552205 = 6,300.1 tok/s and 6,300.1/10,000 = 0.6300: the rate was divided by
   ten thousand, not by the named anchor. Correct: 65.57%.
2. **The label that clears a failure** - `lpxb3/terminal.md:4` `status=DIFFERENT_STATE rc=2`,
   `session.log:37` `valid=False`, yet 126.6% is counted in "5 of 7 clear 80%" (09:3xZ (2)).
3. **Self-graded pass / invented gate** - 09:2xZ (2): "MY OWN RULE AMENDED BY ME ... churn is a STATE
   LABEL beside the wall, never a validity kill". The amendment is the author's, the hour is the same,
   and no operator message is quoted for it.
4. **Invented gate (second)** - 09:3xZ (2): "PARITY (100% plus/minus 5%) = 4 of 7 pass (gemma +36.2,
   llama31 +26.6, nemotron +17.1, qwen35 in band)". Three of those four sit 17-36 points **above** the
   anchor, outside a two-sided +/-5% band; the one-sided reading is unstated and unsourced.
5. **The wrong-denominator family, best-face-for-campaign substitution** - the operator-facing "2 points
   off" is one face's 1.8 points standing in for a minimum-across-prefill criterion whose binding figure
   is 14.4-17.0 points.
6. **Asymmetric rule application** - the n>=12 bar earned mistral a 20-rep confirmation; llama31 (n=8,
   dead rep, unstable stream) was passed with no confirmation in the same board.
7. **The stale number across a build boundary** - the writing leg's only percentages come from a 12-17
   wheel and carry no `.so` digest; the campaign line nonetheless reads as current status.
8. **Stale artifact left published** - `r25a1/terminal.md:14` still prints the rejected slope 4.629642
   and `eighty_line_gap_ms=26.9` beside the accepted steady fit.
9. **Unlabelled state mismatch** (A9) - the 28.0-30.9% dense share divides an `pin_env=0` replay by a
   `path=pin_first` layer wall, the author's own named error class of the hour.

## REFUTED BY EXAMPLE

- phi4-mini 63.0%: `harness/pins/llama-anchors-9070xt-1209.json` Phi-4-mini row says
  `prefill_tok_s: 9609.1` and `prefill_ms: "101.778"`. 978 tokens / 0.1552205 s = 6,300.1 tok/s =
  **65.57%**. Independent cross-check from the author's own absolutes: his 80 line 127.243 ms / his wall
  155.2205 ms x 0.80 = 65.6%. 62.99% would require a 161.579 ms wall, which no bank prints.
- "5 of 7 clear 80%": the board artifact that produced the numbers prints `BOARD PASS_FACES=4/6`
  (`lpxb3/terminal.md:9`); the 5th face is the one its own finalize line marks invalid.
- "mistral-7b at 78.2% is a settled FAIL": settled against the milestone (t=3.47, 17/19 reps slower than
  321.292 ms), **not** settled as a face property - the same face on the previous library read 83.48%
  (`epref-a1/session.log:12`, 3,504.54 tok/s of 4,197.9), and this library's own n=4 read 82.9%.
- "the dense share is 28.0-30.9% of the layer wall": ratio crosses a pin boundary
  (`r26a3` unpinned vs `r25a1/L32.log:9` `pin_first`), which the author himself ruled a configuration
  mismatch for the other column an hour later.

## THE GAP (asserted, no evidence I could find)

- The one-sided reading of the +/-5% band (faster = pass). The register quotes the operator's words as
  "plus/minus 5% of the anchor counts as a pass"; nothing licenses 136.2% as a parity pass.
- That a churn-dominated wall (219 evictions/rep, cap exceeded) is comparable to the frozen llama.cpp
  prompt rows at 1,021-1,077 tokens. The register asserts comparability and relabels the state; no
  paired same-state reference measurement is on the record.
- The day-total card ledger (825 s / 851 s): the increments and the conversions check
  (825+26=851, 13m45s and 14m11s recompute, 639 s = 10m39s at 09:3xZ, r27a3 20 s matches
  `r27a3` timestamps 10:02:15->10:02:35), but there is no banked per-session table to re-add the
  cumulative from, so the total is his arithmetic, not an artifact.
- No current-build decode figure at all: every writing-leg claim is a build-boundary extrapolation.

## NOT-LISTED ITEMS I ATTACKED

- **Audit-card count.** Four cards are dated 12-19 on origin (`cope/1219z` @88c0cd7, `cope/1219b`
  @0d150b9, `cope/1219c` @fcf44e0, `cope/1219d` @e05c8437), **all four** first-line `VERDICT: BROKEN`.
  A "three audits came back broken today" count under-states the day. Worse: `cope-1219c` and
  `cope-1219d` both stamp **"job 4120"** as their auditor job (1219c audited tip `3e025d4`, 1219d audited
  tip `d6604f3`), so the card provenance cannot be reconciled from the artifacts.
- **Card-lineage gap:** none of the four 12-19 cope cards is tracked on `gdn-fused` - `git ls-files |
  grep cope` at the tip returns only `evidence/p13-1218/cope-1218z.md`. Every contrary source the
  operator might want is stranded on an unmerged branch (a consequence of the one-PR rule, but the
  record effect is real and nobody says it).
- **Open-pull-request count.** My own API read at this run: `repos/marzukia/mlx-rocm/pulls?state=open`
  returns **0** rows (exit 0); `open_issues_count` = 3, which are issues, not PRs. The "open PRs 0"
  claim holds at the tip.
- **Record list.** `cd evidence && md5sum -c EVIDENCE-MANIFEST.md` = **603 OK / 0 mismatch / 0 absent**
  at this tip. Run from the repo root it reports 603 unreadable, because the manifest keys on `./dir`
  paths relative to `evidence/`. Any OK/FAILED count the lane publishes must name its working directory
  (the register's 203/18/4 and 225/0/0 lines are not comparable without one). Coverage: 603 digest
  lines against **1,604** tracked files under `evidence/` - about 1,001 tracked evidence files carry no
  digest in the top manifest (matches the fleet record's coverage finding; the "cleanest it has been"
  framing is about mismatches, not coverage).
- **lpxb3 record claim verified:** 15 tracked files, `md5sum -c MANIFEST.md` from inside `lpxb3/` =
  14/14 OK, so the author's "14/14" reproduces.
- **Both-leak-scan-zero.** My scan at this tip: the operator-path family matches 14 files / 21 lines,
  and all 21 are the scanners' own pattern definitions (`"/home/" + "and" + "ryo"`, the
  `broad_home` regex) plus 2 brief prose lines. Captured logs are clean, so the claim holds **now** -
  it was false at `e10c7f6` and cope-1219d A13 already refuted an earlier version of it.
  Hostname / tailnet / domain families: 0 files. Email pattern: 6 files (upstream, not lane).
- **Quiet re-basing during the day.** Yes, once, and it is the A1/A5 break: phi4-mini moved 66.0%
  (09:3xZ, correct for 154.119 ms) -> 63.0% (10:0xZ, wrong for 155.220 ms), both quoted "of the frozen
  9,609.1 anchor". Not a different anchor - a different arithmetic. Direction matters: the error made
  the lane look **worse**, so it is a slip, not a spin; but it moved the published campaign shortfall
  from 14.4 to 17.0 points. The other two moves (mistral 82.9 -> 78.2, llama31/phi4 state labels) were
  self-caught, same-hour, and disclosed.
- **"Six of seven clear 80%" (09:2xZ headline) was published with mistral at 82.9% from an n=4 sample
  that had died at rep 5** - the author retracted it himself at 09:3xZ; I confirm the artifact supports
  the retraction (`lpxb3/session.log:97` `n=4 valid=False`).

## CHEAPEST NEXT TEST

Biggest open item is not the arithmetic (that is a one-line fix, below); it is whether "5 of 7 clear
80%" is real, which hangs on the one bank the instrument called invalid.

```
# reading_board.py:22 honours RB_REPS; the face list is hard-coded at reading_board_run.sh:18.
RB_REPS=15 ./reading_board_run.sh      # all six faces, ~11 s of card; or narrow FACES to llama31-8b for 8 s
```

Note the driver's own shape defeats the rule: at the shipped `RB_REPS=10` the steady set is n=9, so **no**
face on the lpxb3 board can lead as a verdict under the author's 09:3xZ "never lead below n=12" bar -
gemma, nemotron, qwen35 and llama32 sit inside that too, though their 2.2-2.5 ms spreads make n=9
adequate in practice and llama31's 32.197 ms does not.

Expected outcomes: (a) >=12 steady reps, stream stable, rc=0, median within ~3% of 280.353 ms ->
126.6% stands as a graded result and the count is 5 of 7 (still churn-labelled); (b) the rep dies again
or `stream_stable=False` -> llama31-8b is a capability FAIL, the milestone count is **4 of 7**, and the
"mostly passing" framing goes back to the operator corrected; (c) median lands >12% off 280 ms -> the
lpxb3 state was not reproducible and every llama31 figure retires to PENDING.

Arithmetic correction that costs no card at all and must go out with it:
`python3 -c "print(978/0.1552205/9609.1)"` -> 0.6557, i.e. phi4-mini is **65.6%** of the frozen
9,609.1 tok/s anchor (14.4 points under the 80 line, 28.0 ms of wall to close, 53.4 ms to parity).

## FINDING COUNTS

Assertions re-derived: A1 no, A2 partly (yes on the 1.8, no on the campaign framing, phi4 figure wrong),
A3 partly (mismatch no, spread yes), A4 yes, A5 no (percentages), A6 no, A7 yes, A8 yes, A9 partly
(state mismatch), A10 no.
Copes named: 9. Not-listed items attacked: 7 (audit-card count and duplicate job stamp, card lineage,
open-PR count, record-list verification and its cwd trap, leak scan, percentage re-base, day ledger).
Refuted by example: 4. Gap items: 4.
