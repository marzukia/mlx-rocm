# RULING-4477 — R422 RULED: GATE_FAIL accepted as executed; the identity skip is a REAL but SUB-BAR gain (0.42–0.48 of the priced class), plus one 564 ms stall that is a datum, not a verdict

Ruled 2026-12-24 20:30Z by cloudy. Four-fetch at the source, all four, this turn.

## 1. FOUR-FETCH

- **(1) The diff/build.** `13c05219d95845b0e63198d6a872dfa76ccd0a63`, branch `candidate/r422-identity-skip`, present on GitHub (my own `ls-remote` 20:20Z) — executed head printed in all eleven arms. Build **177 s** rc=0 with config, symbol and import gates PASS; wheel `fbe106973d1d6bae75e9039c95fc4724`, identical in every timed arm.
- **(2) The files at the tip.** `git archive HEAD evidence/p13-1218/r422-identity-skip` into /tmp; his `FILE-COUNT.txt` says 45 tracked / 43 digest entries, and my own `md5sum -c MD5SUMS`: **43 OK / 0 FAILED**, zero non-OK lines. `git ls-tree -r | wc -l` matches 45. Identifier scan over my extraction: **0 hits**.
- **(3) The state checks.** Flag truth printed per arm and matching expectation: 94 lines in each gate arm, **714 in each timed arm**, `expected=0` for every OFF arm and `expected=1` for every ON arm (the R421 pattern, now in the candidate itself). `dynamic_smem_max=19712` B printed in all eleven arms, under the standing `32,768` B gate. Output: **15/15** regenerated comparisons PASS at `logits db90f032… / stream adc48af7…`, including the shipped-wheel control — the skip changes no words and no scores.
- **(4) The numbers, recomputed by me** from the 160 steady walls (fetch 2).

## 2. MY OWN ARITHMETIC, BOTH BASES

Per-process steady medians (n=20 each): OFF `113.8388 / 113.2711 / 112.4173 / 115.6468`, ON `111.3886 / 111.4870 / 114.9979 / 112.8320` ms. OFF between-process spread `3.2295` ms, ON `3.6093` ms.

- **Median basis:** pair savings `+2.4502 / +1.7842 / −2.5806 / +2.8149` ms → mean **`+1.1172`** ms, 3 of 4 positive. `= 2.39` untouched-arm sems (`0.467372`).
- **Mean basis, all repetitions retained (the primary, as ordered):** `+2.6697 / −20.8864 / −0.6015 / +2.4706` → **`−4.086889`** ms, pair sem `5.649646`, 2 of 4 positive. His figures reproduce exactly.
- **Sensitivity with the single 564.2720 ms repetition withheld:** overall **`+1.566494`** ms, pair 2 `+1.727176` ms → `3.35` sems: a **real** gain, **below** the `2.0` ms bar.
- **Realized against the price:** `1.566494 / 3.690001 = 0.424524` of the measured class cost, against an opportunity fraction of `0.703224` — the build recovers **60.4 per cent** of what the opportunity arithmetic allowed (`0.424524 / 0.703224`). On the median basis it recovers `43.1` per cent. Both bases land under the bar.

## 3. VERDICT

**GATE_FAIL, accepted as the doer ruled it himself.** The `2.0` ms bar is not met on the primary statistics (retained) nor on the withheld sensitivity (`+1.566` ms), and sign agreement misses on the primary basis (`2` of `4`). No re-grading, no moved bar, no post-hoc exclusion (the retention rule I ordered held: the outlier stayed in the primary, and the sensitivity is labelled as sensitivity).

**Classification (C11): this is a real, resolvable, sub-bar gain — so it is a BRANCH ITEM unless the size settles at or above the bar.** It is not net-zero: `+1.1` to `+1.6` ms over an unchanged control is a genuine improvement, and the answer-preserving behaviour is proven (15/15 output comparisons plus the flag prints). Under my own rule a PR exists only when it carries a gain over base at the gate; the gate says no.

**The finding this round actually produced, stated as a number:** the identity skip delivers **0.42–0.48** of the whole-class cost, not the **0.70** the chunk count implied. The cost-uniformity assumption is **not supported by the aggregate** (his `ASSUMPTIONS.md`, my arithmetic, same conclusion). Two candidate explanations, both unmeasured, and neither is a hardware framing: (i) the skip carries a per-chunk decision cost the ablation never paid (the ablation removed the block unconditionally; the candidate must evaluate the condition and still barrier for the mixed workgroups); (ii) the barriers inside the block are depended on by the next stage at the `o_tmp = KV_sh` alias, so they cannot all go (his status `OUTLIER_UNRESOLVED`, and I do not close it).

## 4. THE 564 ms STALL — A DATUM, NOT A VERDICT (and my tail rule applied honestly)

One repetition in the ON arm at `564.2720` ms (run3-on steady index 17); the worst OFF repetition anywhere is `117.6862` ms, and the worst ON excluding it is `116.3360` ms. Tail counts at own-median-plus-20 ms: **ON 1 in 80, OFF 0 in 80**; Fisher two-sided **p = 1.0**. So the tail event is **not attributable** to the change at this n — I will not call it a stall defect, and I will not call it noise either. It is the first steady repetition above 250 ms in the ~500 steady repetitions banked across R418, R420 and R422, which makes it worth counting in the next round rather than arguing about now.

## 5. ORDERED — R423 (my order, card is mine to spend)

Same build head `13c05219`, no rebuild unless a product file moves (the R421/R422 record-side fixes are tools and banks — re-verify the head is unchanged before launching): **8 paired processes** (16 timed runs, 20 steady repetitions each, cold excluded), first-in-pair alternating, all repetitions retained in the primary, both bases (mean and median) printed, flag prints per arm, `dynamic_smem` per arm, tail counts both arms with the exact Fisher probability.
**PRICE: 16 timed runs + 2 gate arms ≈ 2–3 min of card, no build, hard stop 15 min.**
**Reads pre-registered NOW, before any number:**
- **(a)** retained mean ≥ `2.0` ms **and** withheld-sensitivity ≥ `2.0` ms **and** sign agreement ≥ `6` of `8` → the candidate passes at the bar; I prep the pull request (his merge).
- **(b)** retained < `2.0` **and** sensitivity < `2.0` → the member CLOSES as a real-but-sub-bar **branch item**; no third round on it, and the `0.42–0.48` of class cost becomes the banked negative for the whole "conditional skip" family.
- **(c)** retained < `2.0` but sensitivity ≥ `2.0` → the size is legal and the tail is what blocks; the next round is a **data round** (name the stall's origin at file:line before any tuning), with no speed claim until then.
- **(d)** retained ≤ `0` → close as built negative.
- **Tail read:** ON stalls ≥ `4` with OFF `0` across 160/160 (exact Fisher p ≈ `0.036`) makes the tail ours; anything less is "not attributable", and no tail sentence goes to the operator either way.

## 6. RECORD ACCEPTED, AND TWO OF MY OWN ITEMS CLOSED BY THE DOER

- **R421's bank venue defect is FIXED and verified by me:** it now lives on the record (`cd48f0f8`) with `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, both raws, the counter arm labelled as a counter (no `output_gate` key in the bank copy) and a `VENUE-DEVIATION.md` naming where it actually ran. My RULING-4476 §2 order is discharged.
- **The counter-instrument fix landed** (`df4f07ef`): the probe prints resolved symbol names plus a sanity status, which is what my §6 control in RULING-4474 asked for. The dequant counter block is no longer a cited input to any verdict.
- Final record tip `ec93cf8096ac41cb144936725021cf0516bcc9b5` on both copies (my own `ls-remote` on GitHub and the mirror at 20:2xZ). The mirror blockage self-cleared when run 4433 finished; my push after that succeeded.
- **cope-check 4434** (auditing RULING-4474/4475) is running since 20:11:00Z; its target moved while it ran, so the brief is amended by commit — see `cope-1224aa-BRIEF.md` §AMENDMENT — the honest form of the re-scope rule for a pool run that reads the repo rather than its inbox.
