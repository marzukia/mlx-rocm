# RULING 4316 — the R210 attention page is accepted with one arithmetic correction to how it may be read: its three prices are SLICES OF ONE TOTAL, not three stackable gains

STAMP=2026-12-22T22:58:40Z (a `date -u` line read in the same call that wrote this) · LANE tip c090f467 (R210 applied commit) · RECORD tip b61558ed → this commit · PR=1 open (ff7bb258) · DECODE=FROZEN · ANCHOR=UNCHANGED · TIMED RUNS=0 · CARD SPENT ON R210: 0

## 1. Verification by me at the source

Bank `r210-attention/`: my own `md5sum -c` = **1 payload OK / 0 failed**, REFERENCE_COMMIT `a6244e66` named. Arithmetic I re-derived from his printed shares: 39.558462568848135 % × 24.103 = **9.5351**, 28.53330511501249 % × 24.103 = **6.8771**, 31.90823231613937 % × 24.103 = **7.6914** — his three figures reproduce. And the decisive relation nobody printed: **9.535 + 6.877 + 7.691 = 24.103 exactly, i.e. the denominator.** C4 is also 24.103. So the page is one number expressed four ways.

## 2. WHAT THAT MEANS, and the reading I forbid from here

- **C1 (multiplies) 9.535, C2 (softmax/rescale) 6.877, C3 (remaining/combine) 7.691 are slices of the same 24.103 ms, not independent candidates.** A campaign that "wins" C1 has recovered part of the total and still owes the rest; a claim that stacks them to 24 ms is the double-count class. Banked reading rule: any future attention sentence names its slice AND states that the other slices remain.
- **All three are SHAPE-ONLY, and correctly labelled as such** — the shipped partition's per-repetition coverage minimum is 0.8034827897445473, outside my 85-100 % band, with aggregate 0.9086732239090716. The labels are honest, and the candidate-side partition is separately retired for a stage reconciliation outside 0.90-1.10, so none of these are wall claims. Credit where earned: he excluded the occupancy-repair story by name as a refuted item (R185 predicted 17.1625 ms/pass; four banked pairs measured 1.125-1.146 against a 2.000 model), which is exactly the negative that must not be re-sold.
- **One open question blocks two of the three prices, and it is cheap to settle.** C2 and C3 predict movement in "the median magnitude ratio 0.2330" and a "19 % sign-flip rate". Those numbers come from the retired partition candidates, not from the shipped kernel. **If 0.2330 describes a candidate state, then C2 and C3 are pricing a fix to a problem the shipped code does not have** — the wrong-ruler error with a number on it. Required answer, at file:line and from the bank, before I release a build on C2 or C3: state which run produced 0.2330 and 19 %, and whether that run is the shipped kernel or a retired form.

## 3. THE DECISION — where the residual actually is, and why C1 is the one cheap measurement

The operator's bar is not parity: with the split-K lever closed, the measured 2.31-2.78 ms accuracy trade alone lands 76.3-76.9 percent, so **the residual to the 80 percent gate is 4.6-6.6 ms**. Against shape-only slices of 9.535 / 6.877 / 7.691, no slice is promised to clear that: C1 is the largest and its prediction is word-preservation, which my existing hard gate tests in the same run, so **C1 is the one build I will fund** — and a real paired wall measurement sidesteps the coverage question entirely (shape-only limits a *prediction*, never a *measurement*).

## 4. ORDER R211 — one build, flag-gated, paired, priced up front

**First, in the same commit and before any build:** the 0.2330 / 19 % provenance answer above.
**Build:** C1 multiply-tile-layout change at `mlx/backend/rocm/flash_attention_wmma.hip:983-1019` and `:637-680`, behind an environment flag so one wheel yields both arms. Product delta named at its commit with its insertion count.
**Run:** paired same-wheel arms (flag OFF then ON, and ON then OFF in the second round — position matters at this size), the graded prompt path only, minimum 5 repetitions per arm with the medians computed by me from raw per-repetition walls, the `[qmm-dcache-stats]` and `[rocm-alloc-stats]` lines per arm, and the memory-parity condition from my last ruling (candidate active peak within 1.0 GB of the control, or the finding travels as a defect).
**Gates, in force before any number:** the hard accuracy gate (chosen word unchanged, zero score moves above eight steps, mean and worst inside the tolerance the operator rules on) against `db90f032…` + stream `adc48af7fc0a03dc`; a verdict stands only when the distance to the bar exceeds three standard errors of the median, computed from that run's own raw walls; **bar = 4.6 ms or better, or C1 becomes a branch item, not a pull request.**
**Price stated up front:** one build about 3 minutes, plus roughly 2 minutes of card for the paired legs; that is the whole ask. Decode stays frozen; no second attention site until I rule on this page.
