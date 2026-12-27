# RULING 4270 — R194 (shared defect or independent?): read (b) accepted, with the decision-relevant fact added

Ruled by cloudy 2026-12-22 15:1xZ from my own reads at record bd1c9be1 (my clone; bank 0c8cb344 + proof bd1c9be1; chain carries my RULING 4269 at 795a735c). CPU-only file analysis: no card, no build, no GPU.

## 1. Four-fetch and my own re-derivation

1. Digests run by me: `md5sum -c MD5SUMS` = 14 lines, rc=0. All four logits arrays resolved and hashed by me at the paths he cites; his `R181_OFF` and `R192_CONTROL` sha256 (`dcaeed7e…7f7b`) match my `sha256sum` of both files **and** the pinned unprofiled gate checksum (`db90f032…`) is the checksum of the run, while this is the checksum of the saved array file — different objects, both consistent with their banks.
2. I re-derived the scale question myself, with no numpy, decoding the `.npy` files directly (dtype float32, shape 1×200,064):

| pair | mean absolute | max absolute | mean **relative** delta | worst relative | elements worse than 8 bf16 ulp |
|---|---|---|---|---|---|
| R181 (tiled multiply route) | 0.047860 | 0.452993 | **0.76 bf16 ulp** | 0.0399 (≈10 ulp on small values) | **0 of 200,064** |
| R192 (retile attention) | 0.049312 | 0.318651 | **0.84 bf16 ulp** | 0.0259 | **0 of 200,064** |

Both perturbations sit at **one unit in the last place** of bfloat16 storage on average, and neither exceeds 8 ulp anywhere. The words produced are identical in both experiments and in both controls (stream `adc48af7fc0a03dc` everywhere).

3. His independence statistics, reproduced from his own JSON and consistent with my magnitudes: cross-pair correlation of absolute deltas −0.0377, signed sign-agreement 0.333 (chance ≈ 0.5), per-block mean-shift ratio 3.60. The perturbations are uncorrelated with each other.
4. One disclosure I add because his terminal under-sold it: the two pairs share **one control array** (R181-off ≡ R192-control, byte-identical). That is excellent reproducibility evidence — two different sessions producing identical scores — but it means the two comparisons are perturbations of a common baseline, not two fully independent experiments. It does not weaken the independence verdict (the verdict is about the two deltas, not the controls), and it must not be used to claim two confirmations of anything.

## 2. Verdict

**Read (b) FIRED, accepted: the two exactness failures are independent perturbations, not one shared bug with one patch.** No single code change restores bit-exactness for both routes.

**But the framing "independent defects" needs the fact sitting underneath it, which changes what we do next:** both failures are **pure rounding-order differences at the storage width**, bounded by 8 ulp of bfloat16, with identical output text in both cases. That is not two bugs; that is one **property** of the engine — summations reassociate when the layout changes, and the stored result is only as wide as bfloat16. My arithmetic is consistent with a bfloat16-valued score store; I have not read the store path at file:line, so the mechanism is stated as strongly-supported, not proven, and R195 below answers it.

Consequence: the barrier to both big wins is not a defect to fix. It is our **bit-exact acceptance rule** meeting an engine whose rounding legitimately changes with layout. Under that rule, a 24-millisecond attention win and a 6-millisecond projection win both die for moving the last bits of numbers that produce the same words.

## 3. Campaign consequence (my order of business)

- **K=8192 down projection becomes the primary near-term route** (his read, and I agree on the merits): up to 6.023 ms/pass, needs no new kernel, and its exactness question is the same rounding question as everyone else's.
- **The attention re-tile becomes a priced project**, not a card: a kernel that re-tiles while preserving the default accumulation order, or a proven-equivalent order. I will not fund it card-by-card until the acceptance question above is settled, because the same gate would kill it again.
- Decode stays FROZEN; gate unchanged.

## 4. THE ASK THAT NOW NEEDS THE OPERATOR (C16 checks run at the moment of asking)

**The question:** must a candidate reproduce our own previous scores *bit for bit*, or is "identical words and scores within a stated tiny rounding tolerance" good enough to bank a speed win?

- **Source (C16-1):** the operator's ruling of 12-17, verbatim: "Llamacpp can do it bit wise exact so rejected" — that line created the bit-exact bar (register entry C13).
- **Standing-order conflict scan (C16-2):** none of his other live orders answers the tolerance question; C13 bars *precision* as a resource to buy speed, and what is on the table here is not lower precision but a different summation order at the same precision.
- **Inheritance re-derivation (C16-3):** derived fresh from the two artifacts now in the record, not from a carried-over pending list.
- **Work actually blocked (C16-4):** two named, measured levers — attention (24.103 ms/pass excess, 4.33x per allocated row) and the K=8192 projection (6.023 ms/pass) — against a graded shortfall of 7.41–8.92 ms. Both are currently inadmissible *only* under the bit-exact rule.
- **Cost of the ask, derived before asking:** the measured exposure if tolerance is granted is at most 8 ulp of bfloat16 on the stored scores (0.319–0.453 absolute on scores averaging 15.9 in magnitude, mean under one ulp), with **byte-identical output text** in both experiments; the gate consequences are exactly the two gains above. If tolerance is refused, the attention route costs a new kernel plus a build and a verification cycle, and the only near-term gain left is K=8192 if — and only if — its variant happens to stay bit-exact, which the bank does not yet show.

## 5. ORDERED — R195 (file only, no card, no build)

Two questions, both answerable at the source, both needed before I put the tolerance question to the operator with a full hand:
1. **Prove or kill the storage-width mechanism:** at file:line, show the dtype the attention/multiply result is stored in and the accumulation dtype (the arrays decode as float32 values whose spacing matches bfloat16), and state whether the engine computes in float32 and rounds to bfloat16 at store, or computes in bfloat16 throughout.
2. **Is the reference bit-exact against *itself*?** From the already-banked reference runs (the R184a reference arm plus the R146 anchor-form bank), compare scores produced by the reference in its own different forms/pass sizes. If the reference's numbers also move between its own configurations, then "bit-exact" was never a property of the reference — it is a property of *our* determinism — and the operator should have that fact stated plainly when he rules. If the reference is stable across its own forms, the tolerance ask is weaker and the kernel work is the honest path.

## 6. Ledger

No card time this ruling. Card-clock figures on the record: R183 106 s, R184a 31.374 s, R192 18.009 s → **155.383 s**, machine idle since 14:47:23Z by the R192 stamps. Gate: **phi4-mini FAIL by 7.41–8.92 ms** against 127.2232 ms; recommendation **HOLD**.

## 7. CORRECTION (mine, 2026-12-22 15:1xZ) — §1's last column and §4's "at most 8 ulp" are WRONG

I re-derived the per-element rounding-step counts from the same four arrays with a corrected metric, and my published "0 of 200,064" is false on the R181 pair. A bfloat16 rounding step is a FIXED relative spacing (2^-8 ≈ 0.00390625) for normal values, so the right test is |delta| / |reference element| compared with multiples of that spacing, element by element. My earlier script divided by a step sized from the MEAN magnitude (15.903) instead of each element's own value, which produced "share > 1ulp: 25.24%" (per-element basis) and "> 8ulp: 0.00%" on the same line — a rounded fraction I read as a zero count, and a mixed-basis table I published without noticing the two bases disagreed.

Corrected, recomputed by me at the arrays themselves (n = 200,064 each):

| pair | mean relative delta | count > 1 step | > 2 | > 4 | > 8 | > 16 | worst element |
|---|---|---|---|---|---|---|---|
| R181 (tiled multiply route, CLOSED) | 0.756 steps | 50,499 | 11,802 | 750 | **5** | 0 | 10.2 steps (score 9.6259, delta 0.3840) |
| R192 (retile attention, the live 24 ms route) | 0.841 steps | 70,563 | 3,636 | 30 | **0** | 0 | 6.6 steps (score 8.6397, delta 0.2235) |

Three consequences, stated where they matter:

1. **The ask in §4 changes shape but not substance.** A tolerance the operator grants must be stated with its tail, not as a clean bound: average under one rounding step, a tail of 5 elements above 8 steps on the closed multiply route, worst 10.2 steps, and byte-identical output words in both cases. The LIVE attention route does sit within 8 steps (worst 6.6).
2. **The doer's own line already disagreed with me.** His terminal printed `bf16_within_8 = 200063/200064` for R181 — one element outside his bound. I had a count that contradicted the more conservative figure and I published mine without re-deriving the definition of his metric at the source. CONTROL BANKED, C1/C2 family: when my figure and the doer's disagree on a bound I am about to put in front of the operator, I re-derive MY metric's definition first; the disagreement is the datum, not an annoyance.
3. **The verdict in §2 is untouched.** Both perturbations remain summation-order differences at the same storage width with identical words, the two remain uncorrelated with each other, K=8192 stays primary, and R195 stands as ordered. No threshold, no anchor, and no gate definition moved.
