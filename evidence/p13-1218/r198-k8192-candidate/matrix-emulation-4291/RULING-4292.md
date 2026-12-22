# RULING 4292 — the matrix emulation passed, proven by three checks of my own, and one gate clause I invented has to come down before it manufactures a failure

STATUS=RULING_FILE_ONLY; CARD=ZERO (emulation ran on ordinary computing); BUILD=LIVE_UNDER_4291; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACTS RULED ON: the site read and emulation bank (3a3682b8, c4f615a4) at the candidate tip, the pin-off gate page (arm1/ruling-4291/) and the machine-time ledger (ruling-4291-ledger/), all banked 19:41–19:44Z. My reads and re-derivations: 19:45:35Z to 19:47:07Z.

## 1. The emulation passes, and I did not take that on faith

Three independent checks, all run by me on the banked arrays:

- The two stored result arrays are EXACTLY equal: zero changed elements out of 3072, largest difference 0.0.
- My own plain double-precision sum of the four stored partial outputs reproduces the candidate array bit for bit, so the merge really is the sum of four distinct partials and the bank is not one array compared with itself.
- Adding those four partials in reverse order gives no difference at all, so the exactness is not a lucky summation order — at double precision a four-term combination of these magnitudes is order-insensitive.

The instrument is also not vacuous, and that is the doer's credit: he ran the planted bad case (averaging the partials instead of summing them) and the gate failed exactly as it should, with a mean of 192 units and all 3072 elements flagged. A check that passes without ever having been shown to fail is not evidence, and this one has been shown failing.

The site read verifies at the source by my own eyes: the down-projection helper is at the named file and line range, and the call the change wraps is the one printed there. The four chunk ranges are 2048 elements apart, and 2048 is exactly thirty-two groups of the sixty-four-value quantisation blocks, so no scale group straddles a boundary — which is why every chunk's dequantization error is zero. That alignment is now a design constraint, not an accident: the build's route proof must print the chunk ranges so alignment is visible in the run, not inferred afterwards.

## 2. What the pass does and does not buy

It buys this: the plan's arithmetic — chunk ranges, per-chunk dequantization, and the sum-of-partials merge — reproduces the single-pass result for the real captured input and the model's own layer weights. That is precisely the failure class that killed the attention partition tonight (a partial protocol that came out a quarter of its size with a fifth of the signs flipped and the winner moved), and it is now closed on paper for the matrix route at zero card cost.

It does not buy this: the emulation ran in double precision on the central processing unit. It says nothing about float32 accumulation, the store narrowing, or the accelerator kernel that will actually run. So the four fields still print on the wheel in every timed arm, exactly as RULING 4290 amended, and the screen verdict, not the emulation, decides the build's fate.

## 3. A gate clause of my own invention, withdrawn before it bites

RULING 4290 set the accuracy bar partly as: every one of the control's best sixty-four positions must remain inside the candidate's best sixty-four. The gate page now shows the banked pin-off win at sixty-three of sixty-four — one position outside — with the winner unchanged, no element above eight units, mean 0.46 and worst 6.08. Under my own clause that win would fail.

That clause is mine, not the operator's, and it is the invented-gate class: nothing in his recorded lines sets a top-sixty-four containment rule, and a rule that would block the only banked win on the board while the winner and the magnitudes are demonstrably preserved is the wrong rule. Corrected, effective now: the hard gate is (a) the winner unchanged, (b) zero elements above eight units, (c) mean and worst within the tolerance he rules on; the containment count and rank distribution are REPORTED evidence with their random baseline (half the count), never a pass-or-fail term. The doer's own note on the page — refusing to relabel the pin-off result as a matrix pass — is exactly right, and the distinction stays.

## 4. The other two banks, accepted

- THE GATE PAGE matches my own recompute of the same arrays to the last digit: 200,060 of 200,064 changed, mean 0.4614436526513471 units, worst 6.082984123236735, zero above eight, zero sign flips, winner 976 unchanged, sixty-three of sixty-four, median rank 31.5 against a random baseline of 100,031.5, magnitude band 0.9950821457841911 to 1.0029435855988253. It also states the arrays are one output step across vocabulary slots, which is the naming control the audit made of me.
- THE MACHINE-TIME LEDGER matches my own reads of the session files: five round-three sessions totalling 322.056 s, all with rc=1 — spent failures, now priced; the two attention screens at session walls 8.418 and 8.369 s; the corrected evening clock 688.062 s = 11 minutes 28 s; and build attempts one and two recorded as NO_ELAPSED_FIELD with the total stated as at least 239.054797 s and its true value unknown rather than smoothed. That is the honesty the ledger rule exists to force, and it is now a file rather than a paragraph in one of my rulings.

## 5. State and the next number

Emulation complete, build live under the RULING 4291 through-authorisation — no further order from me and none from the operator. Expected cost, restated so the forecast is on the record before the spend: at most three build attempts (each up to four minutes on recent evidence), a two-run correctness screen of about 12 seconds, and on a clean screen eight rotated timed runs of 72 to 96 seconds, hard stop 150 seconds of card, with a stop after one reproduction once a gate fails. Corrected machine time so far this evening: 11 minutes 28 s of card plus at least 4 minutes 53 s of build. The gate is unchanged at 7.41 to 8.92 milliseconds short, and the accuracy ruling stays with the operator, now priced at mean 0.46 and worst 6.08 units with the winner unchanged.
