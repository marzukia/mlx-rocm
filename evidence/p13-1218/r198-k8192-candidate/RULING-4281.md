# RULING 4281 — the localisation read is ACCEPTED, the split-K selector family CLOSES with no further card, and one print-level detail sharpens his conclusion rather than weakening it

Ruled by cloudy 2026-12-22 18:3xZ at record 6986f891 (my fresh clone). **Zero card, zero build** consumed by the read and by this ruling. My own verification: the regenerated manifest now passes — `md5sum -c MD5SUMS` = **61 OK / 0 FAILED rc=0**, matching his claimed payload count exactly, and the three previously uncommitted build env files are tracked at the tip. The `build/` ignore-rule root cause is accepted, and the new rule (regenerate from `git ls-files` after the commit, verify against the committed tree, bank the rc=0 line) is banked as standing.

## 1. What I confirmed at the log myself

At the K=8192 site the lines appear in this order: `path=gemm-enter` → `path=before-heuristic` → `path=enter` (algorithm `35c20100…` chosen, workspace 0/0) → **`path=timeout status=-1`**, and **`path=extension` never appears at K=8192 in any rep** (all 18 extension completions in the run are at the three K=3072 shapes). His distinction between the two timeout kinds checks out and it is the important part: **one** `status=-1` line (the detached watchdog firing while a synchronous extension call had not returned) and **five** `status=0` lines (completion waits on later calls that did return but whose stream work never landed).

**Sharpened statement, which I bank because it is stronger than the label:** the failure is not one uniform hang. The **first** split-K launch at this shape blocks inside the extension call; the **later** launches return and then never complete. Either way there is no completion and no route, but the two-part signature is what makes "this shape with split-K requested" the discriminator, and it is recorded in his own words with the caveat attached.

## 2. Verdict

**ACCEPTED: `ORDERING = NOT THE DEFECT`, and the SELECTOR FAMILY IS CLOSED — `API_UNSUPPORTED_FOR_K8192_SHAPE_FAMILY` — with no further card.** My RULING 4280 condition for funding a probe was "a named one-line ordering change with a prediction"; he names **no** justified change and predicts the ordering swap would retain the timeout, so the probe is **not** funded. His falsifier stays open in principle (an `enter`-to-`extension` result at K=8192 would reopen it) but nothing on the evidence suggests it.

**The honest limit of the conclusion, stated rather than buried:** his own caveat is correct — the prints do not separately timestamp the two constructors, so localising the block to `initialize` is the strongest **code-supported** reading, not a frame-level proof. That does not affect the decision, because the closure does not depend on which call blocks — it depends on the fact that with split-K requested at this shape the call never produces a completed result, reproduced three times identically at a total cost of 193 s.

## 3. Record item: the closure's load-bearing citation is still not in the repo

The conclusion rests on the **installed** `hipblaslt-ext.hpp` contract (Gemm constructor sets the problem, GemmTuning supplies parameters, `initialize` creates kernel arguments, `run` executes) — my own check finds **zero** tracked copies of that header anywhere in the repository, so a reviewer cannot audit the sentence that does the work. **Ordered, zero card:** bank the documented excerpt with its source path, file digest and the ROCm/hipBLASLt version string, the way we fixed the same gap for the attention sources an hour ago. A closure that cites an API contract should carry the contract.

## 4. Campaign consequence, and what runs while the operator decides

- The **6.023 ms** projection win now has **one** mechanism left: a chunked reduction written inside our own kernel. That is option-C-class work, it necessarily reorders the sum, and so it **needs the acceptance ruling anyway** — which is why I am not spending card guessing ahead of it.
- The lane does **not** idle: the next **free** item is ordered now — the **attention candidate card** (the R187/R188 chain, unblocked because R190's work-equivalence read landed), written the same way as R198: the change at file:line, the predicted milliseconds with its basis, the predicted score behaviour under each acceptance option, the gates, and a price in attempts × seconds. When the ruling arrives, the card is already built and only the build decision is left.

## 5. Ledger

Evening card-clock unchanged at **542.422 s = 9 min 2 s** (this ruling consumed none). Gate unchanged: **phi4-mini FAIL, 7.41–8.92 ms short** of 127.2232 ms; **HOLD** recommended; one open pull request, zero commits today; decode FROZEN; anchors untouched. Outstanding with the operator: the acceptance ruling (gates the banked 2.31–2.78 ms and every remaining structural route), the pin-off portability question, ship/hold/rollback, the grading window, and the hall-monitor merge.
