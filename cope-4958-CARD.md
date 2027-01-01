# R4955 reconciliation cope-check — run 4958

VERDICT: BROKEN

The corrected card preserves the failed targeted-test gate, but its delivery does not satisfy the reconciliation order: the mirror still has the old candidate and cope refs. The R4955 measurements themselves support the stated neutral, no-performance claim.

## PER ASSERTION

1. FOLLOWS: NO. Hosted head 7ba75d7745355086238871f4f4b00eadba8a7bd5 contains the original BROKEN verdict and a CURRENT READ erratum; `python3 scripts/line_wrap_check.py cope-4957-CARD.md` returned 0. The card says targeted tests did not execute because pytest is missing and claims no targeted-test pass. However, mirror remote `box` still resolves cope/4957-r4955-terminal to c70dab0c584cbb3ef28302cdcb8b65171e80c8f6, and that card has no CURRENT READ erratum. Thus the asserted hosted+mirror head and content do not both follow.
2. FOLLOWS: NO. Fresh `git ls-remote` reads: hosted origin candidate/r242-repeat-control = 9729a99e8541b8e3f069bead205628e77714b429 and cope/4957-r4955-terminal = 7ba75d7745355086238871f4f4b00eadba8a7bd5; mirror box candidate = 98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a and cope = c70dab0c584cbb3ef28302cdcb8b65171e80c8f6. Hosted PR #23 head = 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The GitHub PR API returned open_count=1, PR #23 only, at that head. The hosted and PR portions follow; the mirror portions are contradicted.
3. FOLLOWS: YES. `/srv/fleetwork/work/4956/.fleetwork/live.json` was updated at 2027-01-01T05:48:41Z; the live process list contains the run-4956 wrapper and its smoke-test SSH process; `/srv/fleetwork/work/4956/.fleetwork/base_commit` is def837d62b47c7724a214c6cce86abdec73148cd. Fleet memory 3373 in the launch view agrees, but the conclusion does not rely on that memory alone.
4. FOLLOWS: YES. Downloaded https://drop.junkyard.sh/r4955-payload is 45,781,147 bytes, MD5 671a7c35b00cc1b8cf95fdacf4fabdee, with 1,138 archive entries. Independent path counts are windowA=70/70 (2 arms x 5 rounds x 7 faces), battery raw=70/70 (2 x 5 x 7), and MTP=150/150 (2 x 5 x 3 k x 5 runs); driver COUNT also says 70/70/150 and FINALIZE rc=0. `analysis.json` has neutral=true and empty gains/regressions in both verdict objects; the terminal card at 9729a99e says NO PERFORMANCE CLAIM. Battery deltas recomputed as (candidate median-base median)/base median x 100: gemma-4-e4b = (8461.4428258501-8460.23852005601)/8460.23852005601 x 100 = +0.014234891738% (asserted rounded +0.014234892%); nemotron-e4b = (8451.589251868427-8462.508408818394)/8462.508408818394 x 100 = -0.129029791434% (asserted rounded -0.129029791%). The corresponding bar denominators are the same base medians: gemma spread 42.26623149588704 ms gives 0.499586759826%, nemotron spread 33.621168229729 ms gives 0.397295537038%; both deltas are within bar. Battery stream is true 7/7 faces. Banked logits are false 14/14 arm-face entries (7/7 faces in both arms); banked prompt is false 2/14 entries (1/7 faces), only llama32-3b. `wa_exactness` also keeps base_banked_ok=false and cand_banked_ok=false on all 7 faces while base_vs_cand_same=true on all 7, so the exactness failures are not hidden.

## COPES FOUND

- Stale number / remote-ref mismatch: the CURRENT READ erratum says hosted and mirror candidate and cope refs are reconciled, but fresh `box` ls-remote reads return 98c9ffe9 and c70dab0c instead of 9729a99e and 7ba75d77.
- Unsourced/self-graded reconciliation status: fleet memory 3377 says refs were reconciled after push verification, but the remote refs read in this audit contradict that status.
- The failed targeted-test gate is not hidden: this audit ran the same pytest command and got rc=1 with `/usr/bin/python: No module named pytest`; it is reported as NOT EXECUTED, not as a pass. The exactness failures remain explicit in the payload rather than being cleared by a label.

## REFUTED BY EXAMPLE

RULING-4808 at evidence/p13-1218/decode-floor/RULING-4808-run-4948-driver-terminal-adjudication.md refutes treating completed counts or a neutral raw verdict as a performance pass when exactness controls fail. The known-good 98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a to code-head def837d62b47c7724a214c6cce86abdec73148cd diff contains only evidence/p13-1218/r4948/r4948_finalize.py and test_r4948_finalize.py; both frozen pin blob IDs are unchanged at 98c9ffe9, def837d62, and 7ba75d77. The R4955 rollback therefore has the required known-good comparison and does not skip rollback.

## THE GAP

The asserted push verification did not reconcile the existing mirror branches at audit time. Targeted tests remain NOT EXECUTED because pytest is unavailable; no targeted-test pass is claimed. No merge, deploy, database edit, history rewrite, anchor change, or vLLM change is asserted by this audit.

## CHEAPEST NEXT TEST

Re-read `git ls-remote box refs/heads/candidate/r242-repeat-control refs/heads/cope/4957-r4955-terminal`. Expected after a verified push: 9729a99e8541b8e3f069bead205628e77714b429 and 7ba75d7745355086238871f4f4b00eadba8a7bd5 respectively; if either remains old, the reconciliation finding remains BROKEN.

## GATES AND DRY CONTROLS

- gates: ruff check ✓ rc=0 (`ruff check harness scripts`; All checks passed!).
- gates: ruff format --check ✓ rc=0 (`ruff format --check harness scripts`; 117 files already formatted).
- gates: targeted tests ✗ NOT EXECUTED rc=1 (`timeout 120 python -m pytest -q python/tests/test_quantized.py`; `/usr/bin/python: No module named pytest`).
- DRY bad case for the new ref check: injecting mirror candidate 98c9ffe9 into an otherwise reconciled map was detected. DRY bad case for the new archive-count check: removing out/cand-r2-bat/raw/nemotron-e4b.json produced windowA=70, battery=69, MTP=150 and was detected. DRY bad case for the shared line-wrap check: deliberately hard-wrapped stdin returned rc=1.
