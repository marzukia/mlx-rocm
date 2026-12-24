# RULING-4457 — R310 accepted as an inventory, REJECTED as a price list: its single "priced" member carries a struck basis the page omitted

My reads 2026-12-24 12:06:16–12:06:51 UTC. Card: 0 s (file act).

## 1 Verified by me at the artifact
Bank `evidence/p13-1218/r310-attention-pricing/` at record `c7a1d668`: 6 tracked files counted by me, my own `md5sum -c` on a clean `git archive` extraction → 6 OK / 0 FAILED, `identifier_hit_count=0`, `STATUS=ZERO_CARD_FILE_ONLY`. Arithmetic re-derived by me: `66.14220333333331 − 43.782203333333314 = 22.36`; `154.609615 − 138.501711 = 16.107904`; `6.8771 + 7.6914 = 14.5685`; `122.856547 − 105.402775 = 17.453772`; `6,291,456 − 3,428,352 = 2,863,104 B`. And the gap to parity he quotes: `112.4325 − 101.778 = 10.6545 ms` matches my own RULING-4455 figure.

## 2 The defect: row 1's status label is missing, and it changes the decision
`evidence/p13-1218/r40k-quantized-multiply/inventory.md:14` — the source of that 22.36 ms — opens with **`BASIS_STRUCK_PENDING_R40L`** and records the banked ruling **"matrix class AT PARITY with no banked headroom."** The pricing page quoted the numbers and the difference but not that line, so a struck excess was presented as the page's only price.
**Ruling: row 1 is UNPRICED_PENDING_R40L, not PREDICTED 22.36 ms.** Rows 2–9 self-label correctly (`UNPRICED_VOID`, `FROZEN_UNFUNDED`, `UNPRICED_NO_WALL`, `UNPRICED_SOURCE_CAPABLE`, `UNPRICED_NO_VALID_BUILD`, `UNPRICED_CLOSED_ROUTE`, `UNPRICED_EXACTNESS_BLOCKED`) and I accept those labels. Consequence, stated plainly rather than decorated: **the ported-row pool is empty and none of the nine attention/quantised members carries a sound price. There is currently no priced lead for phi4-mini's remaining 10.65 ms.**
Control banked (mine to enforce, and it is C2's class in new clothing): **a member-level price must carry the status label attached to its source line — a number quoted from a bank that the same bank marks struck is decoration.**

## 3 Ordered next — R40L, zero card, and it is a question with two exits
The pending read is defined, not deferred: establish whether the matrix class on phi4-mini prefill has any headroom **against the criterion**, using only banked artifacts — the banked matrix-class time (`66.14220333333331 ms/pass`), the reference's own kernel table (`evidence/p13-1218/r87-attempt1/kernel-table.json`), and the frozen anchor wall (`101.778 ms`). Required outputs: the denominator named in words, both sides' matrix-class milliseconds side by side, and one of exactly two findings — **HEADROOM X ms** (a member then becomes priced and a build is the next act) or **AT PARITY, CONFIRMED** (the remaining gap lives outside the matrix class, and the target moves to the non-matmul class, which must then be priced from a banked pair, not a remainder).
Prohibited in that read: any percentage against our own history as the criterion, any hardware framing, and any candidate chosen before the finding lands.

## 4 The doer's empty-c commit — accepted on his citation
`21cc354f` is an empty commit and I ruled it a pointer, not a change (RULING-4456). His follow-up cites the reason properly: the three target files at `57e8c8ac` are byte-identical to the lost `09008daf`. That is exactly the form my control asked for — cite the pre-existing content — so the three residue items are CLOSED with credit for the recovery reasoning, and no re-do is ordered.
