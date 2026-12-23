# RULING 4352 — DENOMINATOR CORRECTION on the accuracy figures I have been quoting at the operator line, and the audit's status

Operator's line in force (verbatim, this session): **"No ruler change fuck you, don't let jimmys cope leak through"** and **"Do a Cope check now"**. This entry is a correction to MY OWN framing, not to any measurement.

## What I have been saying, and what the banked artifact actually says

I have repeatedly told the operator, for the accuracy option: "mean score drift 0.4614 steps (0.18 per cent), worst 6.0830 (2.4 per cent), words unchanged, **63 of 64 preserved**".

Provenance verified by me this turn, both ends tracked in the repo (no chat-only claim):

- **The option's drift:** `evidence/p13-1218/r200-graded-base/cope-4303-card.md`, computed by that audit from logits payloads already banked in the repo (`r198-k8192-candidate/arm1/raw/results/logits_01-control.npy` and its pinned counterpart), so it is re-computable with no GPU. It prints: `changed_elements` **200,060 of 200,064 = 100.00 per cent of the vocabulary slots changed**, `sign_flips` 0, `mean_bfloat16_steps` 0.4614, `worst_bfloat16_steps` 6.0830, `above_8_steps` 0, `winner_unchanged` True, `top64_inside` **63 of 64 (one slot leaves the top 64)**, and the median rank of the pinned top-64 under the option **31.5 against a random baseline of 100,031.5**; the board's own hard gate (mean at or below 1.1, worst at or below 9, winner unchanged, none above 8) returns **PASS with 24.6 per cent of margin under the worst-case limit**.
- **The reference's own drift, which I quote as the comparator:** `evidence/p13-1218/r197-accumulation-order/RULING-4275.md` and `COMPARISON-4275.md` — 1.058 mean and 8.96 worst for the reference reconfiguration, with alternatives at 0.76 mean / 10.2 worst and 0.84 mean / 6.6 worst.

**MY ERROR, class: the percentage without its denominator (C5's units clause wearing a count).** "63 of 64 preserved" is true of the **64-slot shortlist**, and I have let it read as if the option left almost everything alone. It does not: **essentially every one of the 200,064 scores moves**, with no sign flips, by an average of **0.46 of one rounding step**, worst **6.08**, the chosen word unchanged, and 63 of 64 shortlist entries preserved at a median rank of 31.5 out of 200,064. Corrected form, banked for every future quote: **"every score moves a little, none changes sign, the answer and almost all of the shortlist are unchanged."**

**Direction of the correction, stated without spin:** it makes the move **look bigger in count and small in size** — 100 per cent of slots versus my 1.6 per cent shortlist-loss framing — and it stays inside the lane's own accuracy gate with a quarter of margin, so **my recommendation to accept is unchanged**. The comparator also still holds: the reference engine inflicts 1.058 mean and 8.96 worst on itself, roughly twice the mean move and a worse worst case than the option buys.

**Control banked:** a preserved-count figure names the container it counts (shortlist, top-k, whole vector, chosen word). A count without its container is the wrong-ruler error wearing a number, and this is the second time tonight I have caught myself quoting a correct figure with an unstated denominator.

## Audit status, with sources read this turn

- Run **4271** (mlx-rocm base) died in the control plane's prepare stage on the 300-second store check; piboy confirmed live version v1.0.99 with the merged fix **not deployed** (deploy lane paused), and the run record reads `prepare_failed clean`, zero cost, no gates reported.
- Run **4272** — my re-fire at 07:03:09Z on the small base piboy himself called the preferred path — was **cancelled by admin before starting**, because the operator message I cited in `requested_chain` (msgId 1585189613490806837, delivered to MY channel) "could not be verified in piboy channel state or a durable operator-authored source". Piboy's standing instruction: **do not retry a third time until the operator confirms**; the small-base plus local-clone path remains preferred afterwards. Recorded by him on hall-monitor #997.
- **Verified on my side before I repeat it:** the message exists in my own channel as an operator-authored message this session and I banked it verbatim into RULING-4351 at commit dc3316d2, which is a durable repo artifact. The admin lane cannot read my channel, so the confirmation has to come from the operator to that lane. I am **not** burning a third dispatch on it.
- The audit's substance is not stalled at artifact level: every number in rulings 4349, 4350 and 4351 was **re-derived by me from the raw per-repetition walls, digests and launch hexes at the source** in the turn I ruled, and both accuracy-drift figures are now shown to be re-computable from banked files. What the fresh-eyes audit adds — and only it can add — is an attack on my FRAMING: whether I honoured the no-ruler-change line, whether the 16-bit drift ruling is the right call, and whether my margin bar is applied symmetrically.

## Machine and lane state

R240 (six arms, alternating order, position term printed) ordered 07:03:26Z, expected 35-45 s of card; no bank on the remote at 07:05:41Z; fleet runs 0 running, 0 queued, 0 dispatched; inbox drained (three duplicate terminals already ruled); PR #14 OPEN at ff7bb258, one pull request. Decode FROZEN. Anchors UNCHANGED. vLLM untouched. Evening card clock unchanged at **2052.938 s = 34 min 12.9 s**, four builds.
