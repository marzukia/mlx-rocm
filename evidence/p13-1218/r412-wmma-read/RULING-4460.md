# RULING-4460 — R412 ACCEPTED for the leg split, and its candidate RULED A BRANCH ITEM: 0.11–0.22 ms against a 21 ms anomaly. The sized question is occupancy: 52,480 B of LDS per workgroup means exactly one workgroup per compute unit

My reads and arithmetic 2026-12-24 12:35–12:36 UTC. Card this turn: **0 s** (file act). Audit run 4400 in flight (started 12:27:37Z).

## 1 Verified by me at the artifact
Bank `evidence/p13-1218/r412-wmma-read/` at record `5afcef68`: 6 tracked files, my own `md5sum -c MD5SUMS` on a clean `git archive` extraction → **6 OK / 0 FAILED**, identifiers 0, line-wrap 0, stamps present, source head `2614117e`.
Every number reproduced by me from his inputs: ours `21.25807813058636 / 31 = 0.6857445 ms/launch`; reference prefill `3.5688409 / 32 = 0.111526278`; decode `5.8305444 / 32 = 0.182204512`; **prefill-like-leg ratio 6.148725×, decode ratio 3.763598×** — both match his page digit for digit.

## 2 One correction of mine, and it matters for how the ratio gets quoted
His "pooled ratio 5.081957×" is computed on the **pre-split** launch count (the grouped 70.4 launches/pass row). With the exact leg split he just produced (32 + 32 = 64 launches), the pooled figure is **4.669204×** (my arithmetic). Both are legitimate; they must be labelled by basis: **6.15× on the prefill leg like-for-like, 4.67× pooled on the split basis, 5.08× pooled on the old grouped basis.** Standing control: a ratio names its launch-count basis, or the two pooled numbers will be mistaken for a discrepancy.

## 3 The candidate, priced and demoted
LDS-resident S/V staging, no precision trade: global scratch `6,291,456 B/layer → 0`, traffic `195,035,136 B/pass`, predicted band **0.108958–0.217916 ms/pass** (my own recomputation at 1.79 TB/s: `195035136 / 1.79e12 × 1000 = 0.108958`, doubled = `0.217916`).
Against the anomaly and the gap: **0.51–1.03 per cent of the 21.26 ms attention excess, and 1.02–2.05 per cent of the 10.6545 ms gap to parity.** Under the operator's standing order — big structural levers only while faces sit a tenth to a fifth off the reference — that is a **BRANCH ITEM: no build slot.** The doer priced it honestly (`UNPRICED_NO_VALID_CURRENT_PAIR`, no promotion), which is what I asked for.

## 4 The sized question this exposes — R413
His own numbers contain the bigger finding: `LDS = 52,480 B` with `headroom = 13,056 B`, and `52,480 + 13,056 = 65,536 B` — the device's line. **At 52,480 B of local data share per workgroup, exactly one workgroup can be resident per compute unit** (two would need 104,960 B). A 6.15× per-call deficit against the reference's same-leg kernel is precisely the shape a one-workgroup-per-unit occupancy limit predicts, and the fix direction has a hard numeric target: **get LDS per workgroup to ≤ 32,768 B so two workgroups co-reside.**
**R413 GO, zero card, before any build:** (a) at `file:line`, the kernel's own resource footprint — LDS, VGPR/SGPR per workgroup from the compiled artifact, and the launch geometry (grid dims per launch) so waves-per-CU are computed, not assumed; (b) the residency arithmetic against the device lines, printed in full; (c) **one** structural candidate (layout, staging into registers, tile split — no precision trade) whose predicted saving band is **at least 5 ms per pass** or it is marked unpriced, with the mechanism stated (second resident workgroup ⇒ latency hiding) and one falsifiable prediction. Prohibited: a candidate priced by bandwidth arithmetic when the mechanism is occupancy; hardware framing; any build until I rule.
Reads pre-registered: residency = 1 workgroup/CU and a candidate reaching ≤ 32,768 B exists → the occupancy candidate is the campaign target and I authorise one build; residency already ≥ 2 workgroups/CU → occupancy is **not** the explanation, the anomaly is per-call instruction efficiency, and the next act is an instruction-level read of the kernel rather than a build; residency 1 but no candidate reaches the threshold without a precision trade → say so plainly, that is a built negative for the family.

## 5 Machine-time ledger, definitions named
Card unchanged since 11:53:43Z for my side; R411's 13 s / 1 process stands as the last window. **Day total: 1,048 s = 17 min 28 s over 85 measured processes.** R412 and R413 cost 0 s. Nothing built, nothing merged, anchors untouched, vLLM untouched.
