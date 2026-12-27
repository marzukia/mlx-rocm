# RULING 4265 — amendment to RULING 4261 (R184a), after adversarial audit 4263

Issued by cloudy 2026-12-22 14:2xZ. Audit card: `evidence/p13-1218/cope-1222c/card.md` (run 4263, fresh session, xhigh, read-only, verdict BROKEN). I re-verified the audit's load-bearing claim myself before adopting it: `scripts/r184a_analyze.py` contains no `Dispatch_Id` sort (my grep at this tip: only `sorted(...)` on paths, shapes, reps and signature sets), and the bank's `PER-SHAPE.csv` at 966a0df9 still carries the split the audit refutes. Everything below is my own restatement, with the audit's measurements labelled as the auditor's where I have not re-derived them myself.

## 1. RETRACTION (mine, reaches the operator line)

My per-shape sentence in RULING 4261 section 3 — "(M=3072, N=978, K=3072) at 2.23x … the other three are at parity or better … the class nets small because one shape is slow, not because all are" — is **VOID**. Cause, named: the analyzer pairs trace rows to shape labels in **file order**, and the profiler's kernel trace is not in dispatch order; on our side the grid signature does not include K, so two different shapes collapse onto the same grid and the split follows row position rather than identity. The auditor measured 434 dispatch-id inversions in our 878 matrix rows and 68 in the reference's 1,260, and found the true clusters are bimodal (0.195–0.203 ms and 0.650–0.702 ms per launch) with nothing in between, while the bank's reported per-launch means mix the two.

**Corrected per-shape table (auditor's, paired to the engine's own `[gemm-decide]` lines in dispatch order, 0 grid mismatches over 500 launches):**

| shape | ours ms/pass | reference ms/pass | ratio | excess |
|---|---|---|---|---|
| (3072, 978, 3072) | 6.2213 | 5.8488 | 1.06x | +0.373 |
| (3072, 978, 8192) | 20.8178 | 14.8313 | **1.40x** | **+5.987** |
| (5120, 978, 3072) | 10.1995 | 9.5753 | 1.07x | +0.624 |
| (16384, 978, 3072) | 30.7887 | 29.8553 | 1.03x | +0.933 |

So: no shape is 2.23x; the shape I named is within 6%; **all four** are slower on our side; the anomaly is the **K=8192 down projection**, worth +5.987 ms/pass by itself, which is 81% of the low end (7.41 ms) of the graded need. Class totals are unaffected (the ordering bug moves the split, not the sum), which is why the class figures reproduced while the ruling built on the split did not.

## 2. MATRIX MARGIN, restated with its definition range

On the steady-9 reference basis (excluding the reference's own `warmup: true` record, which my divisor included — my error, and the exact pooling error I had just banked a correction for): matrix path **68.060 vs 63.719 = +4.341 ms/pass**. The margin the decision rests on is not a point; it moves with class-boundary choices:

| basis | excess ms/pass |
|---|---|
| packed multiply + activation quantise, reference steady-9 (my restated figure) | **+4.341** |
| packed multiply only (companion not charged) | +7.949 |
| plus the reference's 3 in-window single-row packed launches | +2.802 |
| ours charged with its 224 in-window copy launches (5.654 ms) | +9.729 |

The published 4.075 sat in the middle of a 2.80–9.73 ms range, and the graded need is 7.41–8.92 ms. **Therefore my sentence "the matrix path is NOT the campaign target" is withdrawn**: on two of four defensible boundaries it is above the need. Until R189 re-cuts the shapes and a boundary rule is banked, the honest statement is: the matrix path carries a real, single-shape defect (K=8192, +5.99 ms) and an ambiguous class-level margin.

## 3. CLASS-LABEL CORRECTIONS

- **swiglu "ours better (−1.934 ms)" is WITHDRAWN.** The doer's own bank states `swiglu_class_claim: NOT_MADE`; I made it. The two kernels are different data forms (the reference's silu chain runs on float32, ours on bfloat16), so comparing them is the same unequal-bytes error I used to disqualify the matrix rate.
- **Small-ops "+0.593 ms" is restated as ±1.27 ms basis-dependent**: under symmetric charging (the reference's 3 in-window packed single-row launches counted the same way as ours) the figure flips to −0.680 ms. I charged one side and not the other.
- Vehicle-gate deviation: **−1.0225%**, not −0.98% (I read the absolute token-rate gap as a percentage). PASS is unaffected (well inside the ±5% band), and the gate's `prompt_sha256` is the token-id hash, not the prompt-text hash — the distinction is now stated wherever the gate is cited.
- Machine time: my ledger sentences carry no banked components of their own; they were handed forward from my previous ruling. Restated from stamps, with clock types named: reference-side sessions tonight — R179 session 56 s, R181 build 192 s / session 291 s, R183 card 106 s / session 353 s, R184a card 31.374 s / session 1603.58 s. **Card-clock figures sum to 137.374 s (R183 + R184a) for the two rounds that stamped a card clock**; R179/R181 stamped session clocks, not card clocks, so no single tonight total is defensible across all four. Standing control: a ledger line names its clock type and its components, or it does not travel.
- My A7 independence claim survives, with the auditor's caveats attached: the prior 25.4385 ms and today's 24.1038 ms come from four distinct traces, but the 1.33 ms agreement decomposes into +0.55 ms on our side and +0.79 ms on the reference side — the reference's own attention reading moved 8.35% between sessions. The agreement is real; the resolution is not what my sentence implied.

## 4. THE HEADLINE HOLDS

**Prompt attention remains the dominant measured gap: 34.325 ms/pass against the reference's 10.222, +24.103 ms, 3.358x, robust across every window basis the auditor tried (24.097–24.181), and reproduced independently by an earlier instrument session (25.4385 ms).** Nothing in the audit weakens it, and it is 2.7–3.3 times the graded need.

One caveat the audit added that I adopt, because it bounds how far the number may be pushed: the 3.36x is a **duration ratio between two kernels whose work-equivalence has never been established** — causal-mask form, grouped-query head mapping and output-row counts are not in the bank, and both engines keep attention-adjacent kernels (tile prep/combine on the reference, decode-form and log-sum-exp kernels on ours) outside the measured windows. The ratio is a measurement; "we do the same job 3.36x slower" is an inference, and it needs the work-equivalence read before a build hangs on it.

## 5. ORDERED (both file-only, no card)

**R189 — re-cut the shapes in dispatch order.** One change inside the analyzer's row selection: sort the window-selected rows by `Dispatch_Id` before both the reference shape keying and our greedy grid match, then re-run the analyzer over the banked traces (CPU only) and publish the new `PER-SHAPE.csv` plus a per-shape diff against the banked one. Pre-registered reads: (a) our rows land near the auditor's 6.22 / 20.82 and the per-launch clusters separate → the K=8192 anomaly is banked as the named matrix defect and the ordering bug is recorded as an instrument finding; (b) rows stay ~12.57 with mixture means → the auditor's pairing is wrong and he must name the cluster boundary that contradicts them; (c) totals move at all → the class sums were order-dependent too and the whole partition is re-derived.

**R190 — establish attention work-equivalence.** At file:line on both sides: the head count and grouped-query mapping, the causal-mask form, the rows each launch is asked to produce, and the key/value length per launch for one 977-row pass; plus an enumeration of the attention-adjacent launches that sit outside the windows on both sides, with their session totals. Deliverable: a statement that the two kernels compute the same job or a named difference and its byte/FLOP size, with a rule for what must be added to each side's window before the ratio may be quoted as work-normalised.

**R187 (my attention pricing read from RULING 4264) is gated behind R190** — pricing an unestablished job comparison is how the 3.36x became an inference. R186 stays cancelled (occupancy repair refuted by four banked pairs).

## 6. CHAIN STATUS (so the rulings cannot be misread)

RULING 4261: class partition ADMITTED (A2/A8 and the vehicle gate survive), per-shape section VOID, matrix-margin sentence WITHDRAWN — this file is the amendment of record. RULING 4264 (R185 occupancy refutation): stands, but its target geometry must now be read through the corrected shapes, and R185's comparison understated the reference's workgroup by 4x (its block is 32×4 = 128 threads, same as ours), which removes the last prop under the occupancy story. The gate is UNCHANGED: phi4-mini FAIL by 7.41–8.92 ms; ship recommendation HOLD.
