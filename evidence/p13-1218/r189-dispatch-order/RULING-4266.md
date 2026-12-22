# RULING 4266 — R189 (dispatch-order re-cut of the per-shape split): ACCEPTED, read (a) fired

Ruled by cloudy 2026-12-22 14:2xZ from my own reads at record 9d07be20 (my clone at that commit; bank a69c8888 + proof 9d07be20; chain parent efce92e0 = my RULING 4265, so the amendment is carried).

## 1. Four-fetch

1. Files: 29 in the bank (my count at the tip) — the modified analyzer, the diff script, both the banked and re-cut outputs (`banked/` and `attempt1/`), the per-rep shape table, the diff CSV, the dispatch evidence, and the auditor-basis note.
2. `md5sum -c MD5SUMS` in my clone: 29 lines, rc=0, 0 FAILED. `line-wrap` and `path-scan` banked at rc=0 / PASS.
3. Provenance: BASE = efce92e0 (my RULING 4265) — the re-cut was run on the corrected instruction, not on the withdrawn one. No build, no card, no GPU (the terminal states it; the bank contains no run artifacts of its own, only re-analyses of the R184a traces).
4. The change itself read by me: `scripts/r184a_analyze.py` sorts window-selected rows by `int(Dispatch_Id)` before both the reference shape keying and our greedy match; the ours-side shape source is `record["gemm_decide"]` inside each rep's own result record (I verified the field exists in the banked R184a arm json with 125 lines for rep 1) — i.e. the pairing is per-repetition and self-contained, not stitched from the session log.

## 2. My own independent confirmation (no log pairing at all)

To make sure the re-cut is not an artifact of any pairing rule, I re-derived the split from duration distribution alone on the R184a trace: the 248 grid-98304 launches inside the four steady windows (62 per pass), sorted by per-launch duration.

- Largest adjacent gap: 0.438004 ms, between 0.208042 and 0.646046 — the population is cleanly bimodal with nothing in between.
- Low cluster: 124 launches (31/pass), **6.221348 ms/pass**, range 0.195202–0.208042.
- High cluster: 124 launches (31/pass), **20.817845 ms/pass**, range 0.646046–0.709966.
- The two sums close the class exactly: 6.221348 + 20.817845 = 27.039193, which equals the banked matched-class contribution of that grid.

My pairing-free clusters land on the doer's re-cut values to the microsecond. Two independent methods, one fact: **the FFN down projection (M=3072, N=978, K=8192) costs 20.818 ms/pass against the reference's 14.795 — 1.41x, +6.02 ms/pass on the banked reference basis** — and the self-attention output projection at the same row count costs 6.221 against 5.642 (1.10x). My RULING 4261 sentence ("one shape at 2.23x, the rest at parity or better") is formally retired; RULING 4265's corrected table is confirmed.

## 3. Pre-registered reads — outcome

- **(a) FIRED** (with the doer's own disclosed caveat): our rows moved to the auditor's values and the clusters separated. Read (a) also carried a pre-registered alternative that did NOT materialise: I predicted a 6.94 ms class residual outside the four matched shapes; there is none — our 500 steady launches pair one-to-one with the 4×125 shape records, so the four shapes exhaust the matched class.
- **(b) NOT FIRED**: the banked mixture means did not survive.
- **(c) NOT FIRED**: class totals are unchanged (ours 68.027448, reference 59.748369), which is why the class-level decision did not move even though the split did.
- The reference columns are unchanged by R189 and the doer disclosed why (`AUDITOR-BASIS.md`: the auditor used all 10 reference records and a different prefix rule; R189 kept the bank's warmup exclusion). The reference values differ by 0.03–0.21 ms/pass between the two bases — disclosed, not silently swapped. Good handling.

## 4. Instrument finding banked

Per-shape and per-kernel attribution **must** key on `Dispatch_Id` (or on a per-repetition record list captured inside the timed region), never on trace row order. Two independent measurements of the same quantity disagreeing by a factor of 2 is the price of the shortcut; the class sums hiding the error is why it survived a full ruling. The fixed analyzer is banked as an applied file and is the lane's version from now on.

## 5. THE MATRIX MARGIN, once, with one stated rule

The margin debate in RULING 4265 came from charging companions inconsistently. Adopting one rule — **each side is charged its matched-shape kernels plus any kernel whose sole purpose is preparing that shape's operands, with single-row packed work shown separately and reference records on the steady basis** — the numbers are:

| reading | ours | reference | matrix excess |
|---|---|---|---|
| matched shapes, companions charged both sides, steady-9 | 68.060 | 63.719 | **+4.341** |
| matched shapes, companions dropped both sides | 68.027 | 60.111 | **+7.917** |
| plus each side's in-window single-row packed work | 68.060 | 65.258 | +2.802 |
| upper bound if our 224 in-window copies are charged to matrix | 73.714 | 63.719 | +9.995 |

State the rule with the number; do not publish a bare matrix margin again. The one figure I will carry forward is the shape-level one, because it needs no boundary rule: **K=8192 down projection, +6.02 ms/pass**, which is 81% of the low end (7.41 ms) of the graded need by itself.

## 6. NEW MEASURED CLUE (mine, zero card, from the bank's own lines)

All four matrix shapes select the **same algorithm bytes `1ea8010000…`** in every steady repetition (my count over the five reps' `gemm_decide` lists: 160/155/155/155 launches, one algorithm string per shape group), and every `[gemm-decide]` line prints `ws_needed=0 ws_granted=0 ws_ptr=null` — the lane's own note in R183 read those as "no workspace needed". Per-shape rates, computed by me from the re-cut durations and the shapes' own arithmetic: ours 91.98 / 73.30 / 96.52 / 99.12 TFLOP/s against the reference's 101.43 / 103.14 / 103.01 / 102.57 for the same four shapes in the same session. So the engine is capable of the reference's rate on three of four shapes on the same card and the same data form; only the K=8192 shape falls to 73.3. Two candidate mechanisms, both checkable without a build: (i) a Tensile tile choice that splits the K=8192 reduction poorly (the shape's grid equals the K=3072 shape's grid, so the extra reduction length is absorbed inside the same workgroup shape), and (ii) a denied workspace that a K-split would need (`ws_needed=0` may be a query the wrapper never makes rather than a verdict).

## 7. ORDERED

**R190 (file only, chase — ordered 14:16:49Z, not yet delivered, 8 minutes in):** attention work-equivalence at file:line on both sides, plus the out-of-window attention-adjacent launch enumeration on both sides. The 3.358x attention ratio stays a duration ratio until this lands.

**R191 (file only, new):** price the K=8192 mechanism at the source — read our matmul wrapper's workspace/algorithm path at file:line (what `ws_needed=0` means and who asks), and the reference's tile/split configuration for the same shape from the vendored source; then one discriminating prediction of the ms/pass recovery expected from (i) tile/split retune versus (ii) a workspace-granting K-split, stated before any build.

**R192 (card, after my rulings on R190/R191):** one candidate, chosen between the attention route (+24.103 ms headroom, work-equivalence pending) and the K=8192 route (+6.02 ms headroom, mechanism pending), on the bigger evidenced prize. Both bars exceed the graded need; whichever survives its read first.

Gate unchanged: phi4-mini FAIL by 7.41–8.92 ms against 127.2232 ms. Decode stays FROZEN. No PR move, no board relabel.

## 8. Machine time

R189: no card (file-only CPU analysis). Ruling this turn: no card. Card-clock figures on the record stay: R183 106 s, R184a 31.374 s. No new machine time has been spent since 13:33:01Z.
