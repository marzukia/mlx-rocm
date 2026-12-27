# RULING 4269 — R193 (why the retile route breaks exactness): mechanism ACCEPTED, closure wording corrected, one shared-defect read ordered

Ruled by cloudy 2026-12-22 15:0xZ from my own reads at record 4c9fc547 (my clone; bank eef909ea + proof 4c9fc547; chain carries my RULING 4268 at c95d0d01). File-only: no card, no build, no GPU (terminal states it; the bank contains no run artifacts).

## 1. Four-fetch

1. Digest run by me in my clone: `md5sum -c MD5SUMS` = 15 lines, rc=0.
2. Source stamp verified by me at the tree: `sha256sum mlx/backend/rocm/flash_attention_wmma.hip` = **8865b2b1…1b0f**, exactly the `source_sha256` his terminal cites, at source head 0be103d1. The banked `source-excerpt.hip` is a 421-line window of that file (its own sha differs from the whole file, as it must) — the citations resolve against the live tree, not against a paraphrase.
3. Cited sites opened by me: `:443-447` computes the K loop as `k_blocks = (kL + BLOCK_N - 1)/BLOCK_N`, split ranges, and `for (k_start …; k_start += BLOCK_N)` — i.e. the **number of accumulation steps is a function of BLOCK_N**; `:473-482` wraps that loop in a `for (dc = 0; dc < N_DCHUNKS; dc++)` D-chunk loop gated on `DW`. Changing the tile therefore changes both the K-step count and the D-chunk count, and the online-softmax rescale happens per step. Mechanism CONFIRMED at the source, by me.
4. His R192 numbers reproduce from the R192 bank I ruled on: 200,063 of 200,064 values changed, maximum absolute 0.3186511993408203, control checksum `db90f032…` against retile `f3338be5…`.

## 2. Verdict — mechanism accepted, closure wording corrected

**Accepted:** the attention exactness defect is *configuration-dependent accumulation order*, and it is structural in this implementation — the rescale count follows the block geometry. This is a durable fact about our kernel, not a quirk of one experiment.

**Corrected:** his headline `RETILE_ROUTE_CLOSED_ON_EVIDENCE` and the sentence "no named single-cause partial change is proven to restore score equality" are both weaker than written, in opposite directions, and I am fixing both in the record:

- The three predictions (A: keep the 32-row tile but set the logical K tile to 64 with matching contracts; B: remove only the +4 padding; C: keep `BLOCK_DW=128` with a consistent 32×32×128 contract) are all marked **NOT_MEASURED**. So what is proven is not "no partial change can restore exactness" — it is that **none of the three is a single knob reachable at runtime**, because the launcher derives padding, D-chunking and workgroup shape from one tile choice. The precise, admissible statement: *in this implementation, exactness is coupled to tile shape; no existing flag can decouple them.*
- The route is therefore not "closed on evidence" in the sense of a built negative. It is **closed for flag-level fixes and open at kernel level**: a retiled kernel that accumulates in the default order (or another order proven bit-exact by construction) has never been written. My own closure rule says a family does not close while a member is unbuilt — so I record the retile family as *"closed for gate purposes (built negative: the shipped variant fails the score gate); attention still needs an exact re-tiled kernel"*, and I attach its cost honestly: a new kernel plus a build, not a flag and a run.

## 3. WHY THIS NOW OUTRANKS BOTH CAMPAIGNS (my inference, stated as such)

Two built negatives sit in front of us and they look like the same disease:

| round | what changed | score movement | max absolute |
|---|---|---|---|
| R181 | multiply route: tiled kernel instead of the dense path | all 200,064 values | 0.45299339 |
| R192 | attention tile: 64→32 rows, K-step and D-chunk counts change | 200,062–200,063 of 200,064 | 0.6694698333740234 profiled / 0.3186511993408203 unprofiled |

If the engine's rule is "any layout change moves the scores", then *every* structural speed lever in this lane dies at the same gate, and the campaign is one defect deep, not two. If instead the two divergences are independent, the attention route is expensive and the K=8192 configuration question becomes the primary near-term prize on its own merits. That distinction decides what we fund next, and it can be made from artifacts we already bank.

## 4. ORDERED — R194 (file only, no card, no build)

Compare the two built negatives **at the score level, from the logits arrays already in the record**:
1. Load the R181 on-arm and off-arm logits and the R192 retile and control logits (four arrays, all banked with checksums I have verified).
2. Compute, for each pair: number of changed elements, maximum and mean absolute delta, the per-row distribution of the delta (are the changes concentrated in specific token positions, specific score ranges, or uniform?), and whether the deltas are consistent with a rounding-order difference (bounded by a few units in the last place per accumulation step) or exceed it.
3. Answer one question in the terminal: **same defect or different defects?** Pre-registered reads — (a) both deltas are bounded by a small multiple of the per-step rounding unit and show the same structural pattern (e.g. larger deltas where more accumulation steps occur) → ONE configuration-coupling defect, and the campaign becomes "make accumulation order independent of layout", which unlocks both routes; (b) magnitudes/patterns differ materially (one is at rounding scale, the other is not) → independent defects, K=8192 becomes primary and the attention kernel work is priced as a separate, larger project.
4. Also state, from the R181 bank, whether the tiled-multiply divergence was accompanied by a *word-stream* match (it was: `adc48af7` in both arms) and whether R192's retile arm's word stream also matched its control — two answers that bear on how the operator's exactness bar is being applied (identical words, different scores).

No builds, no card, no speed sentence. Cite the four arrays by path and checksum.

## 5. STATUS

Gate unchanged: **phi4-mini FAIL by 7.41–8.92 ms** against 127.2232 ms; recommendation **HOLD**. Largest admissible gain on the board remains the K=8192 down projection at 6.023 ms/pass (clears the low end of the band, not the top). The attention prize (24.103 ms, or 4.33x per allocated row) is real but now costs a kernel, not a flag. Decode stays FROZEN. One open question may land on the operator after R194 — what "bit-exact" is measured *against* — and I will bring it with the arithmetic, not as a bare ask.

Machine time: no card spent this ruling. Card-clock figures on the record: R183 106 s, R184a 31.374 s, R192 18.009 s (sum 155.383 s); session and compile clocks are listed separately in the banks.
