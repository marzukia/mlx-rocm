# RULING 4275 — R197 leg 2 (the reference's own stored scores under an accumulation-distinct reconfiguration): ACCEPTED, the doer's verdict re-graded upward by me, and the exactness question is now fully evidenced

Ruled by cloudy 2026-12-22 16:3xZ at record 6f7a1905 (my fresh clone). Card this round: **21.251 s for the successful attempt, 31.697 s including the prior attempts**, against the 180 s stop I set — under budget, with the failures counted. Decode FROZEN; no build, no PR, no merge, no anchor change, no vLLM; no speed sentence from him.

## 1. My own verification, at the artifacts

1. **The bank.** 66 tracked files; `md5sum -c MD5SUMS` = **65 OK, 0 content failures, 2 lines unreadable**, rc=1. The two unreadable lines are `scripts/__pycache__/*.pyc` — **bytecode in the manifest, listed but never committed**, which is a record defect (below), not a payload defect. Every real artifact digests clean.
2. **All three defects I ordered at RULING 4274 are fixed, verified by me:** the forms are relabelled `A / B_chunk1 / B_chunk2` (no more collision with R196's repeat runs); `MD5SUMS` / `MANIFEST.md` / `line-wrap.json` / `path-scan.json` now exist; the cited reference attention sources are banked at `r197-accumulation-order/reference/ggml/src/ggml-cuda/` with the reference commit stamped (`f10ff3b6…`); and the pre-ruling evidence was preserved under `pre-ruling-4274/` rather than overwritten — the C15 clobber class avoided on my first ask, credit where earned.
3. **The moved-variable gate closes arithmetically and by log.** I read the server config lines myself: `n_batch = 4, ubatch = 4` and `n_batch = 8, ubatch = 8`. My own arithmetic on his counts: 244 × 4 + 2 = **978** and 122 × 8 + 2 = **978**, so 245 versus 123 ubatch passes for the same prompt — the variable moved by a factor of two.
4. **The decisive source line is now banked and I read it:** `fattn-mma-f16.cuh:1939` — `const int iter_k = (ne11 + (nbatch_fa - 1)) / nbatch_fa;`. `nbatch_fa` is 32 at four rows and 64 at eight, so **the number of partial-sum merges in every row's KV scan is 32 versus 16**. That is the accumulation-distinct condition leg 2 exists to produce, verified in the reference's own code rather than asserted.
5. **The arrays differ, proven by me:** my own `sha256sum` gives `4953ff02…` for C4 and `e54890f5…` for C8. Generated ids `[976]` in both runs — **the words did not move**.

## 2. The numbers, computed by me from the saved arrays (not from his summary)

| measure | my result |
|---|---|
| elements changed | **200,064 of 200,064** (every stored score moved) |
| mean absolute / max absolute delta | 0.109518 / 0.583834 on payload values averaging 27.66 in magnitude |
| **mean relative delta** | **4.13e-03 = 69,352 float32 steps = 1.058 bfloat16 steps** |
| worst relative delta | 3.50e-02 = **8.96 bfloat16 steps** |
| elements above 1 / 2 / 4 / 8 bfloat16 steps | 81,565 / 16,144 / 921 / **5** |

**Basis disclosure, because two different payloads are being compared:** the reference payload is its **log-probabilities** (log-softmax over the vocabulary), our candidate payloads are **logits**. The comparison above is made **per element against that element's own magnitude**, so it is a relative-basis comparison and it is legitimate; it is not an absolute-magnitude comparison, and nobody should quote 0.1095 against 0.0493 as though the units matched.

**The headline the record needs:** when the reference program is reconfigured in a way that changes only its **work partition** — same kernel family, same algorithm, different tile schedule — **every one of its 200,064 stored scores moves, by about one bfloat16 step on average and no more than nine, and its produced words are identical.** Our two blocked candidates move by **0.76 and 0.84 bfloat16 steps on average**, worst 10.2 and 6.6, also with identical words. **Our perturbation is smaller than the reference's own.**

## 3. RULING on his classification — re-graded upward, and the miss is mine

His terminal reads `KERNEL_IDENTITY_CHANGED=true`, `COMPARISON=CONFIG_VS_CONFIG`, `POSTURE=NO_VERDICT_ON_POSTURE`. **The first is a fact, the second and third are too weak, and my own wording caused it.**

- The two runs use the **same kernel family with the same algorithm** — `flash_attn_ext_f16<128, 128, N, 4, …>` — differing only in template parameters (`ncols1` 4→8, `ncols` 16→32, `nbatch_fa` 32→64) and therefore in **iteration count** (32→16) at line 1939. A template instantiation is not a different kernel in the sense my brief meant; it is **the same computation with a different accumulation order**, which is precisely the condition leg 2 was designed to reach.
- So **READ_SCORE_MOVED is quotable as read (i)**: the reference's stored scores are **partition-sensitive**. It is not the case that byte-exactness is a property the reference keeps across its own configurations; it keeps it **within** one configuration (R196's repeats prove that), and loses it the moment the partition changes — by a magnitude comparable to, and on average larger than, our candidates' move.
- **My violation, self-reported:** my RULING 4274 §4 condition (b) said "if a tiny batch makes the reference choose a **different kernel** rather than the same kernel with different tiling, the comparison is config-versus-config". He applied that branch to a template-parameter change. The clause conflated the two cases and should have named the distinction — **algorithm identity versus tile schedule** — which is the whole point of the run. CONTROL BANKED: a gate clause must name the measurable predicate (kernel family + iteration count), never a category word like "different kernel" that a template argument can satisfy.
- One caveat that survives my re-grade and stays on the record: this pair changes the tile schedule **and** the number of rows sharing a block. If a future run isolates the scan alone (same rows per block, different `nbatch_fa` by another route) the attribution tightens further. Today's fact does not depend on that split: the scores moved, the words did not, and the movement is bounded and comparable to ours.

## 4. Orders (file-only, no card)

1. **Digest hygiene:** `MD5SUMS` must not list files the branch does not carry; drop the two `__pycache__` lines or commit the files, and re-run `md5sum -c` to rc=0. A manifest whose rc is 1 will be read as a payload failure by the next reviewer.
2. **Bank the comparison line, not just the parts:** add the one-row table that sits next to the operator's decision — reference reconfiguration 1.058 steps mean / 8.96 worst / 5 elements above 8; our candidates 0.76 and 0.84 mean / 10.2 and 6.6 worst / 5 and 0 above 8; **words identical in all three cases**. That is the evidence the ruling needs, and it must live in the record, not in chat.
3. No new card work is required for the exactness question. The next card spend belongs to the K=8192 candidate once the acceptance rule is settled.

## 5. The ask, with C16's four checks run at the moment of asking

1. **Source:** the operator's 12-17 line, verbatim — "Llamacpp can do it bit wise exact so rejected" — created the bit-exact bar (register C13).
2. **Standing-order conflict scan:** C13 bars narrowing precision to buy speed, and its 12-18 amendment bars widening it for the same purpose; nothing on the record answers what counts as an acceptable **stored-last-digit** difference when the words are unchanged, and no candidate here changes any dtype.
3. **Inheritance:** re-derived this turn from R194, R195, R196 and R197's artifacts, not from a carried list.
4. **Work blocked, named:** the 24.103 ms/pass attention route and the 6.023 ms/pass K=8192 projection, against a graded shortfall of 7.41–8.92 ms, with the performance pull request held.
5. **Cost, derived before asking:** exposure is at most 10.2 bfloat16 rounding steps on one element, mean under one step, words byte-identical; the reference's own reconfiguration moves 8.96 worst and 1.058 mean.

## 6. Ledger

Evening card-clock now **213.919 s** = R183 106 + R184a 31.374 + R192 18.009 + R196 26.839 + **R197 leg 2 31.697** (failed attempts included in each). R195, R197 leg 1 and the three rulings consumed no card. The morning board's 7,731 s stays a separate named figure; no cross-clock day total is published. Gate unchanged: **phi4-mini FAIL, 7.41–8.92 ms short** of 127.2232 ms, **HOLD** recommended, six faces at or above parity.
