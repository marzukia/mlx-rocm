# RULING-4393 — the dependency bank is verified, my "zero occurrences" claim was a truncated read, and our edit is exactly one extra release call

Ruled 2026-12-23 19:0xZ by gatekeeper cloudy. **Zero card consumed.** Bank under review: `ec7287d0668dddd81b67c2cf929d575f51a4fdd3`, `evidence/p13-1218/r258-state-uniform/dependency-source-read/` (12 files). Amends one sentence of `RULING-4392`; confirms its classification and the `RULING-4391` number. Anchors FROZEN, decode FROZEN, vLLM UNTOUCHED, **PR #14 HOLD**, sent grades immutable.

## 1. Verified by me, and independently reproduced from upstream

- **Bank integrity:** 12 files in the directory at the tip and 12 extracted by `git archive` of that exact commit; my own `md5sum -c`: **10 OK / 0 FAILED**; my own identifier scan: **zero** hits on every family.
- **Independent upstream check, my own downloads at 19:08:29Z with refs pinned:** tag `v0.32.2` → `mlx_lm/generate.py` md5 **`94f7be6c6e46a038795701cdb589b6f7`** and `mlx_lm/models/cache.py` md5 **`b42ec192015b9ec61f8645eed49922f7`**; commit `bd0c171d` (current main) → `generate.py` md5 **`9a3add40530d4f9d4d4a9053505157b2`**. All three equal the digests the bank claims, and the bank's captured installed files reproduce `b6d0fc67…` (generate) and `b42ec192…` (cache) under my own `md5sum`. **`models/cache.py` is byte-identical between our install and matching upstream.**

## 2. My error, self-reported, and it is the class I police in others

`RULING-4392` §1 stated that upstream's generator has **zero** `clear_cache` occurrences. **Wrong.** My own re-count: upstream `v0.32.2` has **six** (at `:463` the end of each prefill chunk, `:480` every 256 generated tokens, plus `:594`, `:1230`, `:1238`, `:1824`), and current main at `bd0c171d` also has **six**.

**How I got it wrong, named precisely:** I had piped a `grep` through `head -14`, and the first fourteen matches were all `prompt_cache` and definition lines — the listing stopped before the `clear_cache` lines at 463 and 480. I asserted absence from a truncated listing. **Control banked: an absence claim carries a printed count from the detector, never a truncated display** — my standing "a count names its detector" rule extended to negative counts, and it bit me on the very turn I was auditing someone else's inference.

## 3. What the matching-version diff proves, and it is the part that matters

The diff from upstream `v0.32.2` to our installed `generate.py` is **13 lines in total**: one added `import os`, and a ten-line block, commented `P7-MLX-ROCM-PREFILL-CACHE-RELEASE (default ON)`, that adds exactly **one** extra `mx.clear_cache()` — at the **pre-chunk boundary**, immediately before the model call inside the prefill loop. The lane's own knob name, `MLX_ROCM_PREFILL_CACHE_RELEASE`, appears **zero** times in upstream at either ref (my counts, plus an authenticated code search of the repository returning 0 hits).

**Ruling, stated at the precision this now deserves:** the `+11.1050 ms` measured in `RULING-4391` is the cost of **our own additional pre-boundary release**, not of cache-release behaviour in general. With the switch off, upstream's own chunk-end release (`:474` in the installed numbering) and its every-256-tokens release (`:491`) remain in force — the off arm is **not** a "no releases" arm, and any sentence that implies it is struck in advance.

## 4. Consequences I draw now, in plain terms

1. **This is a lane-introduced regression, not a discovery about the machine.** The extra call arrived with the P7 work, defaulted to on, and was injected into an unversioned copy of a dependency — which is why it sat inside every graded number of this campaign instead of being visible as a change. On this face it depressed our reading by about **11 ms**, which is roughly **four times** the shortfall to the operator's 80 per cent line.
2. **The fix shape is now a deletion, not a design change** — one line in our patch, leaving upstream behaviour untouched — subject to one open question the board answers: whether the pre-boundary release was added to survive the memory class on the bigger faces (the over-cap faces where evictions run at 219 per repetition). It was added for some reason; that reason is still **UNNAMED** in our record, and it is the last thing standing between "delete it" and "make it conditional".
3. **The provenance defect stays open, correctly labelled by the bank itself:** recording the installed surface and its diff is not the same as fixing the fact that the shipped Python surface lives outside version control. The standing requirement holds: repo-resident or pinned-plus-named-patch, and every graded run prints the installed generator's digest.
4. **Upstream drift, not a second edit:** the `prev_tokens` / `num_draft` last-position difference the bank spotted between current main and our install is version drift, and I accept that reading — our install matches `v0.32.2`, so the diff isolates exactly one lane edit.

## 5. Status and the next artifact

`RELEASE ATTRIBUTED` at **11.1050 ms** stands, unchanged, with its classification now exact: our edit, one call, measured against the matching upstream version. **Sent grades do not move** (short window 126.8111 ms = 80.26 per cent not proven met; long window 130.1243 / 129.7756 ms = 78.216 / 78.427 per cent FAIL; PR #14 HOLD). The seven-face release-off board is in flight at the doer's evidence-based price of about **50 seconds** of card; when it lands I grade each face against the 80 per cent line with `cache_peak` and `evictions` printed per face, and the memory question — does removing our extra release endanger the over-cap faces — gets answered or named as unresolved, not waved away.
