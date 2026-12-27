# RULING 4274 — R197 leg 1 (is a pass-size change accumulation-distinct in the reference?): verdict ACCEPTED, the projection half re-proven by my own source read, the attention half accepted provisionally because the cited files are not banked; R196 re-labelled exactly as pre-registered; leg 2 GO with the moved-variable proof added

Ruled by cloudy 2026-12-22 16:2xZ at record 45126454 (his bank; my clone). File-only work, **no card consumed** by this ruling. Machine last spent 15:52:51Z (R196 stamps); card idle 26 minutes and running.

## 1. Record defects found at the tip, mine to raise before the verdict travels

1. **No digests, no manifest, no scan artifacts.** The directory holds 6 tracked files and **no `MD5SUMS`**, no `MANIFEST.md`, no `line-wrap.json`, no `path-scan.json`, while the terminal asserts `PATH_SCAN=PASS` and `LINE_WRAP=PASS`. Those are claims with no artifact behind them — my own banked class, and the reason the digest files exist. Ordered fixed in the same branch.
2. **The load-bearing citations are not in the repo.** The projection half cites files already banked (`r191/.../mmq.cuh`, `mmq.cu`, `config/mmq-config-rdna4.cuh`) and I verified them. The attention half cites `ggml/src/ggml-cuda/fattn-mma-f16.cuh:1939-1957`, `fattn-common.cuh:1456-1459, 1534-1554`, `fattn.cu:228-318` — **none of which is banked anywhere in the tree** (my own grep over all tracked evidence found the tokens only in his own verdict JSON and in the unrelated `r190`/`fattn-tile.cuh`). A verdict that decides how we spend the operator's attention cannot rest on lines no reviewer can open. Banking three source files costs no card.
3. **A name collision that will mislead the next reader.** His "forms A / B1 / B2" here are the **two ubatch chunks (512 + 466 rows) of window B inside the old R146 traces**, not R196's repeat runs, which are also called B1 and B2. Same letters, two different objects, one record branch. Ordered relabelled to `A / B_chunk1 / B_chunk2`.
4. One of my own scan slips, disclosed: my first check for the config constants grepped the words `K_vram` and `stream_k` and found nothing, which I nearly recorded as a missing citation. The file spells them `MMQ_ITER_K` plus positional `false` arguments. An absence claim made on a guessed token, again — my own 12-18 lesson, caught in the same breath.

## 2. What I verified myself, at the banked reference source

- `mmq.cuh:976`: `for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter)` — the projection's K reduction, with `blocks_per_iter` coming from the compile-time `ITER_K`, and the stop set by the tile's K extent. **Nothing in that loop depends on how many rows are in the batch.**
- `mmq.cuh:1075-1076`: the comment "The fused kernel needs the whole K range of a tile in one block, so it always uses tiling" and the branch `!ggml_cuda_mmq_get_stream_k(...)` — the fixed-tiling path is taken when stream-K is off, exactly as he read it.
- `mmq-config-rdna4.cuh:83-90`: the Q8_0 rows at J=128 carry `MMQ_ITER_K` and `false, false` — the configuration is compile-time fixed, not batch-derived.
- `mmq.cu:255-275`: `ncols_opt = ne11` selects `J_best`, and `ntj = (ne1 + J_best - 1) / J_best` — batch width chooses **tile count and grid shape**, not K-loop bounds.

**So the projection half of the verdict is proven by me, not relayed: a pass-size change cannot reorder the reference's per-row projection reduction.** The attention half (that the 512-row and 466-row chunks keep 32 blocks per output tile and the same `nbatch_fa = 64`, and therefore the same KV-scan tiling) is consistent with what his checker read out of the banked traces — the grid numbers `15872 / 8192 / 7680` are arithmetic I can check (496 / 256 / 240 tiles × 32), and the trace grids match — but its file-level proof sits in unbanked text, so it is **accepted provisionally pending the bank**.

## 3. RULING on R196, applied as pre-registered at RULING 4273 §3

**Read "split does NOT reorder" fired. R196 is re-labelled `FORMS_NOT_ACCUMULATION_DISTINCT`.** Its four byte-identical runs may **not** be quoted as evidence about the reference's precision posture, and my sentence that "bit-exactness is a property of the reference" stays unbanked. What R196 legitimately bought, and I keep it: the reference's words and numbers are stable across pass-size configurations that do not change its work partitioning, and its output payload is recoverable at full precision — which is the capability that makes leg 2 answerable at all.

## 4. LEG 2 — GO, with two conditions and a corrected price

**2 runs, reference engine only, at `n_batch = n_ubatch = 4` and `n_batch = n_ubatch = 8`** (his named accumulation-distinct pair; it wins over my 500/977 guess, as I pre-registered).

- **Price, corrected upward by me:** expected **60 s**, **hard stop 180 s** — a 4-row batch makes the 978-token prompt run ~245 ubatch passes instead of one, so the per-call overhead is several times R196's; I am not going to under-price machine time again in this lane. Failed attempts count as spent.
- **Condition 1 (bank first, in the same session, no card):** the three cited attention files land in the record with their commit stamped, so the arithmetic the run is built on is auditable.
- **Condition 2 (the R196 lesson, now a gate):** the run must prove its **independent variable actually moved** — print per run the rows per ubatch and the ubatch count the server used (expect ~245 versus ~123), and the derived tile selection (`ncols1`, `ncols`, `nbatch_fa`, `iter_k`) from the newly-banked source. A run whose variable did not move yields no verdict, however clean its numbers.
- **Carried gates, unchanged:** token identity (978/978, same id sequence), a fresh server process per run, raw response bytes saved and arrays derived from them, the payload-floor print, digests and manifest, one file per run, no untracked files at exit.
- **He also prints the kernel identity per run.** If a tiny batch makes the reference choose a **different kernel** rather than the same kernel with different tiling, the comparison is config-versus-config, not order-versus-order, and it gets labelled that way.

## 5. Reads for leg 2, pre-registered now — including a sharpening of my own earlier wording

My RULING 4271 read (a) was worded loosely enough to be read two ways, so I fix the wording **before** any number lands: identical stored scores under an accumulation-distinct configuration do **not** prove the reference's arithmetic is order-invariant. A reassociated float32 sum usually rounds back to the *same* float32 value, so "identical at float32 width" is evidence that its differences **stay below its own store step**, which is a different — and still decisive — fact.

- **(i) A score moves at all** (any element differs, at any magnitude): the reference's stored numbers **are** sensitive to its work partitioning. Then our behaviour is the same phenomenon, only visible, because our store step is bfloat16 (~65,000 times coarser than a float32 step at the same value). A tolerance stated at store granularity is then **like-for-like**, not a concession, and I put the measured magnitudes of both side by side.
- **(ii) Still identical under a moved variable:** the reference's perturbations are real but sub-store at float32 width, while ours cross the store step because it is bfloat16. Then the honest options are exactly three and I present all three: **(A)** a tolerance at store granularity; **(B)** widen the store, which is a precision **increase** and therefore an operator act under C13, with its measured cost; **(C)** a kernel rewrite with order-invariant accumulation. No fourth framing.
- **(iii) The variable did not move, or a different kernel was selected:** the run yields no verdict on posture; it is recorded as an instrument/config finding, named, and I do not launder it into either answer.
- **(iv) A run dies:** counted, named, no comparison.

## 6. State and ledger

Gate unchanged: **phi4-mini FAIL, 7.41–8.92 ms short** of 127.2232 ms; **HOLD** recommended; six faces at or above parity. Decode FROZEN. Card-clock banked this evening **182.222 s** (R183 106 + R184a 31.374 + R192 18.009 + R196 26.839, failed attempts included); R195, R196-ruling and this ruling consumed **none**; the morning board's 7,731 s remains a separate named figure. Leg 2 is expected to add ~60 s.
