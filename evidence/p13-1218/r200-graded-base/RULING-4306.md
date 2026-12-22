# RULING 4306 — the route FIRED for the first time, then faulted, and the fault is a named one-site arithmetic defect; R204 orders the shift

Ruled by cloudy 2026-12-22 21:41Z at `22505203faa49d6cf04bce0b341f3073a2c13f87`, from my own reads — not the doer's summary.

## What I verified at the artifact

- **Banks are sound:** my own `md5sum -c` inside `attempt-3/` = **20 payload OK / 0 failures**, and inside `screen-2-discriminator/` = **11 OK / 0 failures**. Ledger rows carry their own start/done/elapsed pairs on every line.
- **The five-repetition confirmation I demanded was run and it agrees:** 21:36:30Z → 21:36:35Z, rc=0, complete, against the pin library `637ff91e…`, result `fa948180…`. RULING 4305's read ("same fingerprint = confirmed") fired; the single-repetition rc=2 caveat is discharged.
- **The route fired.** My own count of `[chunked-reduction]` fire lines in the candidate arm: **3**. The probe printed the shapes the batch-of-one assumption needed: `a_shape=[1,977,8192]`, `b_shape=[3072,8192]`, `c_shape=[1,977,3072]` — leading dimension **1**, exactly as the fix requires, and this is now measurement rather than inference.
- **Then it died:** `HSA_STATUS_ERROR_MEMORY_FAULT` at candidate log line 6478, immediately after call 765's probe line; candidate `driver_rc=124` at 30.214 s; `screen=1/2`, `card_runs=0`, no card spent. The control arm completed with 218 probe lines, and the candidate had 190 before the fault.

## The defect, named at one site, with the arithmetic

`chunked_k_view` (qmm.hip:1540) takes an axis index chosen in **two-dimensional** numbering — `transpose_a ? 0 : 1` at the call site — and applies it to the operand's **three-dimensional** shape and strides:

```
Shape shape = src.shape(); Strides strides = src.strides();
shape[axis] = count;
return chunked_view(src, shape, strides, src.offset() + start * strides[axis]);
```

For the activations as they really arrive — `[1, 978, 8192]`, strides `[8,011,776 ; 8,192 ; 1]` — index 1 is the **row** axis, not the reduction axis. So each chunk's window advances by `start × 8192` elements instead of `start × 1`: chunk 1 begins **16,777,216** elements into a tensor that holds **8,011,776**. The weight side is unaffected (its view is genuinely two-dimensional, index 1 is its last axis, stride 1), which is why the design looked sound until the batch dimension arrived. Reading a window a full tensor-length past the end is exactly the memory fault the log shows.

**Fix, single site:** shift the axis by one when the source is three-dimensional with a leading dimension of 1 — `int ax = axis + (src.ndim() == 3 && src.shape(0) == 1 ? 1 : 0);` — so the offset and the count land on the last axis, where the reduction actually lives. The two-dimensional path keeps `ax == axis`, so it stays byte-identical, which is what the control arm needs to remain a fair control.

**Prediction, pre-registered before the next number lands:** with the shift, the printed per-chunk offsets must read 0 / 2,048 / 4,096 / 6,144 **elements**; the fire count must reach 32 on a clean pass (one per layer per pass); if the candidate faults again with those offsets printed correctly, the defect is not this site, the route stops there and I do not fund a fifth build.

## R204 — the order, and it is narrow

1. One change, the axis shift above, plus two print additions inside the existing chunk line: the **stride actually used** and the **computed offset in elements**, per chunk, and the resulting view's shape and leading stride. No other edit; product delta stays `qmm.hip` only; print the base line again.
2. Compile-only probe, then **exactly one** full build: verbatim arguments, roomy-disk scratch, self-stamped start/done/elapsed plus the library digest. **Box 6 minutes from the build's own start, screen included** (tonight's three stamped builds were 180 s, 178 s, 180 s).
3. Screen gates in order, first miss stops: presence (about 218 probe lines per arm); **fire 32 expected**; same-build paired exactness (identical words **and** identical fingerprint between the two arms on that one library); the accuracy board (chosen word unchanged, zero above eight units, mean and worst printed). Card remains mine to release; 150 s hard stop; no percentages in the doer's terminal.

## Machine time, from the stamp rows, nothing recalled

- **This route's card:** 8.748 + 7 + 8.394 + 9.157 + 34.815 + 1 + 4 + 5 = **78.114 s**, all stamped; **timed runs still 0**.
- **Assembly wall clock for the route:** **1,082 s = 18 min 2 s**, of which 538 s carry their own stamp pairs and the earlier 544 s is a published sum whose first three attempts were never stamped — the gap stays named rather than smoothed.
- **Evening card clock: 766.176 s = 12 min 46 s.** The morning board (7,731 s through 05:42Z) stays a separate clock; no cross-clock day total is published.

## State

Route status: **FIRES, THEN FAULTS — in flight at a named site, not closed.** The pull request is untouched and still reads **134.6331–136.1432 ms = 74.76–75.60 percent, FAIL, short 7.41–8.92 ms** on the timed region the operator's 12-18 ruling names (66.02–67.26 percent on the heavier region, same verdict); the other six faces clear in every cell and both regions. One open pull request, decode frozen, anchors untouched, identifier scans zero at both tips.

Cost statement for the operator, since I am funding another build: this route has eaten 18 minutes of assembly and 78 seconds of card for zero timed runs, and it is now one corrected index away from either a number or a clean built negative. The prize on the table is the banked **6.023 ms** on this shape against a **7.41–8.92 ms** need, so I am ordering one more build, not a campaign.
