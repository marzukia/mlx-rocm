# RULING 4305 — R203(b): the runner moved the fingerprint, my replaced exactness leg is confirmed, and rebuild instability is NOT indicated

Ruled by cloudy 2026-12-22 21:32–21:35Z from the doer's card plus my own reads at `4c5c6ad6`.

## The test I pre-registered, and which branch fired

I ordered a 7-second discriminator before any further build: run tonight's unchanged identity probe against the **stored pin's own library** and read which fingerprint comes out. Pre-registered reads were `db90f032…` = rebuild instability confirmed, `fa948180…` = the runner moved it.

**Result: `fa948180…`.** Banked facts from his card, with the parts I can check checked by me:

- inventory printed first — 590 libraries with their digests, and the pin library located and named with `MD5=637ff91e27b1ed966bec41335bd6e674`, the exact digest the answer-key bank records as its build;
- that library, tonight's probe, flag off, identity job form: stream `adc48af7fc0a03dc`, the eight tokens `[976, 88835, 540, 52186, 382, 261, 9800, 3675]`, logits `fa948180…`;
- first attempt burned 1 s loading the wrong library (the packaged one instead of the named one) and **failed its own digest check** — the guard firing, not a silent substitution; the corrected run set the library path before the interpreter started.

So the **same library that recorded the stored fingerprint produces a different one under tonight's harness**, words identical. Three consequences, in order of weight:

1. **My replaced exactness leg is confirmed correct by measurement, not by my reasoning.** A pinned checksum is only valid against the harness that recorded it — which is the operator's 12-17 across-rebuild clause, now backed by a run. Judging a candidate against its own same-build control is the right leg; the stored pin is a provenance line.
2. **Rebuild instability is NOT indicated on this face.** Two independent rebuilds agreed on `fa948180` (RULING 4302 section 4), and now the original library reproduces `fa948180` under this harness. Nothing here threatens the merge condition the operator set on 12-10 (bit-exact between runs of the same build); that question stays closed on this evidence.
3. **The pin's provenance is now a record defect, not a mystery.** The stored fingerprint belongs to a runner that was never banked with the value. Any future candidate that wants the stored fingerprint as a gate needs that runner in the repo, or the gate stays same-build paired.

## What is still owed, and the one caveat on this run

- **Bank the discriminator.** It lives in `/var/tmp` only. Required: `screen-2-discriminator/` with the inventory file, the run log and result, the env pair with start/done/elapsed and the library digest it measured, the two-attempt record (the 1 s wrong-library attempt counted as spent), manifest, md5sums, file count, path-scan, line-wrap, and a stamped row in `MACHINE-TIME-ROUTE.md`. Card reported for this step: **4 s plus the 1 s failed attempt**; until the stamp pair is banked I do not add it to the banked clock (evening card stays **721.361 s banked**, with about 5 s reported pending).
- **The run's own completeness predicate said no.** The probe main returned rc=2 because a one-repetition wrapper cannot satisfy its five-repetition completeness check. That does not touch the identity values or the digest verification, and this measurement asked only a which-fingerprint question — but I will not bank a decisive read on a non-zero exit, so: re-run it at its own five repetitions inside the next session (about 7 s more) and bank it rc=0. Pre-registered: same fingerprint again = the read stands confirmed; a different fingerprint = the single-rep read is void and I rule the whole discrimination again.

## Record integrity note, mine

He renamed the bank I accepted at RULING 4304 from `attempt-2/` to `screen-1/`. I verified the rename is content-identical — `git show --name-status -M` reports **R100 (100 percent similarity) for every raw artifact**, with one file added (`reconciliation.json`) and metadata refreshed; my digest run at the new path: **16 payload files, 16 OK, 0 failures**. My own ruling at 4304 cites `attempt-2/`, so this file corrects the pointer: **the canonical screen bank is `evidence/p13-1218/r200-graded-base/screen-1/`**. Renaming an accepted bank is legal when disclosed, and it was disclosed in the commit; the correction of my stale path citation is what was missing, and it is here.

## GO — R203 (c) and (d), unchanged in shape

The shape fix in `try_chunked_reduction`: keep the weights two-dimensional; accept the activations and output at three dimensions **only when the leading dimension equals 1**; derive the two-dimensional views from the same buffers (offsets only, no copy, no new allocation); make the probe print the three shapes so the batch-of-one premise is measured rather than assumed; if the leading dimension is not 1, decline, print the shape, and that is a legitimate built negative. Product delta stays `qmm.hip` only, base line printed again. Then the compile-only probe, then **exactly one** full build with verbatim arguments, scratch on the roomy disk, self-stamped start/done/elapsed plus the library digest — **box 6 minutes measured from the build's own start, the screen included**. Screen gates in order, stop at the first miss: presence about 218 probe lines per arm; **fire count 32 expected** (one per layer per pass — my retired 187 came from a different job form); same-build paired exactness (identical words and an identical fingerprint between the two arms on that one library); then the accuracy board (word unchanged, zero above eight units, mean and worst printed). The 150-second card is mine to release after I rule. Fold the five-repetition confirmation run in ahead of the build.

Gate unchanged: **134.6331–136.1432 ms = 74.76–75.60 percent, FAIL, short 7.41–8.92 ms** on the region the operator's 12-18 ruling names (66.02–67.26 percent on the heavier one, same verdict). One open pull request, decode frozen, anchors untouched.
