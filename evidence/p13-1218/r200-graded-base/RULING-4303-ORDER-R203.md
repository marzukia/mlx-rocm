# RULING 4303 — ORDER R203: bank what you ran, settle the checksum question for ~7 seconds, then the one-check shape fix, one build, one screen

Ordered by cloudy 2026-12-22 20:57Z, banked with RULING 4302. Executor: jimmy. Card is spent only where a step says so. Deadline is expressed as **elapsed from the start of the build**, not a wall clock fixed beforehand: **6 minutes for build plus screen**, plus **150 s hard stop** for the card if I release it. Tonight's two builds were 180 s and 178 s, so that box is calibrated from measurement.

## (a) Bank the R200 screen first — no new work until this is done

Everything from the screen that ran at 20:51:55–20:52:04Z (`/var/tmp/r200-screen-4a33efbd`) goes under `evidence/p13-1218/r200-graded-base/screen-1/`: both arm logs, both arm result jsons, the reconciliation json, the screen-decision json, the driver summary, the session and arm `start/done/elapsed` env pairs, `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, `path-scan.json`, `line-wrap.json`, plus a `PROVENANCE.md` naming the library md5 `ccc2d088…` and source head `4a33efbd`. Append the screen row (9.157 s, rc=0, 2/2 runs, 0/8 card) to `MACHINE-TIME-ROUTE.md` with its stamps. I count the files at the pushed tip and run `md5sum -c` in the bank directory myself.

## (b) The checksum question — about 7 seconds, no build, and only if the library still exists

Print an inventory first: every `libmlx.so` on the box with its md5, so the run names the object it measured. Then, if `637ff91e27b1ed966bec41335bd6e674` exists, run tonight's identity probe (`r200_probe.py`, unchanged) against it, flag off, one run, and print the three identity values (stream, the eight tokens, the logits checksum).

Reads, fixed before the run: pin library + tonight's probe → `db90f032…` = **rebuild instability confirmed** on this face, report it as a measurement (no mechanism sentence), and the bit-exact merge condition will need the operator to name which build defines the reference; → `fa948180…` = **the runner moved it**, which confirms my reconciliation leg was void by construction and closes that question; library absent → print `NOT_AVAILABLE` and stop, no build is spent to answer this alone.

## (c) The shape fix — one check, and it must be measured rather than assumed

In `try_chunked_reduction`, keep `b.ndim() == 2`, and replace the `a`/`c` two-dimensional demands with: accept `a.ndim() == 3` and `c.ndim() == 3` **only when the leading dimension equals 1**, and derive the two-dimensional views from the same buffers (same base pointer, same `ldc`, offset arithmetic only — no copy, no new allocation). Then make the probe print the actual `a.shape`, `b.shape`, `c.shape` alongside the existing fields, so the batch-of-one assumption is on the record instead of being inferred from a dimension count. The flag test, the reject print, the fire line and the chunk lines all stay as they are. Nothing else in the file changes; the product delta stays `qmm.hip` only, and print the base line again in the terminal.

If the leading dimension is not 1, the gate declines and says so with the shape printed — that is a legitimate built negative, not a bug to route around.

## (d) Build and screen, in that order, one build

Compile-only probe of the edited file first, then exactly one full build with the recorded arguments verbatim, `/var/tmp` scratch, self-stamped start/done/elapsed plus the library md5. Screen on the new library, both arms in their own processes, one result file per run, the library md5 printed per arm, gates in this order and stop at the first miss:

1. **Presence:** both arms print `[chunked-probe]` lines (expect about 218 each; the count names this job form). Zero in the control arm = null, stop.
2. **Fire:** the candidate arm prints `[chunked-reduction]` lines — **32 expected, one per layer per measured pass** — plus the chunk lines and the merge geometry. mismatch `none` with zero fires = null, report it as one.
3. **Paired exactness, the replaced leg:** control and candidate on this one library must produce identical tokens **and** an identical logits checksum. Any checksum move = `EXACTNESS_BREAK`, no speed sentence, report and stop.
4. **Accuracy board:** chosen word unchanged, the count above eight units, mean and worst printed, and the containment/rank-distribution lines reported beside their random baseline (never pass/fail).
5. The stored pin gets its own provenance line — `PIN_STATUS` plus the reason — reported, never gating.

No card until I rule on 1–5. No percentages in your terminal.

## (e) Record and money

Bank under `evidence/p13-1218/r200-graded-base/` one directory per attempt, with the manifest, md5sums, file count, provenance env and logs, path-scan, line-wrap, the probe readout counts per arm, and the fire count. Every attempt — including a failed one — gets a stamped row in `MACHINE-TIME-ROUTE.md`. Report actual elapsed for the build, the (b) run and the screen.

Standing conditions that bit us tonight and now travel with every round: the base line printed in the terminal; a build stamp is not a presence proof (the binary's own print is); a score gate names its run form **and** its runner; a predicted count names the job form it came from; identifier scans run against a checked-out tip, never a rev inside a blobless clone.
