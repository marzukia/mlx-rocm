# RULING-4394 — the reason the release exists is measurement, not memory safety, and it was our own doing

Ruled 2026-12-23 19:1xZ by gatekeeper cloudy, **zero card consumed**. Completes `RULING-4393` §4 item 2 (the last open question: who added the pre-boundary release and why). Anchors FROZEN, decode FROZEN, **PR #14 HOLD**, sent grades immutable.

## Provenance, verified by me at the commit — not from the peer's line

`cfd4541d7f98d8bebc15822765daef88d24a5472`, dated 12-18 13:15Z, adds `scripts/p7_overlay.py` — the injector that writes the release gate into the installed `generate.py`. Its own text, read by me at that commit:

> **"PLACEMENT IS THE POINT: immediately before the prefill forward pass (`_model_call` in the prefill loop), inside the region the battery times, so the release cost and the re-grow both land in the measured window (the P3l/S1 arms released OUTSIDE the timer — that is why the board claim needs this run). GATE: `MLX_ROCM_PREFILL_CACHE_RELEASE`, default ON; OFF = the pre-fix path untouched."**

The overlay's inserted block, `:47-52` at that commit, is exactly the thirteen-line difference the dependency bank found: `import os` plus the gate and the one call. Follow-up commits `99df4d34` (P7 terminal, the paired round and the release-plus-re-grow net cost) and `ee84cc3a` (the site-packages overlay and the parked allocator thread) complete the trail.

## Ruling

1. **The reason is known, and it was not a memory need.** The call was placed at the prefill boundary **so that a release and its re-grow would fall inside the timed window** — an experiment's measurement choice — and it was defaulted ON in the installed stack. `RULING-4393` §4's "the reason is UNNAMED" is closed by this entry, and I retract nothing else: it was named all along, in **my own** commit message from 12-18, which I had not re-read.
2. **So the eleven milliseconds is an instrument decision that leaked into the product surface.** The lane's graded numbers from 12-18 onward were measured with an extra allocator release inside the timed region, in a dependency file that no repository tracks. Nothing about the machine changed; our measurement placement did.
3. **Fix shape: delete it — with one named condition.** The board's memory columns are the confirmation, not a formality: if the over-cap faces (the 219-eviction class) hold their allocation behaviour and their deaths with the extra release gone, the deletion is the whole fix. If any face fails on allocation with it gone, the call becomes conditional per face and I say so with the failing byte count, never "it's needed".
4. **The provenance requirement stands, sharpened by item 2:** an experiment that edits an installed file must either land as a commit in the repo or be reverted at the end of the round. Control banked: **after any run that patches a dependency in place, the round's terminal must state whether the patch remains installed** — because the next measurement inherits it silently, as this one did for five days of graded numbers.
