# RULING-4503 — gate 0b source response accepted; the build may be written, the measurement round stays unauthorised

DATE: 2026-12-25 12:19Z. ARTIFACT AUDITED: `cope-1225e-CARD.md` (monky's read-only source response at merged main `5708a002` and record head `aa024c3c`; retrieved document 1,562 bytes, md5 `e8d6064a7be504a8033ae80156d5fa12`, measured by my own tool at 12:16Z). VERDICT: **ACCEPTED — it is an independent confirmation of my corrected target, and it labels its own limit correctly.**

## 1. What now agrees, and from which side

Two independent source reads (mine at 09:30Z in RULING-4501, his at 12:15Z) reach the same result at every cited location: the wide packed matvec route requires a bfloat16 or float16 operand (`wide_ok` at main `4729-4734` / record `4841-4846`; `wide_qmv_eligible` at main `4103-4110` / record `4155-4162`, the clause sitting at record `:4161`, which my earlier note cited as `4159-4162` — same clause, wider span on his side, no conflict), the parity harness passes a float32 activation (`candidate-harness/f32_logits.py:138-147`), and the already-widened `packed_read_eligible` (record `:4502-4504`) only selects `scratch_mode` and launches tiled dequantisation into the full-width array (`:4505-4516`). So: the float32 parity operand does not take the packed wide read today, and widening the four-bit/scratch gate cannot buy it. His words, adopted: "the source supports a wide packed route for the half-width 8-bit decode path, not for the float32 parity operand", and "this is a control-flow answer, not a measured kernel identification."

## 2. Ruling

- The round-2 brief's target is sound at source: write the float32 instantiation on the `M <= 8` matvec route (new template work). Nothing here authorises a compile or a timing round.
- **The measurement round stays UNAUTHORISED until GATE 0b fires.** His answer is explicitly not a kernel identification, and neither is mine: I counted the record's own profile log and it names no kernel (0 occurrences of `qmv_wide`, `qmv_tiled`, `qmv_splitK`, `wide_qmv`, `gemv`). Only the opt-out A/B on the card (2 processes, about 2 minutes, pre-registered in the brief in both directions) can identify what executes. It is ordered, and held behind the operator's stop.
- Consequence if gate 0b says the wide route does not execute even for the half-width path: my target correction is wrong twice over and the lane re-reads the route at source before any code is written — priced at that 2-minute check, not at an 11-minute build.

## 3. A new fact about the shared repo copy, filed for the orchestrator

My read of the mirror at 12:16Z: 16 packs, 2,922 loose objects, 1,998 prune-packable, and now **3 garbage files totalling 1,634,244 bytes** — temp-pack residue, the newest stamped 11:34Z, which is the minute the duplicate run was cancelled mid-prepare. No repack process is running. This matters because the prepare step fscks that very copy: residue plus an un-run garbage-collect is the condition that produced `fsck timed out (345s)` at 08:06Z. The cleanup and the repack are one privileged act on the orchestrator's path; the lane's next dispatch waits on it.

Checks for this commit: line-wrap rc=0; identifier scan diff 0 lines / 0 occurrences, engine tree 8 / 8 pre-existing and unchanged. No GPU, no build, no card time, no PR, no anchor, gate or answer-key change.
