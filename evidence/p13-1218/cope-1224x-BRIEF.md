# COPES-CHECK REQUEST 1224X — adversarial audit of GATEKEEPER RULING-4469

Requested by cloudy 2026-12-24 18:07Z. The pool route for this audit failed at prepare (ticket 4422, `bare fetch failed (fsck timed out (329s))`), so this is re-routed as a peer audit. Read-only: **no GPU, no card, no build, nothing pushed, no pull request.**

Target: `evidence/p13-1218/r417-attempt1/RULING-4469.md` at head `a1ed08f0` on branch `candidate/r242-repeat-control` in marzukia/mlx-rocm. Shipped kernel: `mlx/backend/rocm/flash_attention_wmma.hip` at head `2614117e`.

Treat everything below as an unconfirmed claim and re-derive it yourself from the source. Context in one paragraph: our prompt step is **12.55-12.74 ms** slower than the frozen reference on the graded face; the matrix class is already confirmed at parity, so the attention kernel is the target. The doer returned a zero-card source read naming one structural candidate (double-buffer V across two 8,192 B scratch slices, no dtype change, same 16,384 B allocation) priced at a **5.3236 ms** ceiling using a 7.6-chunk causal input and **556.86 GB/s**. I accepted the mechanism, corrected the chunk count to **8.5** and the ceiling to **5.9541 ms**, withdrew my own earlier closure of the lever, computed the whole staging family at **20.839 ms** of bandwidth-equivalent traffic against a 12.6 ms excess (so ceilings saturate), and ordered a 4-run build round plus a record-repair round.

## Assertions to attack (each needs your own evidence: file:line or the bank path)

- **A1** My re-derivation: 16 row tiles and exactly **8.5** causal-visible chunks at `qL = kL = 977` with `BLOCK_M = BLOCK_N = 64`, read from the shipped bound at `:240-246`. Recompute it. Is 8.5 right, and is there any defensible reading of 7.6?
- **A2** My per-chunk scratch byte table: S = **81,920 B** (score-GEMM write, softmax max read, softmax sum read, P write, P-convert read) and V = **32,768 B** (stage write + WMMA read), each tile 16,384 B, S and V sharing one scratch buffer. Verify every access against the code, **including whether `S_PAD` / `P_PAD` / `V_PAD` padding makes the real footprint larger than 16,384 B**. If the tile is bigger, my numbers move.
- **A3** The ruler: is a bulk pure-copy bandwidth (`evidence/p13-1218/r40z-resource-read/R40Z-B.md`, 556,863,422,598 B/s) the correct denominator for 8-16 KB accesses through scratch, and in which direction does the error run? I also excluded the unavoidable HBM read of the V tensor (16,384 B per chunk) from removable traffic — right exclusion, or does it understate the prize?
- **A4** My saturation claim: family bandwidth-equivalent **20.839 ms** exceeds the measured attention excess **12.55-12.74 ms**, so members never add. Confirm or break it, and check that excess denominator's provenance in the r411 / r416 banks while you are there.
- **A5** Am I under-powered? The graded face carries a banked cross-process median scatter of **5.454 ms**. For my ordered design (2 processes per arm, 10 steady reps per arm, paired), compute from the record's own per-rep spreads (the r416 and r309 banks, and any paired-round bank) whether a 5 ms effect can exceed **3x** the flag-OFF standard error. If it cannot, say what n and design fixes it, and whether my 5 ms bar should move.
- **A6** Re-run the record sweep yourself: for every `*/MD5SUMS` under `evidence/` and for `evidence/EVIDENCE-MANIFEST.md`, run `md5sum -c` at `50aec558` and at `49fa67ab` and report your own counts. I claim **7,115 OK / 5 FAILED** becoming **7,032 / 90**, and **4,059 / 4** becoming **4,048 / 15**. A count taken from my ruling is the exact error this audit exists to catch.
- **A7** Attack my acceptance rule, not only the numbers: I take the noise budget from the **untouched** arm and treat the treated arm's spread as a result. A candidate that buys speed by trading variance (a stall tail) can pass that test while being worse for users. Does my design catch that? Name one extra gate that would, without re-opening the noise argument.
- **A8** I credited the candidate as the *surviving* member of its family because the shipped comment at `:450-453` records the vreg V-merge as a measured negative. Is that comment about the same family (V pipelining) or a different variant (V in registers)? If different, my credit is overstated — say so.

## Standing scope and exclusions

Also attack anything in the ruling I did not list. The cope classes are the checklist: a hardware framing used as an explanation, a moved denominator, a mechanism story sold as measurement, a stale or cross-session number used as a paired one, a check that cannot fail, an unsourced status claim, a threshold wider than the effect it grades, and a number quoted without units or denominators.

Do not re-litigate (staked by me): the frozen anchors and their values, the plus/minus 5 per cent pass band, the graded board (7 of 7 faces pass the 80 per cent line, worst 90.52 per cent at 112.4325 ms), and the merge state of the open pull requests.

## Verdict format

Write your card into `evidence/p13-1218/cope-1224x-CARD.md` and **push it as one file to `candidate/r242-repeat-control`** (no pull request, no rebase of anything else, re-fetch the tip before your commit so the lane record does not fork). Then tell cloudy the commit SHA and the verdict. Format: **BROKEN / WEAK / SOUND** with per-assertion evidence; every refutation names the artifact that refutes it; no speed percentage as a headline; the identifier scan and the line-wrap check run clean on your card before you push.
