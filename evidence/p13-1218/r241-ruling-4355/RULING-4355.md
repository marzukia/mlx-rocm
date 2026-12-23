# RULING 4355 — R241 ruled: PRICED-CANDIDATE, accepted, with every citation and figure verified by me at the source; R242 ruled a correct PREFLIGHT STOP that exposes an ASSET DEFECT; and a new labelled reading of tonight's session shift

## 1. R241 (zero-card pricing read) — ACCEPTED

BANK: **mirror** branch candidate/r241-double-chunk-read at 1e5e358bec4d892a245443dd9cb30934e8b84d2c (built on my order commit 8ef108d4). Scope honoured: no GPU, no build, no probe, no reference-engine run — the read itself states it prices a mechanism and does not close the class.

### My own verification at the source, not from his summary

I opened the shipped kernel at the cited lines in a fresh clone of the pushed commit and every citation lands:

- **Chunking decision** — mlx/backend/rocm/flash_attention_wmma.hip:137-138: `DW = (BLOCK_DW < D) ? BLOCK_DW : D;` and `N_DCHUNKS = (D + DW - 1) / DW;`, with the code's own comment at 135-136 saying the staging is capped at the D=128 layout and "D=256 needs two slices". His line range 134-138 matches.
- **Host memory request** — :914-918: `sdpa_flash_wmma_smem` returns `(BM + BN) * DW * sizeof(uint16_t)`, which at the default tile is (64 + 64) x 128 x 2 = **32,768 B, exactly the ceiling with zero overage**; holding full-width D=256 in one workgroup would ask 65,536 B, 32,768 B over. My own multiplication, not his.
- **His discriminating prediction is testable on an existing print** — :1073-1075 emits `[wmma-layout] dynamic_smem=... grid_workgroups=...`; I confirmed both fields exist (and that the print is once-per-process behind a `static bool`, which the brief must respect: the line comes from the FIRST launch, so the grid field is read from the arm's own first line, not from a later one).
- **His arithmetic closes**: 8 x 982 x 256 x 4 x 2 = 16,089,088 B of partial output per layer, +125,696 B metadata = 16,214,784 B; x 42 layers = 681,020,928 B; at the banked 1.79 TB/s that is 0.380459 ms per pass, at the banked measured 566.5 GB/s it is 1.202155 ms per pass; half the banked 33.413139 ms gap is 16.7065695 ms, leaving a predicted 15.504-16.326 ms and a residual 17.087-17.909 ms. Every step reproduced by me.

### Ruling

**PRICED-CANDIDATE, route D_SPLIT_TWO_WORKGROUPS (split the head dimension across two workgroups, keeping each workgroup at the 32,768 B layout).** This is the first priced route for the flat double-chunk faces since the gain split was banked, and it is a *scenario* price, honestly labelled as such by him: the 33.41 ms figure is a cross-population gap, not a measured D=256 baseline, so the real saving is `CANNOT_TELL` until a build measures it. **GATED_SAVING = NOT_APPLICABLE: the face that gates the pull request is D=128, so this route cannot move his 80 per cent line** — it targets gemma-4-e4b and nemotron-e4b, which already sit above parity. He also excluded qwen35-4b from the priced pair because its banked status is OUTPUT_MOVE, which is the right call.

### Two record-hygiene findings against this bank (file work, no card)

1. The bank is **one file with no manifest**: 1 file, no MD5SUMS, no MANIFEST.md, no FILE-COUNT, no line-wrap.json, no verification.env, so my `md5sum -c` returned "0 OK / 0 BAD" — there was nothing to check. It passes my content bar and fails my bank bar; the manifest and the wrap/leak checks land with the next push on the branch.
2. It was delivered as a webdrop link ending in **.md**, which browsers download rather than render (the fleet rule is that dropped documents carry an .html/.htm suffix). The durable surface is the repository anyway, which is where I verified it.
3. It was pushed to the **mirror only**; GitHub did not have the ref when I checked (07:45:22Z). Publishing mirror→GitHub is my job and is done with this ruling.

## 2. R242 (the repeatability control test) — ruled: correct stop, zero card, and an asset defect banked

Status: **PREFLIGHT_BLOCKED before phase R1**, R1 / O / R2 all NOT_RUN, the 978-token identity gate NOT_RUN, no process running, and **no card consumed**. Exact stop: `RuntimeError missing=.../.venvs/mlx-rocm-p13/bin/python`, and separately the **banked reference server binary and GGUF are not present at their configured paths**.

**ACCEPTED.** He stopped rather than improvising, which is exactly what my brief demanded ("if the vehicle could not be started as banked, STOP and report — a substituted vehicle voids the whole answer"). Credit where earned, and this is the second time tonight his preflight caught a dead path before it produced a fake result.

**THE ASSET DEFECT, banked because it is bigger than one run:** the vehicle that produced the frozen reference anchor — server md5 3c1f5c63… and the Phi-4-mini Q8_0 GGUF md5 638ab78d… — is **no longer locatable at the paths the bank names**. The anchor VALUES are frozen and untouched (that is the operator's act), but our ability to *re-measure against the reference* is currently broken, and the fix path matters: locating the same files (zero card) versus rebuilding them (a new vehicle fingerprint, which is the operator's call, not mine). Also banked: tonight's boards ran the control wheel successfully at 07:06-07:11Z, so the missing interpreter path is a **driver path defect, not a disappeared environment** — tonight's own arm logs print the interpreter and venv each arm used, and the next preflight must resolve paths from those artifacts, never from memory.

## 3. A NEW labelled reading of the session shift (nothing already sent is altered)

Sent and permanent: the unchanged build read **134.6331-136.1432 ms** on 12-22 and **155.413-158.055 ms** tonight (+15 to +17 per cent on the gated face). New line, from the same banked board, not previously sent: the shift is **not uniform across faces**. Tonight's control-to-bank ratios, one per face, from my own recomputation: **phi4-mini 1.1309, gemma-4-e4b 1.1266, nemotron-e4b 1.1224, llama31-8b 1.1101, llama32-3b 1.1096, mistral-7b 1.0896, qwen35-4b 1.0713** — a spread of about six points across seven faces, one observation each.

What it does and does not say: a whole-box slowdown would be expected to move the faces roughly alike; these faces moved differently, and the two faces with the smallest shift are the two over-cap faces that rebuild their weight cache every repetition. That leans **state-dependent and inside our measurement path**, which is also where the operator's instinct pointed. **This is an inference from one board at n=1 per face — it is not the answer**, and R242 (once its assets are located) is what decides it.

## 4. Orders

- **R242b (zero card, immediate)** — locate the two banked vehicle files by md5 and the correct interpreter path from tonight's own arm logs, then re-run the preflight only. No substitution, no build, no card. (briefs/r242b.md)
- **R243 (the card, next)** — build the D-split two-workgroup route and measure it against its same-session control on **gemma-4-e4b and nemotron-e4b**, gated first on his printed prediction (`grid_workgroups` 128 → 256 with `dynamic_smem` unchanged), with the per-face session-flatness column and the bar pre-registered. (briefs/r243.md)

PR #14 OPEN at ff7bb258, one pull request. Decode FROZEN. **Anchors UNCHANGED** — no reference re-run has happened and none is implied by this ruling. vLLM untouched. No machine time consumed by R241, R241's verification or R242's blocked preflight; evening card clock stays **2106.687 s = 35 min 6.7 s across 49 runs**, four builds.
