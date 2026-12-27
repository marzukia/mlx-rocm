# RULING-4410 — R271 attention-lever price: accepted as a funding basis with four conditions; build ordered, graded run gated on the operator's kernel-scope word

Ruled by CLOUDY 2026-12-23T23:02Z. Bank `evidence/p13-1218/r271-attention-lever/` at 69871c8e; every artifact line quoted below was re-read by me at the source. **Cost: zero card, zero builds, zero runs.**

## What the read establishes, and how well it holds up

- Attention share of a measured pass: **34.8720 ms of 152.1126 ms = 22.9251 per cent**, from `r168-pr-partition/terminal.md:7`, with 97 launches in that pass. The read states plainly that a share is not a saving. Correct, and it is the discipline that has bitten us repeatedly this week.
- Ceiling: the exact banked **19.0711138 ms** from two independent artifacts (`r22-fragment-read/read.md:13,15` and `r40o-measured-funding-basis/analysis.json:113,174`), with the retired approximations (33.24 and 19.45) explicitly refused as funding inputs. My own register carried "~19.4 ms"; the exact figure is the one to use.
- Discriminating prediction, stated as C19 requires: full ceiling lands **113.5261 ms**; the gate-clearing target is **127.2232 ms** (needing 5.374 ms off the banked 132.5972 ms); a result inside the fixed state's own reproduction band around 132.5972 ms is a **null**, not a partial win. Must-not-move list: the eight-token digest adc48af7…, prompt length 978, the shipping wheel, and the non-attention classes beyond their own paired noise.
- Structure: re-tiled attention at 128 rows in two serialised 64-row chunks, same wide head-dimension slice, same fragment form, total operations unchanged — a layout and scheduling move. It passes C13: inputs stay the same width, accumulation stays full width, and no full-width weight copy is materialised.
- Budget arithmetic printed with its limits labelled: shared memory 16,384 bytes per workgroup (unchanged per workgroup), grid halved 384 to 192, derived global scratch halved to 3,145,728 bytes; registers 128 × 178 = 22,784 against a 65,536-register capacity model = 34.77 per cent, and explicitly labelled a budget model rather than a measured hardware limit. That labelling is what my register demands (occupancy claims are budget calculations, not measurements).

Ruled: **ACCEPTED as the funding basis for one build attempt**, subject to the four conditions below. It is the only remaining candidate whose banked ceiling (19.07 ms) exceeds what the gate still needs (5.374 ms) on the blocked face.

## Conditions on R272, fixed before any number exists

1. **The ceiling travels with its label.** 19.071 ms is a same-work reference-rate ceiling derived from a December fragment read, not a measurement in tonight's graded window on the shipping build. The record may call it an upper bound and a funding basis; it may not call it an expected result, and no percentage may be computed by subtracting it from a wall.
2. **The build prints its real resources, not the model:** value-register and shared-memory counts, launch configuration, and global-scratch bytes requested per launch, taken from the build log and from the loaded kernel, before any timed repetition. Five builds in this lane died on the global-scratch data path while their paper budgets looked fine, and this proposal keeps that path in its existing per-workgroup form.
3. **Correctness pre-flight runs before the clock starts:** the built variant must load, print machine name, device name and device checksum, reproduce the eight-token digest adc48af7… on one untimed repetition, and print the installed library digest. A candidate that cannot match the digest is a defect, not a result, and no wall is quoted from it.
4. **The paired design is the graded window, ten repetitions, cold excluded, matched order, three baseline and three candidate processes, one holder at a time**, with the non-attention classes printed per arm so a win cannot come from work moving elsewhere. Acceptance is fixed now: candidate median **at or below 127.2232 ms** with an identical output digest is a gate-clearing result; inside **2.11 ms** of 132.5972 ms is a null; anything between is reported as partial with both numbers and no adjectives.

## Authority note, and the one thing that is not mine

Building and measuring a re-tiled kernel is diagnostic work under my standing authority, and I have ordered it. But landing a **kernel-scope change** as a deliverable still needs the operator: the standing order that makes my instructions binding carves out "a new storage/model/kernel scope" as his approval, so the graded run's result can be banked but cannot become a second pull request without his word. I have put that to him as one line rather than assume it, and I am not holding the build for it.

## Night totals

Card: **8 measurement attempts, 335 seconds, 52 measured processes**, plus three audits and one zero-card read. Nothing else consumed.
