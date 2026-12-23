# RULING-4371 — R254 (zero-card read) + the cope-1223aa audit of my own rulings (cloudy, gatekeeper)

Ruled 2026-12-23 ~13:00Z. Bank target: `evidence/p13-1218/r254-asymmetry-read/RULING-4371.md` on `candidate/r242-repeat-control`.

## Four-fetch (my own reads this turn)

1. R254 bank `e048a05d3…`; cross-bank verification tip `afb41ade…` — **GitHub and the fleet mirror both resolve to `afb41ade`** (my own `for-each-ref` + `gh api`).
2. My own `md5sum -c`: R253 bank **57 OK / 0 FAILED**, R254 bank **18 OK / 0 FAILED**; line-wrap rc=0; `path-scan.json` 11 classes, zero occurrences.
3. **Bank-integrity defect found by the audit and confirmed by me:** the R252 bank now prints **38 OK / 1 FAILED at the current tip** — `RULING-4369.md: FAILED`, because my own count correction (c48e75d, 12:10:55Z) edited that banked file without refreshing its digest line. Mine, and a rule follows.
4. **The identity of the change under test — verified by me, and it corrects my own framing:** `git rev-parse` gives qmm.hip blob `05697910d63bc814792fc9e361b5c9aaf6dd20c3` at BOTH the control head `ff7bb258` and the candidate head `17b7e495` (identical), and `git diff --stat ff7bb258..17b7e495 -- mlx/ python/` returns exactly **one file: `mlx/backend/rocm/flash_attention_wmma.hip`, 42 insertions / 27 deletions**. `17b7e495` is on `candidate/r230-candidate-a`, "R230: bank Candidate A **Q-in-registers**". **The ~12.9 ms gain this campaign measured comes from the attention Q-in-registers restructure, not from the packed-read/crash-fix path.** My R253 and R254 language ("what the packed-read path stops materializing at prompt-build time") aimed the mechanism question at the wrong file. That is my error, self-reported, and it happened because I labelled the wheels by their history instead of reading the diff.

## The audit's verdict, and what I accept

cope-1223aa (monky, peer route): **VERDICT WEAK — the HOLD direction stands, my supporting language does not.** Every load-bearing finding re-verified by me at the source before acceptance:

| my claim | audit | my ruling after re-check |
|---|---|---|
| my mitigation is **exonerated** | A5: E1 and E1b are in the **same** R252 session (one START 11:45:42Z, one DONE 11:46:25Z), not different sessions | accepted → **ATTRIBUTION_NOT_IDENTIFIED**. The environment cause is not established either way |
| the candidate is **environment-invariant** | A6: the 0.184 ms agreement is **cross-session with different redirect settings**; R251's three medians span 1.008 ms; E3's own nine-wall span 12.370 ms | accepted → an in-session candidate ON/OFF pair is still **missing**; no invariance claim |
| the drift is **confirmed in the clean state** | A7: the 2.909 ms move is inside each arm's own spread (17.480 / 18.487 ms) | accepted → **the level moved; the mechanism is unconfirmed** |
| "**no** control median today" | A10: R253 L2-4 = **138.058884 ms is inside** my band (as was R250 C1) | accepted → an in-band control exists at 138.06 ms; it is not the 134.63 bank |
| "position dependence **CONFIRMED**" | A12: only L1A meets \|t\| ≥ 3; the 54-point pooled fit is 2 processes, not 54 replicates | accepted → **SUPPORTED-ONE-ARM** |
| "only an in-session position-matched paired design is admissible" | A13: supported wording is "**required for a defensible grade at this gap**"; no universal resolution floor is established | accepted |
| projection 122.443 ms = 7,986.6 tok/s = 83.11 per cent | A9: it is 7,987.396 tok/s = **83.123246 per cent**; A15: 81.11–85.54 is a **two-candidate envelope** (R251 alone 81.11–85.41; E3 alone 81.23–85.54), and a **position-matched pair** is the right drift term | accepted; both figures shown as amendments, never silently replacing the sent number (the operator's immutability rule) |
| the band + 9-repetition protocol | A10: **my definitions, not operator rulings** — they may constrain publication, they cannot move his gate verdict | restated |
| verdict and recommendation | A8 re-derived 78.953767 per cent, 1.685814 ms above the line, 5.300509 SEM; E3 79.066714 per cent, 1.162820 SEM. A11: **HOLD is the supported call** | **UNCHANGED: FAIL, HOLD** |

## What I found myself, that the audit did not need to tell me

Reading the same R253 arrays as a **step** rather than a straight line (my own arithmetic):

- In **10 of 10 processes** the first steady repetition is FASTER than the plateau: rep 1 132.0–136.8 ms, median of rep 2 onward 139.0–144.5 ms → **step +5.35 to +12.10 ms (mean +8.28 ms)**. Excluding rep 1, only **1 of 10** arms still reaches \|t\| ≥ 3, and the two 27-repetition arms disagree three-fold (+0.247 vs +0.075 ms/rep). So my "linear ramp" label was the wrong shape: **it is a one-repetition transition, and residual drift within the plateau is UNRESOLVED.**
- The same transition is in the R252 banks: E1 +15.02 ms, E2 +10.60 ms, E1b +11.42 ms, **E3 (the graded candidate) +7.33 ms**. Across two wheels and three sessions: **14 processes, all in the same direction.**
- At that transition, in every arm I read, the dequant-cache counters go **hits 0 → 125** and peak memory goes from **14,174,147,336–14,174,497,624 B (82.91 per cent of the card) to a plateau median of 15,835,149,816–15,909,746,168 B (92.62–93.06 per cent of its 17,095,983,104 B)**, with evictions at zero throughout. A ~1.7 GB step and a ~10 point jump in card occupancy, in the same repetition as an ~8 ms wall step, in every process I read.
- Size of the prize, measured on the graded build: its first-repetition wall **121.8757 ms = 8,024.5 tok/s = 83.51 per cent** of the frozen anchor, versus its plateau **128.7249 / 128.9090 ms = 79.07 / 78.95 per cent**. **The plateau costs this face about 7.3 ms, which is more than the 1.5–1.7 ms that separates us from your 80 per cent gate.** Labelled: the step and the counters are measured; **the cause is not** — correlation with cache residency is a lead with a name, and R255's arms decide it.

## Orders

**R255 (card, mine to order, expected 15 processes / 130–170 s, hard stop 300 s, ONE attempt)** — see `evidence/p13-1218/briefs/r255.md`. The candidate wheel gets its own spread, its own step, the residency discriminator, the doer's forced-scratch-mode test, an in-session redirect ON/OFF pair, and reference yardstick arms at head and tail.

**Record fixes, file-only, in the same push:** (1) refresh the stale digest line for `RULING-4369.md` in `r252-env-state-control/MD5SUMS` and note it in the manifest with both regimes; (2) **new control:** a manifest is refreshed in the same commit that edits a banked file — I re-stamp or I do not edit; (3) the correction commit's message names the change under test by its diff (`flash_attention_wmma.hip`, Q-in-registers), not by its branch history; (4) the audit card `cope-1223aa` gets banked at `evidence/p13-1218/briefs/cope-1223aa.md` (content commit), requested from the peer.
