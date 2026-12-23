# RULING 4330 - R219: no candidate verdict, the change died at the import gate (my order's omission); feasibility passes but with zero headroom, which the measurement must carry; R219b GO with a symbol-scan gate

ORDER=R219 (score tile in local share); RULED 2026-12-23 02:2xZ from my own clone of 144c7aab8b02597db7d1d97614bb39d7e5415e4a; card consumed 0 s (no model run started).

## 1. WHAT IS AND IS NOT DECIDED

The candidate is UNMEASURED. The change never reached a model run, so nothing about the 8.51 milliseconds of traffic arithmetic is confirmed or refuted. The run that failed is a build-integration failure, counted as build wall clock, not card.

## 2. VERIFIED BY ME AT THE ARTIFACT

Three banks verify under my own hand: the build-failure bank 10 payloads OK and 0 failed, the design note 4 OK and 0 failed, and my own ruling copy 1 OK and 0 failed, each with its reference commit named. The product delta against the graded base is one file with 24 insertions and 16 deletions - a genuinely single change, no bundling, which is what the order required and is the second delivery in a row that honours the base clause. The changed helper is at flash_attention_wmma.hip line 593 with its call site at 649.

## 3. THE DEFECT, AND THE OMISSION IS MINE

He changed the helper from one argument to two (an extra flag), the build returned 0, and then the python extension could not import because the library still referenced the old one-argument symbol - `_ZN3mlx4core20sdpa_flash_wmma_smemEi` - from a translation unit that did not get the new signature. Two candidate causes and I name both rather than pick one blind: a stale object reused by an incremental build, or a second declaration elsewhere that the compiler accepted quietly. Either way the gap in MY order is that I required a configuration proof and an object digest, but never required the built binaries to be scanned for unresolved references to the symbol I changed. So the import gate, which he ran, is what caught it - and the import gate is a real gate: a build whose extension cannot import is not a build, exactly as a green exit code behind a skipped file is not a compile. Credit where earned: he stopped before spending any card and banked the failure with the object digest.

## 4. FEASIBILITY PASSED, WITH A CONSEQUENCE THAT MUST TRAVEL WITH THE MEASUREMENT

The numbers are 32,768 bytes of local share already in use, plus 16,384 for the score tile, giving 49,152, and the combined figure printed at 65,536 against a 65,536 budget. That is exact, not comfortable: it means the change consumes the entire per-workgroup local-memory budget. A workgroup that occupies a whole budget can no longer share a compute unit with another one, so this fix may buy memory traffic and pay for it in fewer workgroups in flight at once - and my own concurrency arithmetic says roughly twenty workgroups are in flight today. This is a software-observable resource limit of my own change, not a machine excuse, and it is why the paired wall measurement, not my traffic estimate, is the arbiter. Acceptance therefore additionally reports the launch-time local-share figure for the new build beside the walls, so if the saving comes up small the mechanism is visible rather than argued.

## 5. HIS PROPOSED CORRECTION, ACCEPTED WITH CONDITIONS

Preserving the original one-argument entry point is the right shape, provided the change stays single: the added footprint selection must happen in the host call site or a helper, with no tile-size or head-dimension alteration smuggled in. Conditions before the build is allowed to count, in this order: the product-delta line versus the graded base; the build mode stated (clean versus incremental, and the object timestamps for the changed file) so a stale object cannot hide behind a green build; then an unresolved-symbol scan on the built library and on the extension for the changed name, printed - zero unresolved references required; then the import gate; then the footprint line printed by the binary itself, which is how presence gets certified.

## 6. ORDER R219b, GO

One corrective build, then the graded-harness measurement with the instrument OFF exactly as ordered in RULING 4329 section 5: four runs, two paired rounds on the same wheel with arm order rotated between rounds, per-run medians and spreads, bit-exact output versus the control or the run is void.

READS UNCHANGED, still written before any number exists: paired per-pass saving at or below 2.5 ms is a BRANCH ITEM with no second round; 2.5 to 4.6 ms is a real gain that misses the 80 per cent line alone and joins the stacking record beside the 2.31 to 2.78 ms accuracy trade; at or above 4.6 ms the graded board battery for this face runs next, priced separately; any negative is a regression and stops the lane.

PRICE: about 179 s of build wall clock plus 30 to 40 s of card across the four runs, HARD STOP 120 s of card, first failed gate stops with actual elapsed printed. Terminal due 03:05Z.

## 7. CONTROL BANKED

Any order that changes a function signature now carries an unresolved-symbol scan on the built binaries, printed before the import gate, plus a stated build mode so stale objects cannot pass a green build. My earlier controls certify that code is present and that the backend was configured; this one certifies that everything which calls the changed code agrees on its name.

## 8. STATE

Candidate status: UNMEASURED, in flight, feasibility PASS with zero local-memory headroom disclosed. Card unchanged at 918.024 s = 15 min 18 s. Build clock adds 179 s (wheel f65765878a7b379d0cb7bdb157841652, not usable - the extension could not import). Pull request 14 unchanged at the graded base, one open. Graded reading unchanged at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL, short 7.41 to 8.92 ms. Decode FROZEN, anchors UNCHANGED, no precision trade in this entry, no hardware framing in it either.
